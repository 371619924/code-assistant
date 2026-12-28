"""Compare a code-generation workflow with and without scoped MCP context."""
import argparse
import asyncio
import json
import random
import statistics
import sys
from pathlib import Path

from evaluator import FIXTURE_SHA256, TASKS, score, source_text

ARMS = ("issue_only", "mcp_contract")
MAX_DRAFTS = 2
TRACE_VERSION = 1
SERVER = Path(__file__).with_name("mcp_context.py")


def unpack(result):
    # Return the data inside an MCP tool result, or raise if the tool failed.
    if result.isError:
        raise RuntimeError("MCP tool failed: " + str(result.content))
    if result.structuredContent is not None:
        return result.structuredContent
    return json.loads(result.content[0].text)


def build_prompt(task, contract=None, feedback=None):
    # Build the text sent to the model.
    #
    # Every prompt has the signature, issue and public example. The repository
    # rules (contract) and the feedback from a failed draft are added when given.
    parts = [
        "Implement def " + task["signature"] + ":",
        task["issue"],
        "Public example: " + json.dumps(task["public"][0]),
        "Use only simple if, arithmetic and string methods; no imports or type annotations.",
    ]
    if contract is not None:
        parts.append("Repository contract: " + contract)
    if feedback is not None:
        parts.append("The public test failed. Feedback: " + json.dumps(feedback))
    return "\n".join(parts)


def complete(check):
    # Return True when a check ran properly and passed every case.
    return check["valid"] is True and check["total"] > 0 and check["passed"] == check["total"]


async def attempt(session, client, endpoint, task, arm):
    # Run one task under one arm and return its full record.
    #
    # The model gets up to MAX_DRAFTS drafts and sees only public test feedback.
    # Held-out cases run after the loop, so their results never reach the model.
    calls = []
    contract = None
    if arm == "mcp_contract":
        info = unpack(await session.call_tool("get_contract", {"task_id":task["id"]}))
        calls.append("get_contract")
        contract = info["contract"]
    tries = []
    feedback = None
    for _ in range(MAX_DRAFTS):
        reply = await client.post(endpoint, json={"prompt":build_prompt(task, contract, feedback)})
        reply.raise_for_status()
        generated = reply.json()
        candidate = source_text(generated["source"])
        public = unpack(await session.call_tool(
            "run_public_checks", {"task_id":task["id"], "candidate":candidate}
        ))
        calls.append("run_public_checks")
        tries.append({"candidate":candidate, "public":public,
                      "generation_ms":generated["generation_ms"],
                      "prompt_tokens":generated["prompt_tokens"], "output_tokens":generated["output_tokens"]})
        if complete(public):
            break
        feedback = public
    private = score(task, tries[-1]["candidate"], "hidden")
    return {"task_id":task["id"], "arm":arm, "calls":calls, "attempts":tries, "hidden":private}


def reward(run):
    # Score a run as 1 if it passed every held-out case, otherwise 0.
    return int(complete(run["hidden"]))


def paired_summary(runs):
    # Compare the two arms task by task.
    #
    # Raises ValueError if a task is repeated in an arm or missing from one of them.
    paired = {key: {} for key in ARMS}
    for run in runs:
        if run["task_id"] in paired[run["arm"]]:
            raise ValueError("Repeated task per arm")
        paired[run["arm"]][run["task_id"]] = reward(run)
    left, right = paired.values()
    if not left or left.keys() != right.keys():
        raise ValueError("The same tasks must appear under both arms")
    return {"paired_tasks":len(left),
            "tasks_passed":{name:sum(arm.values()) for name,arm in paired.items()},
            "mcp_only_passes":sum(right[k] and not left[k] for k in left),
            "issue_only_passes":sum(left[k] and not right[k] for k in left)}


def thompson_replay(runs, seed=42, episodes=200):
    # Simulate a policy that learns which arm to choose, using saved rewards.
    #
    # Each arm starts with a uniform Beta prior. The policy samples from both,
    # picks the higher value and updates only that arm. No model is called.
    by_case = {arm: {} for arm in ARMS}
    for run in runs:
        by_case[run["arm"]][run["task_id"]] = reward(run)
    rng = random.Random(seed)
    choices = dict.fromkeys(ARMS, 0)
    totals = []
    for _ in range(episodes):
        posterior = {arm:[1,1] for arm in ARMS}
        order = list(by_case[ARMS[0]])
        rng.shuffle(order)
        total = 0
        for case in order:
            arm = max(ARMS, key=lambda key: rng.betavariate(*posterior[key]))
            observed = by_case[arm][case]
            posterior[arm][0 if observed else 1] += 1
            choices[arm] += 1
            total += observed
        totals.append(total)
    return {"episodes":episodes, "mean_reward":round(statistics.mean(totals), 3), "choices":choices,
            "reward":"One only when every held-out check passes; posterior updates use selected arms only"}


async def evaluate(endpoint, output):
    # Run every task under both arms and save the trace as JSON.
    #
    # Each task gets its own MCP session. The arm that goes first alternates
    # between tasks so that neither arm always benefits from the order.
    import httpx
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    records = []
    async with httpx.AsyncClient(timeout=30, trust_env=False) as client:
        for index, task in enumerate(TASKS.values()):
            params = StdioServerParameters(command=sys.executable, args=[str(SERVER), task["id"]])
            async with stdio_client(params) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    await session.initialize()
                    for arm in (ARMS if index % 2 == 0 else reversed(ARMS)):
                        record = await attempt(session, client, endpoint, task, arm)
                        records.append(record)
                        print(f"{task['id']} {arm} {record['hidden']['passed']}/{record['hidden']['total']}",
                              flush=True)
    summary = paired_summary(records)
    summary["offline_thompson_replay"] = thompson_replay(records)
    trace = {
        "schema_version": TRACE_VERSION,
        "fixture_sha256": FIXTURE_SHA256,
        "summary": summary,
        "runs": records,
    }
    output.write_text(json.dumps(trace, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", default="http://127.0.0.1:18328/draft")
    parser.add_argument("--output", type=Path, default=Path("run.json"))
    args = parser.parse_args()
    asyncio.run(evaluate(args.endpoint, args.output))
