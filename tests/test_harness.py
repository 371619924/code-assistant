import json
import sys
import unittest

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from evaluator import TASKS, score, source_text
from harness import ARMS, SERVER, attempt, build_prompt, paired_summary, thompson_replay, unpack


class CandidateTests(unittest.TestCase):
    def test_gate_separates_public_and_held_out(self):
        # Code that fits only the public example fails the held-out cases.
        source = "def bucket_count(count):\n    return 'small'"
        self.assertEqual(score(TASKS["bucket"], source, "public")["passed"], 1)
        self.assertEqual(score(TASKS["bucket"], source, "hidden")["passed"], 0)

    def test_complete_hidden_contract(self):
        # A correct solution passes all held-out cases.
        source = "def retry_delay(attempt):\n    return min(4, max(0, attempt)) * 2 + 1"
        self.assertEqual(score(TASKS["delay"], source, "hidden")["passed"], 4)

    def test_reject_nonconforming_candidate(self):
        # Non-functions, wrong signatures, loops and recursion are rejected.
        for source in ("\"module text\"", "def retry_delay(attempt, bonus):\n    return 1",
                       "def retry_delay(attempt):\n    while True: pass",
                       "def retry_delay(attempt):\n    return retry_delay(attempt)"):
            with self.subTest(source=source):
                self.assertFalse(score(TASKS["delay"], source, "hidden")["valid"])

    def test_worker_rejects_resource_exhaustion(self):
        # Code that uses too much memory fails instead of crashing the evaluator.
        source = "def retry_delay(attempt):\n    return 'x' * (10000 * 10000 * 10000)"
        outcome = score(TASKS["delay"], source, "public")
        self.assertEqual(outcome["passed"], 0)
        self.assertEqual(outcome["failures"][0]["error"], "MemoryError")

    def test_only_optional_arm_receives_contract(self):
        # The rules appear in a prompt only when they are supplied.
        task = TASKS["delay"]
        self.assertNotIn(task["contract"], build_prompt(task))
        self.assertIn(task["contract"], build_prompt(task, task["contract"]))
        self.assertEqual(source_text("```python\ndef x():\n    return 1\n```"), "def x():\n    return 1")

    def test_paired_statistics_and_replay_are_seeded(self):
        # The paired counts are correct and the same seed repeats the same replay.
        rows = [{"arm":arm,"task_id":task,"hidden":{"valid":True,"passed":2 if arm == "mcp_contract" else 0,"total":2}}
                for task in ("a","b") for arm in ARMS]
        self.assertEqual(paired_summary(rows)["mcp_only_passes"], 2)
        result = thompson_replay(rows, episodes=20)
        self.assertEqual(result, thompson_replay(rows, episodes=20))
        self.assertEqual(sum(result["choices"].values()), 40)

    def test_missing_pair_fails_gate(self):
        # A task that ran in only one arm is rejected.
        with self.assertRaises(ValueError):
            paired_summary([{"arm":"issue_only","task_id":"x","hidden":{"valid":True,"passed":1,"total":1}}])


class MCPTests(unittest.IsolatedAsyncioTestCase):
    async def test_contract_and_one_repair_with_real_mcp_and_stub_model(self):
        # A failed draft gets feedback, is repaired and then passes, using real MCP.
        received = []
        task = TASKS["delay"]
        wrong = "def retry_delay(attempt):\n    return 2"
        correct = "def retry_delay(attempt):\n    return min(4, max(0, attempt)) * 2 + 1"

        def draft(request):
            # Stand in for the model: return wrong code first, then correct code.
            received.append(json.loads(request.content)["prompt"])
            source = wrong if len(received) == 1 else correct
            return httpx.Response(200, json={
                "source": source, "generation_ms": 3, "prompt_tokens": 20, "output_tokens": 10,
            })

        params = StdioServerParameters(command=sys.executable, args=[str(SERVER), "delay"])
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader, writer) as session:
                await session.initialize()
                async with httpx.AsyncClient(transport=httpx.MockTransport(draft)) as client:
                    result = await attempt(session, client, "http://model.test/draft", task, "mcp_contract")
        public_failure = score(task, wrong, "public")
        self.assertEqual(received, [
            build_prompt(task, task["contract"]),
            build_prompt(task, task["contract"], public_failure),
        ])
        self.assertEqual(result["calls"], ["get_contract", "run_public_checks", "run_public_checks"])
        self.assertEqual([draft["public"]["passed"] for draft in result["attempts"]], [0, 1])
        self.assertEqual(result["hidden"]["passed"], 4)

    async def test_round_trip_rejects_cross_task_context(self):
        # A session serves its own task and refuses any other task.
        params = StdioServerParameters(command=sys.executable, args=[str(SERVER), "delay"])
        async with stdio_client(params) as (reader, writer):
            async with ClientSession(reader,writer) as session:
                await session.initialize()
                actual = unpack(await session.call_tool("get_contract", {"task_id":"delay"}))
                self.assertEqual(actual["contract"], TASKS["delay"]["contract"])
                # Fetching over MCP and embedding directly give the model the same prompt.
                self.assertEqual(build_prompt(TASKS["delay"], actual["contract"]),
                                 build_prompt(TASKS["delay"], TASKS["delay"]["contract"]))
                denied = await session.call_tool("get_contract", {"task_id":"retry"})
                self.assertTrue(denied.isError)
                result = unpack(await session.call_tool("run_public_checks", {
                    "task_id":"delay", "candidate":"def retry_delay(attempt):\n    return 3"
                }))
                self.assertEqual(result["passed"], 1)
                self.assertNotIn("hidden", result)
