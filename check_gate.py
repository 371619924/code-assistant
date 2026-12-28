"""Replay public and held-out checks and enforce a task-level baseline."""

import argparse
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path

from evaluator import FIXTURE_SHA256, TASKS, score
from harness import ARMS, MAX_DRAFTS, TRACE_VERSION, complete, paired_summary, thompson_replay


def exact_match(actual, recorded):
    # Compare two JSON values, ignoring the order of dictionary keys.
    return json.dumps(actual, sort_keys=True) == json.dumps(recorded, sort_keys=True)


def review_status(public, hidden):
    # Turn public and held-out results into a review decision.
    #
    # Invalid checks are incomplete, full passes are ready for a person to
    # review, and everything else needs revision.
    if public["valid"] is not True or hidden["valid"] is not True:
        return "checks_incomplete"
    if complete(public) and complete(hidden):
        return "ready_for_human_review"
    return "revision_required"


def verify_run(row):
    # Re-run one saved run and confirm that its recorded results are true.
    #
    # Checks the draft count, tool order, timings, and public and held-out
    # scores. Raises ValueError at the first mismatch.
    task_id, arm = row["task_id"], row["arm"]
    task = TASKS[task_id]
    label = f"{task_id} ({arm})"
    attempts = row.get("attempts")
    if not isinstance(attempts, list) or not 1 <= len(attempts) <= MAX_DRAFTS:
        raise ValueError(f"Invalid draft count for {label}")
    calls = ["get_contract"] if arm == "mcp_contract" else []
    calls += ["run_public_checks"] * len(attempts)
    if row.get("calls") != calls:
        raise ValueError(f"Recorded tool sequence differs for {label}")

    verified = []
    for index, attempt in enumerate(attempts, 1):
        source = attempt.get("candidate")
        runtime = attempt.get("generation_ms")
        if not isinstance(source, str):
            raise ValueError(f"Missing candidate for {label}, draft {index}")
        if type(runtime) not in (int, float) or not 0 <= runtime < float("inf"):
            raise ValueError(f"Expected finite nonnegative generation time for {label}, draft {index}")
        public = score(task, source, "public")
        if not exact_match(public, attempt.get("public")):
            raise ValueError(f"Public results differ for {label}, draft {index}")
        if index < len(attempts) and complete(public):
            raise ValueError(f"Unexpected repair after public success for {label}")
        verified.append({"candidate": source, "public": public, "generation_ms": runtime})

    if len(verified) < MAX_DRAFTS and not complete(verified[-1]["public"]):
        raise ValueError(f"Missing repair attempt for {label}")
    hidden = score(task, verified[-1]["candidate"], "hidden")
    if not exact_match(hidden, row.get("hidden")):
        raise ValueError(f"Held-out results differ for {label}")
    if not isfinite(sum(attempt["generation_ms"] for attempt in verified)):
        raise ValueError(f"Total generation time is nonfinite for {label}")
    return {"task_id": task_id, "arm": arm, "attempts": verified, "hidden": hidden}


def verify_report(path):
    """Read a trace once and build review evidence from fresh evaluator results."""
    contents = path.read_bytes()
    trace = json.loads(contents)
    version = trace.get("schema_version", 0)
    if type(version) is not int or version not in (0, TRACE_VERSION):
        raise ValueError("Unknown trace schema version")
    if version == TRACE_VERSION or "fixture_sha256" in trace:
        if trace.get("fixture_sha256") != FIXTURE_SHA256:
            raise ValueError("Trace fixture fingerprint does not match tasks.json")
    records = trace["runs"]
    expected = {(case, arm) for case in TASKS for arm in ARMS}
    observed = {(r["task_id"], r["arm"]) for r in records}
    if len(records) != len(expected) or observed != expected:
        raise ValueError("Expected exactly one run per fixture and arm")

    runs = [verify_run(row) for row in records]
    summary = paired_summary(runs)
    claimed_summary = trace["summary"]
    if any(not exact_match(value, claimed_summary.get(key)) for key, value in summary.items()):
        raise ValueError("Reported paired summary does not reproduce")
    bandit = thompson_replay(runs)
    if version == TRACE_VERSION or "offline_thompson_replay" in claimed_summary:
        if not exact_match(bandit, claimed_summary.get("offline_thompson_replay")):
            raise ValueError("Reported offline policy replay does not reproduce")
    return {
        "runs": runs,
        "summary": summary,
        "offline_thompson_replay": bandit,
        "fixture_binding": "fingerprint_verified" if "fixture_sha256" in trace else "legacy_replayed",
        "fixture_sha256": FIXTURE_SHA256,
        "trace_sha256": sha256(contents).hexdigest(),
    }


def require_ready_tasks(candidate, baseline):
    # Raise if any task that was ready in the baseline is no longer ready.
    regressions = sorted(baseline - candidate)
    if regressions:
        raise ValueError("Task-level regressions: " + ", ".join(regressions))


def load_baseline(path, candidate_path):
    # Replay a baseline trace, refusing a comparison of one file with itself.
    if path.resolve() == candidate_path.resolve():
        raise ValueError("Baseline must be a different file from the candidate trace")
    return verify_report(path)


def compare_baseline(candidate, baseline):
    # Fail on a regression, otherwise describe what changed.
    #
    # Tasks are compared one by one because an unchanged total can hide a task
    # that broke while another improved.
    def ready(report):
        # Return the IDs of the contract-arm tasks that are ready for review.
        return {
            row["task_id"]
            for row in report["runs"]
            if row["arm"] == "mcp_contract"
            and review_status(row["attempts"][-1]["public"], row["hidden"]) == "ready_for_human_review"
        }

    current = ready(candidate)
    previous = ready(baseline)
    require_ready_tasks(current, previous)
    if candidate["summary"]["tasks_passed"]["mcp_contract"] < baseline["summary"]["tasks_passed"]["mcp_contract"]:
        raise ValueError("MCP arm failed to retain baseline task pass count")
    return {
        "baseline_trace_sha256": baseline["trace_sha256"],
        "identical_to_candidate": candidate["trace_sha256"] == baseline["trace_sha256"],
        "retained_mcp_ready_tasks": sorted(previous),
        "new_mcp_ready_tasks": sorted(current - previous),
    }


def verify(path, baseline=None):
    # Verify a trace, compare it with a baseline if given, and return its summary.
    report = verify_report(path)
    if baseline is not None:
        compare_baseline(report, load_baseline(baseline, path))
    return report["summary"]


def main():
    # Command-line entry point: check a trace and print its summary.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    try:
        result = verify(args.report, args.baseline)
    except (OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
