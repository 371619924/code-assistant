"""Write a source-free review queue from independently replayed fixture results."""

import argparse
from collections import Counter
import json
from math import ceil, comb, isfinite
from pathlib import Path

from check_gate import compare_baseline, load_baseline, require_ready_tasks, review_status, verify_report
from harness import ARMS, complete


def metadata(row):
    # Reduce a run to counts, timing and status, leaving out code and test inputs.
    drafts = row["attempts"]
    public = drafts[-1]["public"]
    held_out = row["hidden"]
    runtime = sum(attempt["generation_ms"] for attempt in drafts)
    if runtime < 0 or not isfinite(runtime):
        raise ValueError("Expected finite nonnegative generation times")
    return {
        "task_id": row["task_id"],
        "arm": row["arm"],
        "attempts": len(drafts),
        "generation_ms": round(runtime, 2),
        "public_passed": public["passed"],
        "public_total": public["total"],
        "held_out_passed": held_out["passed"],
        "held_out_total": held_out["total"],
        "public_pass_hidden_fail": complete(public) and not complete(held_out),
        "status": review_status(public, held_out),
    }


def no_task_regression(candidate, baseline):
    # Raise if a task that was ready in the baseline rows is no longer ready.
    def ready(rows):
        # Return the IDs of the contract-arm rows that are ready for review.
        return {
            row["task_id"] for row in rows
            if row["arm"] == "mcp_contract" and row["status"] == "ready_for_human_review"
        }

    require_ready_tasks(ready(candidate), ready(baseline))


def summarize(rows):
    # Add up scores, statuses, drafts and p95 generation time for each arm.
    output = {}
    for arm in ARMS:
        group = [row for row in rows if row["arm"] == arm]
        times = sorted(row["generation_ms"] for row in group)
        output[arm] = {
            "runs": len(group),
            "held_out_assertions_passed": sum(r["held_out_passed"] for r in group),
            "held_out_assertions_total": sum(r["held_out_total"] for r in group),
            "public_pass_hidden_fail": sum(r["public_pass_hidden_fail"] for r in group),
            "statuses": dict(Counter(r["status"] for r in group)),
            "p95_generation_ms": times[ceil(len(times) * 0.95) - 1],
            "drafts": sum(r["attempts"] for r in group),
            "repair_attempts": sum(r["attempts"] - 1 for r in group),
        }
    return output


def exact_paired_p(left_only, right_only):
    # Two-sided exact McNemar test on the tasks that only one arm passed.
    discordant = left_only + right_only
    tail = sum(comb(discordant, k) for k in range(min(left_only, right_only) + 1))
    return min(1.0, 2 * tail / 2**discordant)


def markdown(payload):
    # Format the review data as a Markdown report for people to read.
    rows = payload["queue"]
    paired = payload["paired_results"]
    lines = [
        "# Code Assistant Release Review",
        "",
        f"Replayed {paired['paired_tasks']} tasks under both arms. The results cover the fixed synthetic fixtures.",
        "",
        "| Metric | Issue only | MCP contract |",
        "| --- | ---: | ---: |",
    ]
    field_rows = (
        ("Held-out assertions passed", lambda s: f'{s["held_out_assertions_passed"]}/{s["held_out_assertions_total"]}'),
        ("Fully passing held-out tasks", lambda s: s["fully_passing_held_out_tasks"]),
        ("Ready for human review", lambda s: s["statuses"].get("ready_for_human_review", 0)),
        ("Public pass followed by held-out failure", lambda s: s["public_pass_hidden_fail"]),
        ("Drafts generated", lambda s: s["drafts"]),
        ("Repair attempts", lambda s: s["repair_attempts"]),
        ("Captured p95 generation time (ms)", lambda s: f'{s["p95_generation_ms"]:,.0f}'),
    )
    summaries = [
        {**payload["summary"][arm], "fully_passing_held_out_tasks": paired["tasks_passed"][arm]}
        for arm in ARMS
    ]
    left, right = summaries
    lines += [f"| {name} | {render(left)} | {render(right)} |" for name, render in field_rows]
    context_wins = paired["mcp_only_passes"]
    issue_wins = paired["issue_only_passes"]
    lines += [
        "",
        f"Only the MCP arm fully passed on {context_wins} paired tasks. Only the issue-only arm fully passed on {issue_wins}.",
        f"Exact two-sided McNemar p = {payload['paired_exact_p']:.3f} on full-task passes.",
        "Both arms build the prompt in the host, so the difference reflects the contract text, not MCP as a transport.",
        "The captured latency measures model generation time, including any repair. With eight samples per arm, the nearest-rank p95 is the largest observation.",
        "",
        "## Human review queue",
        "",
        "| Task | Arm | Drafts | Public | Held-out | Disposition |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f'| {row["task_id"]} | {row["arm"]} | {row["attempts"]} | '
            f'{row["public_passed"]}/{row["public_total"]} | {row["held_out_passed"]}/{row["held_out_total"]} | '
            f'{row["status"].replace("_", " ")} |'
        )
    lines.extend(["", "A ready disposition is an invitation for human review."])
    if payload.get("baseline") is not None:
        baseline = payload["baseline"]
        retained = ", ".join(baseline["retained_mcp_ready_tasks"]) or "none"
        newly_ready = ", ".join(baseline["new_mcp_ready_tasks"]) or "none"
        lines.extend(["", "## Baseline comparison", "", f"Retained MCP-ready tasks: {retained}.",
                      f"New MCP-ready tasks: {newly_ready}."])
        if baseline["identical_to_candidate"]:
            lines.extend(["", "The candidate trace is identical to the baseline, so this run adds no new evidence."])
    return "\n".join(lines) + "\n"


def build_review(path, baseline=None):
    # Verify a trace and collect everything the report needs.
    #
    # If a baseline is given, a task-level regression raises ValueError.
    report = verify_report(path)
    comparison = None
    if baseline is not None:
        comparison = compare_baseline(report, load_baseline(baseline, path))
    rows = [metadata(row) for row in report["runs"]]
    return {
        "scope": "paired fixture replay; human review queue",
        "verification": {
            "fixture_binding": report["fixture_binding"],
            "fixture_sha256": report["fixture_sha256"],
            "trace_sha256": report["trace_sha256"],
            "public_drafts_replayed": sum(len(row["attempts"]) for row in report["runs"]),
            "held_out_candidates_replayed": len(report["runs"]),
        },
        "summary": summarize(rows),
        "paired_results": report["summary"],
        "paired_exact_p": exact_paired_p(
            report["summary"]["mcp_only_passes"], report["summary"]["issue_only_passes"]
        ),
        "offline_thompson_replay": report["offline_thompson_replay"],
        "baseline": comparison,
        "queue": rows,
    }


def main():
    # Command-line entry point: verify a trace and write the review files.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    try:
        paths = [args.output] + ([args.markdown] if args.markdown is not None else [])
        sources = {args.report.resolve()} | ({args.baseline.resolve()} if args.baseline is not None else set())
        outputs = {path.resolve() for path in paths}
        if sources & outputs or len(outputs) != len(paths):
            raise ValueError("Use distinct paths for inputs and review outputs")
        payload = build_review(args.report, args.baseline)
        args.output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if args.markdown is not None:
            args.markdown.write_text(markdown(payload), encoding="utf-8")
    except (OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError) as error:
        parser.error(str(error))
    print(json.dumps(payload["summary"], indent=2))


if __name__ == "__main__":
    main()
