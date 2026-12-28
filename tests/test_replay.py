import copy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from check_gate import compare_baseline, verify_report
from evaluator import FIXTURE_SHA256, TASKS, score
from harness import TRACE_VERSION, paired_summary, thompson_replay
from release_review import build_review, markdown


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "evidence/live-result.json"


class ReplayTests(unittest.TestCase):
    def setUp(self):
        # Load a fresh copy of the archived trace and a temporary path for each test.
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.trace_path = Path(directory.name) / "trace.json"
        self.trace = json.loads(ARCHIVE.read_text(encoding="utf-8"))

    def save(self):
        # Write the current trace to the temporary file and return its path.
        self.trace_path.write_text(json.dumps(self.trace), encoding="utf-8")
        return self.trace_path

    def test_rejects_inconsistent_public_evidence_on_first_and_last_draft(self):
        # A changed public score is caught on either draft.
        for index in (0, 1):
            with self.subTest(draft=index + 1):
                self.trace = json.loads(ARCHIVE.read_text(encoding="utf-8"))
                self.trace["runs"][0]["attempts"][index]["public"]["passed"] = 1
                with self.assertRaisesRegex(ValueError, rf"Public results differ.*draft {index + 1}"):
                    verify_report(self.save())

    def test_rejects_fixture_mismatch_before_scoring(self):
        # A trace made from different tasks is rejected before any code runs.
        self.trace.update(schema_version=TRACE_VERSION, fixture_sha256="0" * 64)
        with patch("check_gate.score") as scorer:
            with self.assertRaisesRegex(ValueError, "fixture fingerprint"):
                verify_report(self.save())
            scorer.assert_not_called()

    def test_rejects_recorded_public_success_with_extra_retry(self):
        # A repair recorded after a public pass is rejected.
        first = self.trace["runs"][0]
        first["attempts"][0] = copy.deepcopy(self.trace["runs"][1]["attempts"][0])
        with self.assertRaisesRegex(ValueError, "Unexpected repair after public success"):
            verify_report(self.save())

    def test_rejects_missing_pair_and_extra_recorded_tools(self):
        # Missing runs and unexpected tool calls are rejected.
        removed = self.trace["runs"].pop()
        with self.assertRaisesRegex(ValueError, "exactly one run per fixture and arm"):
            verify_report(self.save())
        self.trace["runs"].append(removed)
        self.trace["runs"][0]["calls"].append("get_contract")
        with self.assertRaisesRegex(ValueError, "Recorded tool sequence differs"):
            verify_report(self.save())

    def test_rejects_inconsistent_held_out_and_policy_evidence(self):
        # Changed held-out scores and policy results are rejected.
        hidden = self.trace["runs"][0]["hidden"]
        prior_count = hidden["passed"]
        hidden["passed"] = hidden["total"]
        with self.assertRaisesRegex(ValueError, "Held-out results differ"):
            verify_report(self.save())
        hidden["passed"] = prior_count
        self.trace["summary"]["offline_thompson_replay"]["mean_reward"] = 8
        with self.assertRaisesRegex(ValueError, "offline policy replay does not reproduce"):
            verify_report(self.save())

    def test_versioned_review_replays_all_attempts_and_keeps_report_source_free(self):
        # The full report has the expected numbers and contains no model code.
        self.trace.update(schema_version=TRACE_VERSION, fixture_sha256=FIXTURE_SHA256)
        path = self.save()
        result = build_review(path, ARCHIVE)
        verified = result["verification"]
        self.assertEqual(verified["fixture_binding"], "fingerprint_verified")
        self.assertEqual(verified["public_drafts_replayed"], 24)
        self.assertEqual(verified["held_out_candidates_replayed"], 16)
        self.assertEqual(result["paired_results"]["tasks_passed"], {"issue_only": 0, "mcp_contract": 4})
        self.assertEqual(result["summary"]["mcp_contract"]["p95_generation_ms"], 8230)
        self.assertEqual(result["baseline"]["retained_mcp_ready_tasks"], ["bucket", "delay", "priority", "status"])
        rendered = markdown(result)
        self.assertIn("| Held-out assertions passed | 10/32 | 24/32 |", rendered)
        self.assertIn("p = 0.125", rendered)
        self.assertIn("## Human review queue", rendered)
        serialized = json.dumps(result)
        self.assertNotIn('"candidate"', serialized)
        self.assertNotIn('"prompt"', serialized)
        self.assertNotIn('"failures"', serialized)

    def test_baseline_comparison_rejects_swapped_ready_task_with_same_total(self):
        # Swapping a passing and a failing task is caught although the total is equal.
        baseline = verify_report(ARCHIVE)
        candidate = copy.deepcopy(baseline)
        contextual = {r["task_id"]: r for r in candidate["runs"] if r["arm"] == "mcp_contract"}
        contextual["delay"]["hidden"], contextual["retry"]["hidden"] = (
            contextual["retry"]["hidden"], contextual["delay"]["hidden"]
        )
        with self.assertRaisesRegex(ValueError, "Task-level regressions: delay"):
            compare_baseline(candidate, baseline)

    def save_regressed_delay(self):
        # Save a trace whose evidence is self-consistent but whose delay task got worse.
        source = "def retry_delay(attempt):\n    return attempt * 2 + 1"
        task = TASKS["delay"]
        row = next(r for r in self.trace["runs"] if (r["task_id"], r["arm"]) == ("delay", "mcp_contract"))
        row["attempts"][0].update(candidate=source, public=score(task, source, "public"))
        row["hidden"] = score(task, source, "hidden")
        self.trace["summary"] = paired_summary(self.trace["runs"])
        self.trace["summary"]["offline_thompson_replay"] = thompson_replay(self.trace["runs"])
        return self.save()

    def run_cli(self, script, *args):
        # Run one of the project's scripts as a user would and capture its output.
        return subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], capture_output=True, text=True)

    def test_both_commands_fail_on_a_consistent_regression(self):
        # Both commands exit with an error when a task really gets worse.
        path = self.save_regressed_delay()
        verify_report(path)  # Valid on its own: only the baseline exposes the regression.
        output = path.with_name("review.json")
        for script, extra in (("check_gate.py", ()), ("release_review.py", ("--output", output))):
            with self.subTest(script=script):
                result = self.run_cli(script, path, "--baseline", ARCHIVE, *extra)
                self.assertEqual(result.returncode, 2)
                self.assertIn("Task-level regressions: delay", result.stderr)
        self.assertFalse(output.exists())

    def test_both_commands_reject_a_trace_as_its_own_baseline(self):
        # Neither command accepts one file as both candidate and baseline.
        path = self.save()
        output = path.with_name("review.json")
        for script, extra in (("check_gate.py", ()), ("release_review.py", ("--output", output))):
            with self.subTest(script=script):
                result = self.run_cli(script, path, "--baseline", path, *extra)
                self.assertEqual(result.returncode, 2)
                self.assertIn("Baseline must be a different file", result.stderr)

    def test_review_says_when_candidate_and_baseline_are_identical(self):
        # The report says so when the candidate adds no new evidence.
        path = self.trace_path
        path.write_bytes(ARCHIVE.read_bytes())
        self.assertIn("adds no new evidence", markdown(build_review(path, ARCHIVE)))
        self.trace["note"] = "another capture"
        self.assertNotIn("adds no new evidence", markdown(build_review(self.save(), ARCHIVE)))
