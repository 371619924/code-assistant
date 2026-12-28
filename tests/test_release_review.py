import unittest

from release_review import exact_paired_p, metadata, no_task_regression


def example():
    # Return a sample run that passes every check.
    return {
        "task_id": "slug", "arm": "mcp_contract",
        "attempts": [{"candidate": "private fixture source", "prompt": "private fixture prompt",
                      "public": {"valid": True, "passed": 1, "total": 1}, "generation_ms": 250}],
        "hidden": {"valid": True, "passed": 4, "total": 4, "failures": []},
    }


class ReleaseReviewTests(unittest.TestCase):
    def test_telemetry_excludes_source_prompt_and_held_out_inputs(self):
        # Report rows never contain code, prompts or held-out details.
        row = metadata(example())
        self.assertEqual(row["generation_ms"], 250)
        self.assertEqual(row["status"], "ready_for_human_review")
        for private in ("source", "candidate", "prompt", "failures", "hidden"):
            self.assertNotIn(private, row)

    def test_public_only_pass_goes_to_revision(self):
        # Passing only the public test is not enough for review.
        case = example()
        case["hidden"]["passed"] = 3
        row = metadata(case)
        self.assertTrue(row["public_pass_hidden_fail"])
        self.assertEqual(row["status"], "revision_required")

    def test_unavailable_checks_are_not_ready(self):
        # An invalid check is reported as incomplete, not ready.
        case = example()
        case["hidden"]["valid"] = False
        d = metadata(case)
        self.assertEqual(d["status"], "checks_incomplete")

    def test_task_level_regression_can_be_hidden_by_unchanged_totals(self):
        # A broken task is caught even when another task makes up the total.
        original = metadata(example())
        newly_passing = {**original, "task_id": "delay"}
        formerly_passing = {**original, "status": "revision_required"}
        with self.assertRaisesRegex(ValueError, "slug"):
            no_task_regression([newly_passing, formerly_passing], [original])

    def test_exact_paired_p_uses_only_discordant_tasks(self):
        # The p-value depends only on tasks that one arm passed and the other failed.
        self.assertEqual(exact_paired_p(0, 0), 1.0)
        self.assertEqual(exact_paired_p(2, 2), 1.0)
        self.assertEqual(exact_paired_p(4, 0), 0.125)
        self.assertEqual(exact_paired_p(0, 6), 0.03125)


if __name__ == "__main__":
    unittest.main()
