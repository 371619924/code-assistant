# Code Delivery Evaluation Harness

This project tests whether giving a code assistant a task-specific repository contract helps it deliver a correct patch. It compares two workflows on the same eight synthetic Python issues, replays the saved candidates against public and held-out tests, and produces a review queue with the evidence for each disposition.

## Run the offline review

From the project root on Linux or WSL, use Python 3.12. The following commands use the standard library and the captured local-model trace.

```sh
python check_gate.py evidence/live-result.json
python release_review.py candidate/trace.json --baseline evidence/live-result.json --output review.json --markdown review.md
```

Open [the included review](evidence/verified-release-review.md) for the per-task results and available review candidates. The JSON contains the same queue, the baseline comparison, and trace and fixture fingerprints. `evidence/live-result.json` is the approved baseline and `candidate/trace.json` is the capture under review. The committed candidate is currently a copy of the baseline, and the review says so. To review a new capture, replace `candidate/trace.json`. Both commands refuse to use one file as its own baseline.

To run all tests, including the real MCP stdio tests, install the pinned Python dependencies and run the suite.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## How the comparison works

Each issue defines a function signature, a brief request, a repository contract, one public example, and four held-out cases. Both arms receive the issue and the public example. Only the contextual arm receives the contract through `get_contract`. The host starts an MCP stdio session scoped to one task ID and alternates the arm order across tasks. The model server resets its chat history on each request. The host calls the MCP tools in a fixed order. The model never sees or chooses a tool, so this is a host-orchestrated workflow rather than an autonomous agent.

The host invokes the same public checker for both arms. A public failure permits one repair using the public feedback. The host checks the final draft against the held-out cases after generation ends. That separation prevents the run from using its final answers as repair hints. The evaluator accepts a restricted Python function for the bundled fixtures and executes it in a worker with CPU, address-space, and wall-clock limits. Replay only trusted fixture traces. A production evaluator would require dedicated execution isolation.

## Evidence and review rules

`check_gate.py` checks that every task has exactly one run in each arm. It checks the recorded tool sequence, verifies the one-repair limit, replays the public checks for each submitted draft, and replays the held-out checks for the final draft. It also recomputes the paired summary and seeded policy replay. New captures record a schema version and a fingerprint of the fixture definitions. The legacy capture has no embedded fingerprint and is verified by replaying its candidates against the current fixture set.

`release_review.py` builds review rows from the replayed checks. A valid public and held-out pass is **ready for human review**. A valid run with a failed assertion **requires revision**. An invalid or failed evaluator result leaves the **checks incomplete**. The published report contains counts, dispositions, and captured timing. Candidate source, prompts, and held-out inputs are excluded from that report. The raw archive remains the input for code replay.

The baseline check in both entry points preserves every previously review-ready MCP task and the MCP arm’s overall full held-out pass count. This catches a task that regresses while another one improves and keeps the overall count flat. A ready disposition always hands off to a person for review.

GitHub Actions gates `candidate/trace.json` on every push and pull request. A pull request is compared with the baseline on its target branch, so it cannot lower its own bar by editing the baseline. Changing the fixtures or the approved baseline therefore needs a deliberate push to the target branch.

## Results from the captured run

The issue-only arm passed **10 of 32 held-out assertions** and fully passed **0 of 8 tasks**. The MCP-contract arm passed **24 of 32 assertions** and fully passed **4 of 8 tasks**. Four tasks passed only in the MCP arm, which gives an exact two-sided McNemar p of 0.125. Eight tasks are too few to call this difference statistically significant. The remaining four passed in neither arm. Each arm had three final candidates that passed the public example but failed at least one held-out case.

The contextual slug draft passed the public example but collapsed repeated hyphens, violating the contract. Its held-out score was 2 of 4, so the review queue marked it for revision. The contextual priority draft went the other direction. After its first public failure, the repair passed the public check and all four held-out cases.

The issue-only arm used **14 drafts**, including six repairs. The contextual arm used **10 drafts**, including two repairs. Their captured nearest-rank p95 generation times were **6,468 ms** and **8,230 ms**. At eight paired tasks, each p95 is the slowest arm run in this capture. The timings cover model generation and repairs, separate from transport and evaluator overhead.

The seeded Thompson-sampling experiment reuses the captured rewards for both arms. It updates only the arm selected at each decision. It averaged **2.535 full passes per eight-task episode** over 200 shuffled episodes, while a fixed contextual policy passed four tasks in the same trace. This exercise demonstrates exploration and posterior updates on a known reward table.

## Interview discussion

**Why use a paired design?** Both arms face the same functions and are judged by the same checks, so task difficulty is shared. The context condition introduces the contract text through MCP. The result estimates the effect of having that text. It is not evidence for MCP itself: the host fetches the contract and places it in the prompt, so embedding the same contract directly would give the model an identical prompt. The held-out cases also test rules that only the contract states, so the issue-only arm must guess them. Testing MCP itself would need a design where the model decides when to call the tool. A length-matched but irrelevant contract would be a useful control.

**Why count both assertions and fully passing tasks?** Assertion totals expose partial progress. Full-task pass counts require every held-out behavior to work. The release queue also requires the final public check because a hidden-only success can still violate the public example. The slug case demonstrates why one public pass gives weak evidence.

**How do you know the reviewer can trust the results?** Both reporting commands replay the saved function against the fixture checks. The tests cover inconsistent public and held-out evidence, invalid retry sequences, missing pairs, fingerprint mismatches, and a task regression hidden by unchanged totals. An integration test uses actual MCP stdio and a deterministic HTTP model stub to exercise a failed public draft, feedback, a successful repair, and held-out validation.

**What would you improve before using this on real repositories?** Start with a larger, independently held-out task set, run multiple models and seeds, and assess correctness at the task level. Record model and prompt versions and measure end-to-end time and token usage. Use stronger isolated execution for repository code. Report confidence intervals as well as the paired test, and compare the bandit against fixed policies on new tasks before relying on it for routing.

## Generate a fresh model capture

The archived generation used Qwen2.5-Coder 1.5B locally on a CPU at temperature zero. A fresh capture requires a local GGUF file for that model, Node.js 22 or later, and the Python dependencies listed above.

```sh
(cd model && npm ci)
node model/server.mjs /path/to/qwen-coder.gguf
```

In a second terminal, run `python harness.py --output run.json` and then run the release reviewer with `run.json` as its candidate trace. Record the model file and runtime with any new result. The bundled review replays the original capture and its saved timings.
