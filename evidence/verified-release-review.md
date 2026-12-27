# Code Assistant Release Review

Replayed 8 tasks under both arms. The results cover the fixed synthetic fixtures.

| Metric | Issue only | MCP contract |
| --- | ---: | ---: |
| Held-out assertions passed | 10/32 | 24/32 |
| Fully passing held-out tasks | 0 | 4 |
| Ready for human review | 0 | 4 |
| Public pass followed by held-out failure | 3 | 3 |
| Drafts generated | 14 | 10 |
| Repair attempts | 6 | 2 |
| Captured p95 generation time (ms) | 6,468 | 8,230 |

Only the MCP arm fully passed on 4 paired tasks. Only the issue-only arm fully passed on 0.
Exact two-sided McNemar p = 0.125 on full-task passes.
Both arms build the prompt in the host, so the difference reflects the contract text, not MCP as a transport.
The captured latency measures model generation time, including any repair. With eight samples per arm, the nearest-rank p95 is the largest observation.

## Human review queue

| Task | Arm | Drafts | Public | Held-out | Disposition |
| --- | --- | ---: | ---: | ---: | --- |
| slug | issue_only | 2 | 0/1 | 3/4 | revision required |
| slug | mcp_contract | 1 | 1/1 | 2/4 | revision required |
| issue-key | mcp_contract | 2 | 0/1 | 0/4 | revision required |
| issue-key | issue_only | 2 | 0/1 | 0/4 | revision required |
| priority | issue_only | 2 | 0/1 | 0/4 | revision required |
| priority | mcp_contract | 2 | 1/1 | 4/4 | ready for human review |
| retry | mcp_contract | 1 | 1/1 | 3/4 | revision required |
| retry | issue_only | 1 | 1/1 | 2/4 | revision required |
| bucket | issue_only | 2 | 1/1 | 2/4 | revision required |
| bucket | mcp_contract | 1 | 1/1 | 4/4 | ready for human review |
| remaining | mcp_contract | 1 | 1/1 | 3/4 | revision required |
| remaining | issue_only | 1 | 1/1 | 3/4 | revision required |
| status | issue_only | 2 | 0/1 | 0/4 | revision required |
| status | mcp_contract | 1 | 1/1 | 4/4 | ready for human review |
| delay | mcp_contract | 1 | 1/1 | 4/4 | ready for human review |
| delay | issue_only | 2 | 0/1 | 0/4 | revision required |

A ready disposition is an invitation for human review.

## Baseline comparison

Retained MCP-ready tasks: bucket, delay, priority, status.
New MCP-ready tasks: none.

The candidate trace is identical to the baseline, so this run adds no new evidence.
