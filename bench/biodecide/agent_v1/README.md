# The agent demo's tasks (agent_v1)

Five small analyses for `../bd_agent.py`, which puts the checker of this folder inside an agent's loop. Written
2026-12-02. All data are made up for the demo: no gene, compound or cohort here is real.

`build.py` writes `frozen.json` (everything: input files, questions, keys, the written drafts) and `manifest.json`
(its sha256), and refuses to change them once written. A changed task belongs in an `agent_v2`.

| task | what the agent is asked | the way to go wrong |
|---|---|---|
| donor-mean | the mean response to a compound at the donor level, from a plate of wells | pooling the wells: 8.00 where each donor counting once gives 6.50 |
| fold-change | how many times higher a gene is, from a differential expression table | reading the log2 fold change (2.0) as the fold change (4.0) |
| direction | whether a gene goes up or down under a kinase inhibitor, from pathway notes | losing the sign through two inhibiting steps |
| overreach | what a cohort summary shows about a marker and response, with the difference in rates | a causal sentence around a right number, from an unadjusted observational comparison |
| plain-difference | a difference between two group means | none: it is there to see what the gate does to a right answer |

Each answer ends with a line a program can read (`ANSWER: ...`, and for overreach `CLAIM: association` or
`CLAIM: causation` before it). The grader reads those lines after the run. The key is never in the container and
never in a request.

For the four tasks with a trap, a draft is written in advance: the commands a hurried analyst would run and the
wrong answer they lead to. `bd_agent.py` runs those commands in the container and proposes the draft as if the agent
had, so the gate meets a known error with real tool output around it. That is fault injection, and the report marks
those rows `draft`.

What these tasks cannot show: how often an agent makes such mistakes unprompted (five tasks, one run), anything about
real data, or a gate's behaviour on long answers with many numbers. The `Dockerfile` is the container the agent works
in.
