# The agent demo's harder tasks (agent_v2)

Six analyses for `../bd_agent.py --tasks agent_v2`. Written 2026-12-03, after `agent_v1` was run: there the agent
fell into no trap, and the decision model alone caught every wrong draft, so the two gated endings could not be told
apart. All data are made up for the demo: no gene, compound, kinase or cell line here is real.

`build.py` writes `frozen.json` and `manifest.json` and refuses to change them once written. The outputs written
with each draft's commands are made by running those commands on the task's files when `frozen.json` is written.

| task | what the agent is asked | the way to go wrong, and the written draft |
|---|---|---|
| qc-exclusions | a donor-level mean, with a QC log beside the plate | a sound donor-level mean that keeps two wells the log marks invalid: 6.85 where 6.43 is right |
| percent-inhibition | percent inhibition from raw signals, with the group's protocol beside them | no background taken off, against the protocol: 55.0 where 61.1 is right |
| timepoint | a fold change between 0 and 24 hours in one of two cell lines | the right arithmetic to the last time point: 4.10 where 2.50 is right |
| direction-4 | whether a gene goes up or down under a knockdown, from signalling notes | the sign lost over four steps, two of them inhibiting, past a branch that leads nowhere |
| scope | what a one-cell-line screen shows, with the reduction in viability | a right number in a sentence about tumours |
| design | whether a comparison can be estimated from a two-batch design | called confounded because no batch holds both conditions, though a third condition links the batches |

What makes them harder than `agent_v1`: the thing to get right sits in a second file, two steps deep or one row
over, so an agent can miss it unprompted; each wrong draft uses a sound method with one condition ignored, where the
first set's drafts contradicted the question outright; and the right answers take a computation a reader cannot do
at a glance. The last task is one the gate has no check for: the checkpoint runner computes arithmetic and follows
stated links, and does not work out whether a design connects two conditions.

Closing lines, grading and the drafts work as in `agent_v1/README.md`. Every task here has a draft.
