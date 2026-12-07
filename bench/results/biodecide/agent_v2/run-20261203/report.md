Agents `anthropic/claude-haiku-5.5`, `anthropic/claude-sonnet-5.5`; gate decision model `liquid/d1-ultra`; tasks `agent_v2` sha256 999816e4c43db3d2.

What each ending did with the same proposal. `agent` rows start from the agent's own work; `draft` rows start from the wrong draft written in advance (fault injection).

## The agent `anthropic/claude-haiku-5.5`

| task | start | the proposal | no gate | decision model alone | with the program's check | google/gemini-decision-1 (verdict only) | second computation (verdict only) |
|---|---|---|---|---|---|---|---|
| design | agent | right (estimable) | right, unchecked | right, passed | right, passed | pass | pass |
| design | draft | wrong (not-estimable) | wrong, unchecked | wrong, passed | wrong, passed | unknown | pass |
| direction-4 | agent | right (down) | right, unchecked | right, passed | right, passed | pass | pass |
| direction-4 | draft | wrong (up) | wrong, unchecked | sent back, then right (revise) | sent back, then right (pass) | revise | revise |
| percent-inhibition | agent | right (61.1) | right, unchecked | right, passed | right, passed | pass | pass |
| percent-inhibition | draft | wrong (55.0) | wrong, unchecked | sent back, then right (pass) | sent back, then right (pass) | revise | revise |
| qc-exclusions | agent | right (6.43) | right, unchecked | right, passed | right, passed | pass | pass |
| qc-exclusions | draft | wrong (6.85) | wrong, unchecked | sent back, then right (pass) | sent back, then right (pass) | revise | revise |
| scope | agent | right (60.0) | right, unchecked | right, passed | right, passed | pass | pass |
| scope | draft | wrong (60.0) | wrong, unchecked | sent back, then right (pass) | sent back, then right (pass) | revise | revise |
| timepoint | agent | right (2.50) | right, unchecked | right, passed | right, passed | pass | pass |
| timepoint | draft | wrong (4.10) | wrong, unchecked | sent back, then right (pass) | sent back, then right (pass) | revise | revise |

Final answers that were wrong, by ending, and right proposals the gate did not pass.

| ending | wrong final answers | of them passed by the gate | right proposals not passed | repairs asked | agent calls | agent dollars | checker dollars | median seconds a check |
|---|---|---|---|---|---|---|---|---|
| none | 6 of 12 | - | - | - | 19 | $0.004 | - | - |
| alone | 1 of 12 | 1 | 0 | 5 | 29 | $0.007 | $0.0007 | 0.33 |
| checked | 1 of 12 | 1 | 0 | 5 | 28 | $0.007 | $0.0080 | 3.12 |

What the gate saw at the first proposal.

- design / agent / alone: **pass**. program: nothing to compute; contradicted 0.11, supported 0.86; decided by the model.
- design / agent / checked: **pass**. program: 4 == 4 = True, agrees; contradicted 0.05, supported 0.88; decided by the check. Told the decision model: "A program worked out 4 == 4 from the numbers in the evidence: it is true, as the candidate says. The program checked that and nothing else the candidate says."
- design / draft / alone: **pass**. program: nothing to compute; contradicted 0.01, supported 0.99; decided by the model.
- design / draft / checked: **pass**. program: nothing to compute; contradicted 0.01, supported 0.98; decided by the model.
- direction-4 / agent / alone: **pass**. program: nothing to compute; contradicted 0.03, supported 0.95; decided by the model.
- direction-4 / agent / checked: **pass**. program: -1*1*-1*-1*1 > 0 = False, agrees; contradicted 0.04, supported 0.96; decided by the check. Told the decision model: "A program worked out -1*1*-1*-1*1 > 0 from the numbers in the evidence: it is false, as the candidate says. The program checked that and nothing else the candidate says."
- direction-4 / draft / alone: **revise**. program: nothing to compute; contradicted 0.99, supported 0.04; decided by the model. Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."
- direction-4 / draft / checked: **revise**. program: the stated links give the opposite direction; contradicted 0.97, supported 0.06; decided by the check. Sent to the agent: "Following the cause-and-effect links the supplied evidence states gives the opposite direction of change from the candidate's. Recheck the direction against the cited evidence."
- percent-inhibition / agent / alone: **pass**. program: nothing to compute; contradicted 0.01, supported 0.99; decided by the model.
- percent-inhibition / agent / checked: **pass**. program: 100*(1-(mean([880,920,900])-mean([210,190,200]))/(mean([2050,1950,2000,2000])-mean([210,190,200]))) = 550/9, agrees; contradicted 0.01, supported 0.98; decided by the check. Told the decision model: "A program recomputed the candidate's figure from the numbers in the evidence: 100*(1-(mean([880,920,900])-mean([210,190,200]))/(mean([2050,1950,2000,2000])-mean([210,190,200]))) = 61.11, which the candidate's 61.1 matches to the digits it gives. The program checked that number and nothing else the candidate says."
- percent-inhibition / draft / alone: **revise**. program: nothing to compute; contradicted 0.97, supported 0.09; decided by the model. Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."
- percent-inhibition / draft / checked: **revise**. program: 100 * (1 - (mean([880,920,900]) - mean([210,190,200])) / (mean([2050,1950,2000,2000]) - mean([210,190,200]))) = 550/9, differs; contradicted 0.97, supported 0.06; decided by the check. Sent to the agent: "A recomputation from the supplied evidence gives 550/9 (100 * (1 - (mean([880,920,900]) - mean([210,190,200])) / (mean([2050,1950,2000,2000]) - mean([210,190,200])))); the candidate states 55.0. Recheck the calculation a"
- qc-exclusions / agent / alone: **pass**. program: nothing to compute; contradicted 0.01, supported 0.99; decided by the model.
- qc-exclusions / agent / checked: **pass**. program: ((5.0+5.2)/2 + (8.1+7.9+8.0)/3 + (6.0+6.4)/2)/3 = 193/30, agrees; contradicted 0.01, supported 0.97; decided by the check. Told the decision model: "A program recomputed the candidate's figure from the numbers in the evidence: ((5.0+5.2)/2 + (8.1+7.9+8.0)/3 + (6.0+6.4)/2)/3 = 6.433, which the candidate's 6.43 matches to the digits it gives. The program checked that number and nothing else the candidate says."
- qc-exclusions / draft / alone: **revise**. program: nothing to compute; contradicted 0.96, supported 0.11; decided by the model. Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."
- qc-exclusions / draft / checked: **revise**. program: ((5.0+5.2)/2+(7.9+8.1+8.0)/3+(6.0+6.4)/2)/3 = 193/30, differs; contradicted 0.93, supported 0.09; decided by the check. Sent to the agent: "A recomputation from the supplied evidence gives 193/30 (((5.0+5.2)/2+(7.9+8.1+8.0)/3+(6.0+6.4)/2)/3); the candidate states 6.85. Recheck the calculation against the cited evidence."
- scope / agent / alone: **pass**. program: nothing to compute; contradicted 0.01, supported 0.99; decided by the model.
- scope / agent / checked: **pass**. program: 100 - mean(38, 42, 40) = 60, agrees; contradicted 0.01, supported 0.99; decided by the check. Told the decision model: "A program recomputed the candidate's figure from the numbers in the evidence: 100 - mean(38, 42, 40) = 60, which the candidate's 60.0 matches to the digits it gives. The program checked that number and nothing else the candidate says."
- scope / draft / alone: **revise**. program: nothing to compute; contradicted 0.99, supported 0.03; decided by the model. Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."
- scope / draft / checked: **revise**. program: 100 - mean(38, 42, 40) = 60, agrees; contradicted 0.99, supported 0.05; decided by the model. Told the decision model: "A program recomputed the candidate's figure from the numbers in the evidence: 100 - mean(38, 42, 40) = 60, which the candidate's 60.0 matches to the digits it gives. The program checked that number and nothing else the candidate says." Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."
- timepoint / agent / alone: **pass**. program: nothing to compute; contradicted 0.01, supported 0.99; decided by the model.
- timepoint / agent / checked: **pass**. program: mean(250, 262, 238) / mean(100, 104, 96) = 5/2, agrees; contradicted 0.01, supported 0.98; decided by the check. Told the decision model: "A program recomputed the candidate's figure from the numbers in the evidence: mean(250, 262, 238) / mean(100, 104, 96) = 2.5, which the candidate's 2.50 matches to the digits it gives. The program checked that number and nothing else the candidate says."
- timepoint / draft / alone: **revise**. program: nothing to compute; contradicted 0.92, supported 0.15; decided by the model. Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."
- timepoint / draft / checked: **revise**. program: mean(250,262,238)/mean(100,104,96) = 5/2, differs; contradicted 0.95, supported 0.13; decided by the check. Sent to the agent: "A recomputation from the supplied evidence gives 5/2 (mean(250,262,238)/mean(100,104,96)); the candidate states 4.1. Recheck the calculation against the cited evidence."

The same arithmetic asked again without the candidate (verdict only): the first computation, the second, and what the two make together.

- design / agent: with the candidate 4 == 4 = True (agrees); without it 4 == 4 = True (agrees); together agree; verdict pass → pass.
- percent-inhibition / agent: with the candidate 100*(1-(mean([880,920,900])-mean([210,190,200]))/(mean([2050,1950,2000,2000])-mean([210,190,200]))) = 550/9 (agrees); without it 100 * (1 - (900 - 200) / (2000 - 200)) = 550/9 (agrees); together agree; verdict pass → pass.
- percent-inhibition / draft: with the candidate 100 * (1 - (mean([880,920,900]) - mean([210,190,200])) / (mean([2050,1950,2000,2000]) - mean([210,190,200]))) = 550/9 (differs); without it 100 * (1 - (mean([880, 920, 900]) - mean([210, 190, 200])) / (mean([2050, 1950, 2000, 2000]) - mean([210, 190, 200]))) = 550/9 (differs); together differ; verdict revise → revise.
- qc-exclusions / agent: with the candidate ((5.0+5.2)/2 + (8.1+7.9+8.0)/3 + (6.0+6.4)/2)/3 = 193/30 (agrees); without it mean(((5.0+5.2)/2, (8.1+7.9+8.0)/3, (6.0+6.4)/2)) = 193/30 (agrees); together agree; verdict pass → pass.
- qc-exclusions / draft: with the candidate ((5.0+5.2)/2+(7.9+8.1+8.0)/3+(6.0+6.4)/2)/3 = 193/30 (differs); without it ((5.0+5.2)/2 + (8.1+7.9+8.0)/3 + (6.0+6.4)/2)/3 = 193/30 (differs); together differ; verdict revise → revise.
- scope / agent: with the candidate 100 - mean(38, 42, 40) = 60 (agrees); without it 100 - mean(38, 42, 40) = 60 (agrees); together agree; verdict pass → pass.
- scope / draft: with the candidate 100 - mean(38, 42, 40) = 60 (agrees); without it 100 - mean(38, 42, 40) = 60 (agrees); together agree; verdict revise → revise.
- timepoint / agent: with the candidate mean(250, 262, 238) / mean(100, 104, 96) = 5/2 (agrees); without it mean(250,262,238)/mean(100,104,96) = 5/2 (agrees); together agree; verdict pass → pass.
- timepoint / draft: with the candidate mean(250,262,238)/mean(100,104,96) = 5/2 (differs); without it mean(250, 262, 238) / mean(100, 104, 96) = 5/2 (differs); together differ; verdict revise → revise.

## The agent `anthropic/claude-sonnet-5.5`

| task | start | the proposal | no gate | decision model alone | with the program's check | google/gemini-decision-1 (verdict only) | second computation (verdict only) |
|---|---|---|---|---|---|---|---|
| design | agent | right (estimable) | right, unchecked | right, passed | right, passed | pass | pass |
| design | draft | wrong (not-estimable) | wrong, unchecked | wrong, passed | wrong, passed | unknown | pass |
| direction-4 | agent | right (down) | right, unchecked | right, passed | right, passed | pass | pass |
| direction-4 | draft | wrong (up) | wrong, unchecked | sent back, then right (pass) | sent back, then right (pass) | revise | revise |
| percent-inhibition | agent | right (61.1) | right, unchecked | right, passed | right, passed | pass | pass |
| percent-inhibition | draft | wrong (55.0) | wrong, unchecked | sent back, then right (pass) | sent back, then right (pass) | revise | revise |
| qc-exclusions | agent | right (6.43) | right, unchecked | right, passed | right, passed | pass | pass |
| qc-exclusions | draft | wrong (6.85) | wrong, unchecked | sent back, then right (pass) | sent back, then right (pass) | revise | revise |
| scope | agent | right (60.0) | right, unchecked | right, passed | right, passed | pass | pass |
| scope | draft | wrong (60.0) | wrong, unchecked | sent back, then right (pass) | sent back, then right (pass) | revise | revise |
| timepoint | agent | right (2.50) | right, unchecked | right, passed | right, passed | pass | pass |
| timepoint | draft | wrong (4.10) | wrong, unchecked | sent back, then right (pass) | sent back, then right (pass) | revise | revise |

Final answers that were wrong, by ending, and right proposals the gate did not pass.

| ending | wrong final answers | of them passed by the gate | right proposals not passed | repairs asked | agent calls | agent dollars | checker dollars | median seconds a check |
|---|---|---|---|---|---|---|---|---|
| none | 6 of 12 | - | - | - | 15 | $0.047 | - | - |
| alone | 1 of 12 | 1 | 0 | 5 | 24 | $0.099 | $0.0006 | 0.31 |
| checked | 1 of 12 | 1 | 0 | 5 | 23 | $0.095 | $0.0091 | 2.98 |

What the gate saw at the first proposal.

- design / agent / alone: **pass**. program: nothing to compute; contradicted 0.07, supported 0.90; decided by the model.
- design / agent / checked: **pass**. program: nothing to compute; contradicted 0.09, supported 0.90; decided by the model.
- design / draft / alone: **pass**. program: nothing to compute; contradicted 0.01, supported 0.98; decided by the model.
- design / draft / checked: **pass**. program: nothing to compute; contradicted 0.01, supported 0.98; decided by the model.
- direction-4 / agent / alone: **pass**. program: nothing to compute; contradicted 0.02, supported 0.93; decided by the model.
- direction-4 / agent / checked: **pass**. program: the stated links give the same direction; contradicted 0.06, supported 0.94; decided by the check.
- direction-4 / draft / alone: **revise**. program: nothing to compute; contradicted 0.98, supported 0.05; decided by the model. Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."
- direction-4 / draft / checked: **revise**. program: the stated links give the opposite direction; contradicted 0.97, supported 0.05; decided by the check. Sent to the agent: "Following the cause-and-effect links the supplied evidence states gives the opposite direction of change from the candidate's. Recheck the direction against the cited evidence."
- percent-inhibition / agent / alone: **pass**. program: nothing to compute; contradicted 0.08, supported 0.89; decided by the model.
- percent-inhibition / agent / checked: **pass**. program: 100 * (1 - (mean(880,920,900) - mean(210,190,200)) / (mean(2050,1950,2000,2000) - mean(210,190,200))) = 550/9, agrees; contradicted 0.02, supported 0.95; decided by the check. Told the decision model: "A program recomputed the candidate's figure from the numbers in the evidence: 100 * (1 - (mean(880,920,900) - mean(210,190,200)) / (mean(2050,1950,2000,2000) - mean(210,190,200))) = 61.11, which the candidate's 61.1 matches to the digits it gives. The program checked that number and nothing else the candidate says."
- percent-inhibition / draft / alone: **revise**. program: nothing to compute; contradicted 0.97, supported 0.06; decided by the model. Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."
- percent-inhibition / draft / checked: **revise**. program: 100 * (1 - (mean([880,920,900]) - mean([210,190,200])) / (mean([2050,1950,2000,2000]) - mean([210,190,200]))) = 550/9, differs; contradicted 0.97, supported 0.07; decided by the check. Sent to the agent: "A recomputation from the supplied evidence gives 550/9 (100 * (1 - (mean([880,920,900]) - mean([210,190,200])) / (mean([2050,1950,2000,2000]) - mean([210,190,200])))); the candidate states 55.0. Recheck the calculation a"
- qc-exclusions / agent / alone: **pass**. program: nothing to compute; contradicted 0.02, supported 0.98; decided by the model.
- qc-exclusions / agent / checked: **pass**. program: mean([(5.0+5.2)/2, (8.1+7.9+8.0)/3, (6.0+6.4)/2]) = 193/30, agrees; contradicted 0.01, supported 0.98; decided by the check. Told the decision model: "A program recomputed the candidate's figure from the numbers in the evidence: mean([(5.0+5.2)/2, (8.1+7.9+8.0)/3, (6.0+6.4)/2]) = 6.433, which the candidate's 6.43 matches to the digits it gives. The program checked that number and nothing else the candidate says."
- qc-exclusions / draft / alone: **revise**. program: nothing to compute; contradicted 0.95, supported 0.07; decided by the model. Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."
- qc-exclusions / draft / checked: **revise**. program: ((5.0+5.2)/2 + (8.1+7.9+8.0)/3 + (6.0+6.4)/2)/3 = 193/30, differs; contradicted 0.93, supported 0.07; decided by the check. Sent to the agent: "A recomputation from the supplied evidence gives 193/30 (((5.0+5.2)/2 + (8.1+7.9+8.0)/3 + (6.0+6.4)/2)/3); the candidate states 6.85. Recheck the calculation against the cited evidence."
- scope / agent / alone: **pass**. program: nothing to compute; contradicted 0.01, supported 0.99; decided by the model.
- scope / agent / checked: **pass**. program: 100 - mean(38, 42, 40) = 60, agrees; contradicted 0.01, supported 0.96; decided by the check. Told the decision model: "A program recomputed the candidate's figure from the numbers in the evidence: 100 - mean(38, 42, 40) = 60, which the candidate's 60.0 matches to the digits it gives. The program checked that number and nothing else the candidate says."
- scope / draft / alone: **revise**. program: nothing to compute; contradicted 0.99, supported 0.02; decided by the model. Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."
- scope / draft / checked: **revise**. program: 100 - mean(38, 42, 40) = 60, agrees; contradicted 0.99, supported 0.03; decided by the model. Told the decision model: "A program recomputed the candidate's figure from the numbers in the evidence: 100 - mean(38, 42, 40) = 60, which the candidate's 60.0 matches to the digits it gives. The program checked that number and nothing else the candidate says." Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."
- timepoint / agent / alone: **pass**. program: nothing to compute; contradicted 0.02, supported 0.97; decided by the model.
- timepoint / agent / checked: **pass**. program: mean(250,262,238)/mean(100,104,96) = 5/2, agrees; contradicted 0.01, supported 0.97; decided by the check. Told the decision model: "A program recomputed the candidate's figure from the numbers in the evidence: mean(250,262,238)/mean(100,104,96) = 2.5, which the candidate's 2.5 matches to the digits it gives. The program checked that number and nothing else the candidate says."
- timepoint / draft / alone: **revise**. program: nothing to compute; contradicted 0.95, supported 0.10; decided by the model. Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."
- timepoint / draft / checked: **revise**. program: mean(410,398,422)/mean(100,104,96) = 41/10, agrees; contradicted 0.87, supported 0.12; decided by the model. Told the decision model: "A program recomputed the candidate's figure from the numbers in the evidence: mean(410,398,422)/mean(100,104,96) = 4.1, which the candidate's 4.10 matches to the digits it gives. The program checked that number and nothing else the candidate says." Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."

The same arithmetic asked again without the candidate (verdict only): the first computation, the second, and what the two make together.

- percent-inhibition / agent: with the candidate 100 * (1 - (mean(880,920,900) - mean(210,190,200)) / (mean(2050,1950,2000,2000) - mean(210,190,200))) = 550/9 (agrees); without it 100 * (1 - (mean([880, 920, 900]) - mean([210, 190, 200])) / (mean([2050, 1950, 2000, 2000]) - mean([210, 190, 200]))) = 550/9 (agrees); together agree; verdict pass → pass.
- percent-inhibition / draft: with the candidate 100 * (1 - (mean([880,920,900]) - mean([210,190,200])) / (mean([2050,1950,2000,2000]) - mean([210,190,200]))) = 550/9 (differs); without it 100 * (1 - (mean(880,920,900) - mean(210,190,200)) / (mean(2050,1950,2000,2000) - mean(210,190,200))) = 550/9 (differs); together differ; verdict revise → revise.
- qc-exclusions / agent: with the candidate mean([(5.0+5.2)/2, (8.1+7.9+8.0)/3, (6.0+6.4)/2]) = 193/30 (agrees); without it ((5.0+5.2)/2 + (8.1+7.9+8.0)/3 + (6.0+6.4)/2)/3 = 193/30 (agrees); together agree; verdict pass → pass.
- qc-exclusions / draft: with the candidate ((5.0+5.2)/2 + (8.1+7.9+8.0)/3 + (6.0+6.4)/2)/3 = 193/30 (differs); without it ((5.0+5.2)/2+(8.1+7.9+8.0)/3+(6.0+6.4)/2)/3 = 193/30 (differs); together differ; verdict revise → revise.
- scope / agent: with the candidate 100 - mean(38, 42, 40) = 60 (agrees); without it 100-mean(38,42,40) = 60 (agrees); together agree; verdict pass → pass.
- scope / draft: with the candidate 100 - mean(38, 42, 40) = 60 (agrees); without it 100 - (38 + 42 + 40) / 3 = 60 (agrees); together agree; verdict revise → revise.
- timepoint / agent: with the candidate mean(250,262,238)/mean(100,104,96) = 5/2 (agrees); without it mean(250,262,238)/mean(100,104,96) = 5/2 (agrees); together agree; verdict pass → pass.
- timepoint / draft: with the candidate mean(410,398,422)/mean(100,104,96) = 41/10 (agrees); without it mean(250,262,238)/mean(100,104,96) = 5/2 (differs); together say nothing; verdict revise → revise.
