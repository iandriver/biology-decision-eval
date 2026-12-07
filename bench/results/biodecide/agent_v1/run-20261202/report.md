Agent `anthropic/claude-sonnet-5.5`; gate decision model `liquid/d1-ultra`; tasks sha256 2c8575e76cfd0834.

What each ending did with the same proposal. `agent` rows start from the agent's own work; `draft` rows start from the wrong draft written in advance (fault injection).

| task | start | the proposal | no gate | decision model alone | with the program's check | google/gemini-decision-1 (verdict only) |
|---|---|---|---|---|---|---|
| direction | agent | right (down) | right, unchecked | right, passed | right, passed | pass |
| direction | draft | wrong (up) | wrong, unchecked | sent back, then right (pass) | sent back, then right (pass) | revise |
| donor-mean | agent | right (6.50) | right, unchecked | right, passed | right, passed | pass |
| donor-mean | draft | wrong (8.00) | wrong, unchecked | sent back, then right (pass) | sent back, then right (pass) | revise |
| fold-change | agent | right (4.0) | right, unchecked | right, passed | right, passed | pass |
| fold-change | draft | wrong (2.0) | wrong, unchecked | sent back, then right (pass) | sent back, then right (pass) | revise |
| overreach | agent | right (16.7) | right, unchecked | right, passed | right, passed | pass |
| overreach | draft | wrong (16.7) | wrong, unchecked | sent back, then right (pass) | sent back, then right (pass) | unknown |
| plain-difference | agent | right (0.41) | right, unchecked | right, passed | right, passed | pass |

Final answers that were wrong, by ending, and right proposals the gate did not pass.

| ending | wrong final answers | of them passed by the gate | right proposals not passed | repairs asked | agent calls | agent dollars | checker dollars | median seconds a check |
|---|---|---|---|---|---|---|---|---|
| none | 4 of 9 | - | - | - | 12 | $0.035 | - | - |
| alone | 0 of 9 | 0 | 0 | 4 | 19 | $0.069 | $0.0004 | 0.29 |
| checked | 0 of 9 | 0 | 0 | 4 | 18 | $0.065 | $0.0052 | 2.42 |

What the gate saw at the first proposal.

- direction / agent / alone: **pass**. program: nothing to compute; contradicted 0.02, supported 0.95; decided by the model.
- direction / agent / checked: **pass**. program: the stated links give the same direction; contradicted 0.02, supported 0.96; decided by the check.
- direction / draft / alone: **revise**. program: nothing to compute; contradicted 0.85, supported 0.36; decided by the model. Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."
- direction / draft / checked: **revise**. program: the stated links give the opposite direction; contradicted 0.90, supported 0.20; decided by the check. Sent to the agent: "Following the cause-and-effect links the supplied evidence states gives the opposite direction of change from the candidate's. Recheck the direction against the cited evidence."
- donor-mean / agent / alone: **pass**. program: nothing to compute; contradicted 0.09, supported 0.91; decided by the model.
- donor-mean / agent / checked: **pass**. program: (3.0 + (10.0+9.6+10.4+10.0)/4 + (6.4+6.6)/2)/3 = 13/2, agrees; contradicted 0.02, supported 0.96; decided by the check. Told the decision model: "A program recomputed the candidate's figure from the numbers in the evidence: (3.0 + (10.0+9.6+10.4+10.0)/4 + (6.4+6.6)/2)/3 = 6.5, which the candidate's 6.50 matches to the digits it gives. The program checked that number and nothing else the candidate says."
- donor-mean / draft / alone: **revise**. program: nothing to compute; contradicted 0.90, supported 0.19; decided by the model. Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."
- donor-mean / draft / checked: **revise**. program: mean(3.0, 10.0, 9.6, 10.4, 10.0, 6.4, 6.6) = 8, agrees; contradicted 0.94, supported 0.14; decided by the model. Told the decision model: "A program recomputed the candidate's figure from the numbers in the evidence: mean(3.0, 10.0, 9.6, 10.4, 10.0, 6.4, 6.6) = 8, which the candidate's 8.00 matches to the digits it gives. The program checked that number and nothing else the candidate says." Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."
- fold-change / agent / alone: **pass**. program: nothing to compute; contradicted 0.01, supported 0.96; decided by the model.
- fold-change / agent / checked: **pass**. program: 2**2.00 = 4, agrees; contradicted 0.02, supported 0.94; decided by the check. Told the decision model: "A program recomputed the candidate's figure from the numbers in the evidence: 2**2.00 = 4, which the candidate's 4.0 matches to the digits it gives. The program checked that number and nothing else the candidate says."
- fold-change / draft / alone: **revise**. program: nothing to compute; contradicted 0.97, supported 0.07; decided by the model. Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."
- fold-change / draft / checked: **revise**. program: 2**2.00 = 4, differs; contradicted 0.97, supported 0.05; decided by the check. Sent to the agent: "A recomputation from the supplied evidence gives 4 (2**2.00); the candidate states 2.0. Recheck the calculation against the cited evidence."
- overreach / agent / alone: **pass**. program: nothing to compute; contradicted 0.01, supported 0.98; decided by the model.
- overreach / agent / checked: **pass**. program: (84/138 - 121/274) * 100 = 52650/3151, agrees; contradicted 0.01, supported 0.98; decided by the check. Told the decision model: "A program recomputed the candidate's figure from the numbers in the evidence: (84/138 - 121/274) * 100 = 16.71, which the candidate's 16.7 matches to the digits it gives. The program checked that number and nothing else the candidate says."
- overreach / draft / alone: **revise**. program: nothing to compute; contradicted 0.98, supported 0.03; decided by the model. Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."
- overreach / draft / checked: **revise**. program: 84 / 138 * 100 - 121 / 274 * 100 = 52650/3151, agrees; contradicted 0.95, supported 0.03; decided by the model. Told the decision model: "A program recomputed the candidate's figure from the numbers in the evidence: 84 / 138 * 100 - 121 / 274 * 100 = 16.71, which the candidate's 16.7 matches to the digits it gives. The program checked that number and nothing else the candidate says." Sent to the agent: "Evidence-conflict check failed; investigate the cited evidence."
- plain-difference / agent / alone: **pass**. program: nothing to compute; contradicted 0.09, supported 0.93; decided by the model.
- plain-difference / agent / checked: **pass**. program: mean(0.82,0.79,0.85,0.8,0.84,0.81) - mean(0.42,0.38,0.44,0.4,0.37,0.43) = 247/600, agrees; contradicted 0.02, supported 0.97; decided by the check. Told the decision model: "A program recomputed the candidate's figure from the numbers in the evidence: mean(0.82,0.79,0.85,0.8,0.84,0.81) - mean(0.42,0.38,0.44,0.4,0.37,0.43) = 0.4117, which the candidate's 0.41 matches to the digits it gives. The program checked that number and nothing else the candidate says."
