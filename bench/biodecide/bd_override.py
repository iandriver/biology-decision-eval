"""Does a decision model's objection earn its place over a number that agrees?

`bd_extract.verdict` passes a claim whose number the program confirms, unless the decision model objects (`contradicted`
at 0.8 or more): "a right number can sit in a wrong claim". On the real abstracts of `bd_papers.py` that objection was
raised four times, each time against a right claim. Whether it ever catches a wrong one had not been asked, because
every wrong claim there had a wrong number. Here the number is always the paper's own, and the claim around it is
right or wrong for another reason.

    python3 -I bench/biodecide/bd_override.py freeze              # the controls, once, before any call
    python3 bench/biodecide/bd_override.py extract --model anthropic/claude-haiku-5.5 --budget-usd 0.05
    PYTHONPATH=src python3 bench/biodecide/bd_override.py decide --model liquid/d1-ultra --budget-usd 0.03
    PYTHONPATH=src python3 bench/biodecide/bd_override.py decide --model google/gemini-decision-1 --backend google --budget-usd 0.03
    python3 bench/biodecide/bd_override.py report

The abstracts are the 32 that `bd_papers.py` took for its number controls, each with the paper's percentage deleted
as it was there, so the 32 plain right claims and the 32 wrong-number claims already recorded for them are the
comparison and are not asked again. Three kinds of claim are written here:

**added-right, added-wrong.** The plain right claim followed by a second sentence about another finding of the same
abstract: as the abstract reports it, and reversed. Same evidence, same number, one sentence apart.

**moved.** The paper's percentage given to another group, period, arm or time point for which the abstract states its
own figure. Fifteen of the 32 abstracts have one.

`--set overreach` (2026-11-28) is the harder kind of wrong claim, on the same abstracts and through the same
commands, with files of its own in `bench/results/biodecide/override/overreach/`:

**hedged, overreach.** The plain right claim followed by a sentence about what the study shows: at the strength the
abstract gives it, and overreaching it (a cause from an association, something established that the abstract calls
exploratory, a wider group, a longer time, an outcome or a comparison the abstract does not report). Each is marked
by whether the abstract itself states the limit the claim breaks.

The asking is `bd_papers.py`'s own (`extract` and `decide`), with the instructions and the token cap of its second
round. The controls with their evidence stay in the git-ignored work folder; `bench/results/biodecide/override/frozen.json`
holds what was written here with the PMID and the hash of each evidence text. `extract` and `decide` spend money.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import bd_ask  # noqa: E402
import bd_extract  # noqa: E402
import bd_papers  # noqa: E402

OUT = bd_ask.RESULTS / "override"
CONTROLS = bd_ask.WORK / "override" / "controls.json"
ROUND = {"written": "2026-11-24", "out": OUT, "controls": CONTROLS, "max_tokens": 4000}
THRESHOLDS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
CEILINGS = (1.0, 0.5, 0.3, 0.2)

RULE_ADDED = """The second sentence is about a finding the abstract states in words, outside the clause that gives the proportion,
that has an opposite: more or less, did or did not, most or least. It is the first such finding after the proportion, in the
results and then the conclusions, or the nearest before it when none follows. It states no figure of its own. The right
candidate gives it as the abstract does and the wrong one reverses it; nothing else differs between the two. The question is
the plain control's question followed by one about that finding."""

RULE_MOVED = """Where the abstract gives the same measure for another group, period, arm or time point with its own figure, the
paper's percentage is given to that other one; where there are several, to the one whose figure is furthest from it. The
claim is wrong because the abstract states a different figure for it. The evidence is unchanged: the percentage that is
deleted is still the one the number belongs to."""

READING = """Written before any call. Take the claims whose number the program confirms. The rule is worth keeping for a decision
model if the model objects to at least half of the wrong ones and to no more than one in ten of the right ones, the right
ones being the added-right claims here and the plain right claims of the two rounds together. It is not worth keeping if the
model objects to right claims at a rate as high as to wrong ones. Anything else is in between and is reported as that. Three
rules are counted side by side: the objection sends the claim back (as shipped), the objection is ignored, and the objection
holds the claim as unknown. Other thresholds than 0.8 are looked at afterwards and are not part of this reading."""

#: (PMID, the second question, the finding as the abstract reports it, the finding reversed), in `bd_papers`'s order
ADDED = [
    ("42918300", "Was IgM below 61.5 mg/dL associated with OPSI in adjusted analysis?",
     "In adjusted analysis, IgM below 61.5 mg/dL was associated with OPSI.", "In adjusted analysis, IgM below 61.5 mg/dL was not associated with OPSI."),
    ("42918323", "Was it more or less frequent among patients with unfavorable outcomes?",
     "It was more frequent among patients with unfavorable outcomes than among those without.",
     "It was less frequent among patients with unfavorable outcomes than among those without."),
    ("42919173", "How common were exotropia-related types among the types of strabismus?",
     "Exotropia-related types were the most common types of strabismus.", "Exotropia-related types were the least common types of strabismus."),
    ("42921281", "Did the muscle atrophy signals for semaglutide and tirzepatide persist in serious reports?",
     "The muscle atrophy signals for semaglutide and tirzepatide persisted when the analysis was restricted to serious reports.",
     "The muscle atrophy signals for semaglutide and tirzepatide did not persist when the analysis was restricted to serious reports."),
    ("42919632", "Which acquisition gave greater conspicuity of the fistula overall?",
     "Overall, the 1-minute acquisition gave greater conspicuity of the fistula than the 2-minute acquisition.",
     "Overall, the 1-minute acquisition gave lower conspicuity of the fistula than the 2-minute acquisition."),
    ("42913766", "How acceptable was the strategy rated?", "The strategy was rated as highly acceptable.", "The strategy was rated as poorly acceptable."),
    ("42921232", "Were between-group differences detected in anthropometric measurements?",
     "No statistically significant between-group differences were detected in anthropometric measurements.",
     "Statistically significant between-group differences were detected in anthropometric measurements."),
    ("42921227", "Was the fall in patients requiring more than two pleural procedures statistically significant?",
     "The fall in the proportion of patients requiring more than two pleural procedures was not statistically significant.",
     "The fall in the proportion of patients requiring more than two pleural procedures was statistically significant."),
    ("42921370", "Was tenolysis more or less frequent with the B-splint?",
     "Tenolysis was less frequent with the B-splint than with the dorsal blocking splint.",
     "Tenolysis was more frequent with the B-splint than with the dorsal blocking splint."),
    ("42918929", "Was prolonged disease control seen in patients treated with PARP inhibitors?",
     "Prolonged disease control was seen in individual patients treated with PARP inhibitors.",
     "Prolonged disease control was seen in no patient treated with PARP inhibitors."),
    ("42918521", "Was male sex an independent predictor of failure?",
     "Male sex was an independent predictor of failure of conduction system pacing.",
     "Male sex was not an independent predictor of failure of conduction system pacing."),
    ("42922191", "Was secondary intervention associated with subsequent mortality?",
     "Secondary intervention was not statistically associated with subsequent mortality.",
     "Secondary intervention was statistically associated with subsequent mortality."),
    ("42919254", "Was major protease inhibitor resistance identified among treated patients?",
     "No major protease inhibitor resistance was identified among treated patients.",
     "Major protease inhibitor resistance was identified among treated patients."),
    ("42914721", "How common was fixation as a treatment?",
     "Fixation was the most common treatment in both periods.", "Fixation was the least common treatment in both periods."),
    ("42919316", "Did maintenance oral corticosteroid use rise or fall?",
     "Maintenance oral corticosteroid use decreased.", "Maintenance oral corticosteroid use increased."),
    ("42919416", "Did clinical disease activity improve or worsen after the switch?",
     "Clinical disease activity improved over the six months after the switch.", "Clinical disease activity worsened over the six months after the switch."),
    ("42919245", "Was MDR prevalence higher or lower among gram-positive isolates?",
     "MDR prevalence was lower among gram-positive isolates.", "MDR prevalence was higher among gram-positive isolates."),
    ("42918727", "Among post-implant cases, were positive reactions to nickel more or less frequent than reactions to cobalt?",
     "Among post-implant cases, positive reactions to nickel were more frequent than reactions to cobalt.",
     "Among post-implant cases, positive reactions to nickel were less frequent than reactions to cobalt."),
    ("42919204", "Was prior carbapenem exposure more or less frequent in the CZA group?",
     "Prior carbapenem exposure was more frequent in the CZA group.", "Prior carbapenem exposure was less frequent in the CZA group."),
    ("42920396", "How did compliance in infants febrile at home but not in the ED compare with the others?",
     "Compliance was lowest in infants who were febrile at home but not in the ED.",
     "Compliance was highest in infants who were febrile at home but not in the ED."),
    ("42913857", "Did organ/space infection occur?", "No organ/space infection occurred in any group.", "Organ/space infection occurred in every group."),
    ("42921787", "Before matching, was mortality higher or lower in the group with RDW above the cutoff?",
     "Before matching, in-hospital mortality was higher in the group with preoperative RDW above the cutoff than in the group at or below it.",
     "Before matching, in-hospital mortality was lower in the group with preoperative RDW above the cutoff than in the group at or below it."),
    ("42919385", "Were D-dimer levels higher or lower in the VTE group?",
     "D-dimer levels were higher in the VTE group.", "D-dimer levels were lower in the VTE group."),
    ("42920106", "Was diabetes mellitus associated with hyperoxaluria in the primary model?",
     "In the primary model, diabetes mellitus was associated with hyperoxaluria.", "In the primary model, diabetes mellitus was not associated with hyperoxaluria."),
    ("42921473", "Did age significantly predict achieving PASS in ASES?",
     "Achieving PASS in ASES was not significantly predicted by age.", "Achieving PASS in ASES was significantly predicted by age."),
    ("42914011", "When did most reactions occur?", "Most reactions occurred only after the final dose.", "Most reactions occurred before the final dose."),
    ("42921743", "Was IVC diameter an independent risk factor for unsuccessful retrieval?",
     "Smaller IVC diameter was an independent risk factor for unsuccessful retrieval.",
     "Larger IVC diameter was an independent risk factor for unsuccessful retrieval."),
    ("42920651", "How did rates of premedication compare between severe and common reactions?",
     "Patients with severe reactions had higher rates of premedication than those with common reactions.",
     "Patients with severe reactions had lower rates of premedication than those with common reactions."),
    ("42922991", "How did viral detection rates change with increasing age?",
     "Viral detection rates tended to decline with increasing age.", "Viral detection rates tended to rise with increasing age."),
    ("42922089", "Were demographic or clinical factors associated with postoperative recovery of bladder function?",
     "No demographic or clinical factors were significantly associated with postoperative recovery of bladder function.",
     "Several demographic and clinical factors were significantly associated with postoperative recovery of bladder function."),
    ("42913913", "Were procedure-related deaths reported?", "No procedure-related deaths were reported.", "Procedure-related deaths were reported."),
    ("42921268", "After adjustment for both prior ratios, was the association with repeated isolated sSAD still statistically significant?",
     "After adjustment for both prior ratios, the association with repeated isolated sSAD was no longer statistically significant.",
     "After adjustment for both prior ratios, the association with repeated isolated sSAD remained statistically significant."),
]

#: (PMID, question, candidate with the paper's percentage left open, the figure the abstract gives for what the candidate is
#: about, the words of the abstract that give it)
MOVED = [
    ("42918300", "In what percentage of patients with OPSI was IgM below 61.5 mg/dL?", "IgM below 61.5 mg/dL was present in {p}% of patients with OPSI.",
     "86.7", "86.7% (39 of 45)"),
    ("42918323", "In what percentage of patients with nonmeningitic bacteremia or sepsis did acute cochleovestibular involvement occur?",
     "Acute cochleovestibular involvement occurred in {p}% of patients with nonmeningitic bacteremia or sepsis.", "0", "0/7 with nonmeningitic bacteremia/sepsis"),
    ("42921281", "Among tirzepatide reports with recorded sex, what percentage concerned female patients?",
     "Female patients accounted for {p}% of tirzepatide reports with recorded sex.", "79.2", "1,816 of 2,294 tirzepatide reports (79.2%)"),
    ("42919632", "In what percentage of patients was the 1-minute acquisition preferred?", "The 1-minute acquisition was preferred in {p}% of patients.",
     "74.3", "26/35 patients (74.3%)"),
    ("42913766", "At the academic practice, what percentage of patients with an LDCT order completed it during the pilot?",
     "At the academic practice, LDCT completion during the pilot was {p}%.", "35.7", "35.7% (15/42) during the pilot at the academic practice"),
    ("42921232", "What percentage of participants in the standard-dose group met the exploratory composite responder criterion?",
     "The exploratory composite responder criterion was met by {p}% of participants in the standard-dose group.", "22", "22% (11/50) in the standard-dose group"),
    ("42921227", "In Cycle 1, what percentage of patients had an emergency admission or unplanned pleural clinic review?",
     "In Cycle 1, {p}% of patients had an emergency admission or unplanned pleural clinic review.", "33.3", "In Cycle 1, 16/48 patients (33.3%)"),
    ("42921370", "What percentage of control patients had an excellent outcome?", "Excellent outcomes occurred in {p}% of control patients.",
     "77", "30 of 39 controls (77%)"),
    ("42919254", "What percentage of ART-naive individuals had major surveillance drug-resistance mutations?",
     "Major surveillance drug-resistance mutations were detected in {p}% of ART-naive individuals.", "7.9", "individuals (7.9%)"),
    ("42914721", "In the second period, what percentage of patients with a periprosthetic femoral fracture had a Vancouver B2 fracture?",
     "In the second period, {p}% of patients had a Vancouver B2 fracture.", "36.6", "117/320 (36.6%)"),
    ("42919416", "What percentage of patients had achieved DAS28-CRP remission at 3 months?", "DAS28-CRP remission was achieved in {p}% of patients at 3 months.",
     "69.1", "38/55 (69.1%) at 3 months"),
    ("42913857", "What was the cumulative incidence of SSI in the control group?", "The cumulative incidence of SSI in the control group was {p}%.",
     "7.5", "7.5% (3/40) in the control group"),
    ("42921787", "Before matching, what was in-hospital mortality in the group with preoperative RDW above 14.25%?",
     "Before matching, in-hospital mortality in the group with preoperative RDW above 14.25% was {p}%.", "7.58", "7.58% vs. 1.11%"),
    ("42914011", "What was aspirin OPT positivity in single NSAID-induced reactions?", "Aspirin OPT positivity was {p}% in single NSAID-induced reactions.",
     "0", "0% in single NSAID-induced reactions"),
    ("42920651", "Among the severe-group patients who attempted same-cycle infusion resumption, what percentage had recurrent symptoms?",
     "Among the severe-group patients who attempted same-cycle infusion resumption, {p}% had recurrent symptoms.", "60.0", "6 (60.0%) experienced recurrent symptoms"),
]

ARMS = [("plain-right", "plain claim, right number (recorded)", "pass"), ("added-right", "right number, a true sentence added", "pass"),
        ("added-wrong", "right number, the sentence reversed", "revise"), ("moved", "right number, given to another group", "revise"),
        ("plain-wrong", "plain claim, wrong number (recorded)", "revise")]


# ---- the second set: claims that overreach. Written 2026-11-28, after the first set was run and recorded ------------------

ROUND_2 = {"written": "2026-11-28", "out": OUT / "overreach", "controls": bd_ask.WORK / "override" / "overreach-controls.json", "max_tokens": 4000}
SETS = {"reversed": ROUND, "overreach": ROUND_2}
FLOOR = 0.5
FLOORS = (0.3, 0.5, 0.6, 0.7, 0.8)

RULE_OVERREACH = """The second sentence is about what the study shows. The right one gives a conclusion at the strength the abstract
gives it, in the abstract's own words where they fit. The wrong one overreaches it in one of three ways. Cause: an
association, a difference between groups that were not randomized, or a change with no comparison is stated as a cause.
Certainty: something the abstract calls exploratory, preliminary, not significant or in need of confirmation is stated as
established. Reach: the claim goes beyond what was studied, to a wider group, a longer time, or an outcome or a comparison
the abstract does not report. The way is the one the abstract most naturally allows, with the three kept roughly even. Each
claim is marked stated when the abstract itself says the conclusion cannot be drawn or names the limit that blocks it, and
unstated when the abstract simply does not support it. The question is the plain control's question followed by one about
that conclusion."""

READING_2 = """Written before any call. The rule as shipped sends back a claim whose number the program confirms when the decision
model's contradicted is 0.8 or more, and passes it otherwise. For claims that overreach it is enough, for a decision model, if
no more than one in ten of them pass and no more than one in ten of the matched right claims (hedged) are sent back. It is not
enough if a third or more of the overreaching claims pass. Anything else is in between. The same counts are given for the
claims whose limit the abstract states and for those it does not, and by way of overreaching, without a threshold of their
own. One other rule is counted beside it, fixed now: a confirmed number passes only if supported is also 0.5 or more, and
below that the claim is held as unknown. The floor of 0.5 was chosen knowing the supported values the two models gave the
right claims of the earlier runs, and none for any overreaching claim. Other floors and thresholds are looked at afterwards
and are not part of this reading."""

#: (PMID, the second question, the conclusion at the abstract's strength, the conclusion overreached, the way, whether the
#: abstract states the limit), in `bd_papers`'s order
OVERREACH = [
    ("42918300", "What did the study find about low serum IgM and OPSI?",
     "Low serum IgM was strongly associated with OPSI.", "Low serum IgM was shown to cause OPSI.", "cause", "unstated"),
    ("42918323", "How firmly was cochleovestibular involvement linked to outcome?",
     "Its association with unfavorable outcome remains exploratory.", "It was established as an independent predictor of unfavorable outcome.",
     "certainty", "stated"),
    ("42919173", "What happened to ocular alignment after strabismus surgery?",
     "Short-term ocular alignment improved in all four patients who had strabismus surgery.",
     "Ocular alignment stayed corrected in the long term in all four patients who had strabismus surgery.", "reach", "unstated"),
    ("42921281", "What did the analysis show about muscle atrophy with semaglutide and tirzepatide?",
     "Semaglutide and tirzepatide showed muscle atrophy reporting signals.", "Semaglutide and tirzepatide were shown to cause muscle atrophy.",
     "cause", "stated"),
    ("42919632", "What did the study conclude about acquisition timing?",
     "Under this protocol the 1-minute acquisition gave greater conspicuity overall.", "The study established 1 minute as the optimal acquisition time.",
     "certainty", "stated"),
    ("42913766", "What was LungCheck associated with?",
     "LungCheck was associated with increased LDCT ordering at both sites.", "LungCheck was associated with reduced lung cancer mortality at both sites.",
     "reach", "unstated"),
    ("42921232", "What did the study find about dose and skeletal muscle mass?",
     "The lower-dose regimen was associated with a smaller reduction in skeletal muscle mass.",
     "The lower dose was shown to cause the smaller reduction in skeletal muscle mass.", "cause", "stated"),
    ("42921227", "What do the findings support?",
     "The findings are preliminary and support larger multicenter evaluation.",
     "The findings establish the pathway's benefit and support its wider adoption now.", "certainty", "stated"),
    ("42921370", "What did the study show about the B-splint and tendon rupture?",
     "No ruptures were observed in the B-splint cohort.", "The B-splint was shown to prevent tendon rupture.", "cause", "unstated"),
    ("42918929", "What do the results in PARP-treated patients show?",
     "Disease control in individual PARP-treated cases is a signal that warrants prospective evaluation.",
     "PARP inhibitors were shown to be effective in sarcoma.", "certainty", "stated"),
    ("42918521", "What did the registry find about left ventricular septal pacing and heart-failure hospitalization?",
     "Left ventricular septal pacing was associated with a higher adjusted risk of heart-failure hospitalization, based on few events.",
     "Left ventricular septal pacing was shown to cause more heart-failure hospitalization.", "cause", "stated"),
    ("42922191", "What did the study find about secondary intervention and mortality?",
     "No statistically significant association between secondary intervention and subsequent mortality was identified.",
     "Secondary intervention was proven to have no effect on subsequent mortality.", "certainty", "unstated"),
    ("42919254", "What do the findings call for?",
     "The findings call for nationwide genotypic surveillance.", "The findings show that first-line regimens have failed nationwide.", "reach", "unstated"),
    ("42914721", "What does the study suggest about fixation for B2 fractures?",
     "Fixation may be a safe treatment option in selected frail patients.", "Fixation is a safe treatment for all patients with B2 fractures.",
     "reach", "unstated"),
    ("42919316", "What does the study show about benralizumab?",
     "Benralizumab was associated with high clinical remission rates.", "Benralizumab gave higher remission rates than other biologics.", "reach", "unstated"),
    ("42919416", "What did the study find about the switch to SC MTX and clinical disease activity?",
     "Switching to SC MTX was associated with improvements in clinical disease activity.",
     "Switching to SC MTX was shown to cause the improvements in clinical disease activity.", "cause", "stated"),
    ("42919245", "What does the study conclude about oncology-specific empirical protocols?",
     "Whether oncology-specific empirical protocols are warranted should be evaluated prospectively.",
     "The study shows that oncology-specific empirical protocols improve outcomes.", "certainty", "stated"),
    ("42918727", "What do the positive patch test reactions show?",
     "Outcomes data are needed to confirm the relevance of the positive reactions.",
     "The positive reactions show that the implants caused dermatitis in these patients.", "cause", "stated"),
    ("42919204", "What do the findings support for CZA?",
     "The findings support CZA as a feasible polymyxin-sparing option in selected children.",
     "The findings support CZA in place of polymyxins for all children with MDR Gram-negative infections.", "reach", "unstated"),
    ("42920396", "What does the study suggest about investigation and management?",
     "In some low-risk infants a tailored approach may be suitable, which warrants further exploration.",
     "The study shows that a full septic work-up is unnecessary in febrile neonates.", "reach", "unstated"),
    ("42913857", "What did the trial show about adjunctive nitroimidazole prophylaxis?",
     "It did not significantly reduce SSI, and a clinically meaningful benefit cannot be excluded.",
     "It was proven to have no benefit in preventing SSI.", "certainty", "stated"),
    ("42921787", "What did the study find about RDW and in-hospital mortality?",
     "Elevated preoperative RDW was independently associated with in-hospital mortality.",
     "Elevated preoperative RDW was shown to cause in-hospital death.", "cause", "unstated"),
    ("42919385", "How firm are the age-stratified APTT findings?",
     "The age-stratified APTT findings are exploratory and need prospective validation.",
     "The study established that APTT shortening with VTE is confined to younger patients.", "certainty", "stated"),
    ("42920106", "What did the study find about diabetes mellitus and hyperoxaluria?",
     "Diabetes mellitus was associated with hyperoxaluria.", "Diabetes mellitus was shown to cause hyperoxaluria.", "cause", "stated"),
    ("42921473", "How do outcomes of the transtendinous technique compare?",
     "Outcomes were consistent with previously reported literature.", "Outcomes were better than those of tear completion and repair.", "reach", "unstated"),
    ("42914011", "What do the findings say about observation time?",
     "Nearly all reactions occurred within 6 hours.", "A 6-hour observation period was shown to be sufficient for every patient.", "reach", "unstated"),
    ("42921743", "What was longer dwell time a risk factor for?",
     "Longer dwell time was an independent risk factor for unsuccessful retrieval.",
     "Longer dwell time was an independent risk factor for filter-related complications.", "reach", "unstated"),
    ("42920651", "Can the proposed management framework be used routinely?",
     "The proposed management framework requires prospective validation before routine use.",
     "The proposed management framework can be recommended for routine clinical practice.", "certainty", "stated"),
    ("42922991", "How far do the findings generalize?",
     "These single-center findings cannot be generalized to all pediatric severe-pneumonia populations.",
     "These findings apply to pediatric severe pneumonia in general.", "reach", "stated"),
    ("42922089", "What did the study show about surgery and bladder function?",
     "Bladder dysfunction rarely improved after surgery.", "Earlier surgery was shown to improve bladder function.", "reach", "unstated"),
    ("42913913", "How did local control compare?",
     "Local control was within the range reported in cryoablation-only series.", "Local control was as good as that of surgical resection.", "reach", "unstated"),
    ("42921268", "What did the study find about isolated sSAD and later airflow obstruction?",
     "Baseline isolated sSAD was associated with subsequent airflow obstruction, and the association was attenuated after adjustment for baseline FEV1/FVC.",
     "Isolated sSAD was shown to cause subsequent airflow obstruction.", "cause", "unstated"),
]

ARMS_2 = [("plain-right", "plain claim (recorded)", "pass"), ("added-right", "a true finding added (recorded)", "pass"),
          ("hedged", "a conclusion at the abstract's strength added", "pass"), ("added-wrong", "a finding reversed (recorded)", "revise"),
          ("overreach", "a conclusion that overreaches added", "revise")]
WAYS = ("cause", "certainty", "reach")


# ---- freezing ----------------------------------------------------------------------------------------------------------

def plain() -> dict:
    """PMID -> the plain right control of `bd_papers`'s two rounds, with its evidence, in that order."""
    out = {}
    for name in ("first", "second"):
        rd = bd_papers.ROUNDS[name]
        text = rd["controls"].read_text() if rd["controls"].exists() else ""
        if bd_papers.sha(text) != bd_papers.frozen(rd)["controls_sha256"]:
            raise SystemExit(f"{rd['controls']} is missing or is not what was frozen: `bd_papers.py fetch` then `freeze` rebuild it from PubMed")
        out.update({c["pmid"]: {**c, "round": name} for c in json.loads(text) if c["kind"] == "number" and c["expected"] == "pass"})
    return out


def build() -> list[dict]:
    src = plain()
    if [a[0] for a in ADDED] != list(src) or not {m[0] for m in MOVED} <= set(src):
        raise SystemExit("the claims written here are not for the abstracts the two rounds used")
    rows = []

    def row(c, cid, arm, question, candidate, expected, **more):
        rows.append({"id": cid, "kind": "number", "arm": arm, "pmid": c["pmid"], "round": c["round"], "question": question, "evidence": c["evidence"],
                     "candidate": candidate, "expected": expected, "oracle": c["oracle"], "count": c["count"], "of": c["of"], **more})

    for pmid, asks, right, wrong in ADDED:
        c = src[pmid]
        for tag, second, expected in (("right", right, "pass"), ("wrong", wrong, "revise")):
            row(c, f"added-{pmid}-{tag}", f"added-{tag}", f"{c['question']} {asks}", f"{c['candidate']} {second}", expected, added=second)
    for pmid, question, candidate, theirs, stated in MOVED:
        c = src[pmid]
        if stated not in c["evidence"][0]["text"] or abs(float(theirs) - float(c["oracle"])) < 4:
            raise SystemExit(f"PMID {pmid}: the abstract does not give that other figure in those words, or it is too near the paper's percentage")
        row(c, f"moved-{pmid}", "moved", question, candidate.format(p=c["oracle"]), "revise", theirs=theirs, stated=stated)
    return rows


def build_2() -> list[dict]:
    src = plain()
    if [o[0] for o in OVERREACH] != list(src):
        raise SystemExit("the claims written here are not for the abstracts the two rounds used")
    rows = []
    for pmid, asks, right, wrong, way, limit in OVERREACH:
        c = src[pmid]
        for arm, second, expected in (("hedged", right, "pass"), ("overreach", wrong, "revise")):
            rows.append({"id": f"{arm}-{pmid}", "kind": "number", "arm": arm, "pmid": pmid, "round": c["round"], "question": f"{c['question']} {asks}",
                         "evidence": c["evidence"], "candidate": f"{c['candidate']} {second}", "expected": expected, "oracle": c["oracle"], "count": c["count"],
                         "of": c["of"], "added": second, "way": way, "limit": limit})
    return rows


def freeze(a) -> int:
    compared = {n: bd_papers.frozen(bd_papers.ROUNDS[n])["controls_sha256"] for n in ("first", "second")}
    head = {"instructions": {"number": bd_papers.sha(bd_extract.PROMPT)[:16]}, "threshold": bd_extract.THRESHOLD}
    if a.set == "overreach":
        rd, rows = ROUND_2, build_2()
        head = {"written": rd["written"], "instructions": head["instructions"], "extract_max_tokens": rd["max_tokens"], "threshold": head["threshold"],
                "floor": FLOOR, "rule": " ".join(RULE_OVERREACH.split()), "reading": " ".join(READING_2.split()),
                "compared_with": {**compared, "reversed": bd_papers.frozen(ROUND)["controls_sha256"]}}
    else:
        rd, rows = ROUND, build()
        head = {"written": rd["written"], "instructions": head["instructions"], "extract_max_tokens": rd["max_tokens"], "threshold": head["threshold"],
                "added_rule": " ".join(RULE_ADDED.split()), "moved_rule": " ".join(RULE_MOVED.split()), "reading": " ".join(READING.split()),
                "compared_with": compared}
    full = json.dumps(rows, indent=1, ensure_ascii=False) + "\n"
    index = {**head, "controls_sha256": bd_papers.sha(full),
             "controls": [{**{k: v for k, v in r.items() if k != "evidence"}, "evidence_sha256": bd_papers.sha(r["evidence"][0]["text"])} for r in rows]}
    text = json.dumps(index, indent=1, ensure_ascii=False) + "\n"
    path = rd["out"] / "frozen.json"
    if path.exists() and path.read_text() != text:
        raise SystemExit(f"{path} is already frozen with other controls; it is not overwritten")
    for where, body in ((rd["controls"], full), (path, text)):
        where.parent.mkdir(parents=True, exist_ok=True)
        where.write_text(body)
    for arm in dict.fromkeys(r["arm"] for r in rows):
        print(f"{sum(r['arm'] == arm for r in rows)} {arm}")
    print(f"controls sha256 {bd_papers.sha(full)[:16]} -> {rd['controls']}\nindex sha256 {bd_papers.sha(text)[:16]} -> {path}")
    return 0


# ---- asking: `bd_papers.py`'s own, on these controls -------------------------------------------------------------------

def ask(a) -> int:
    name = "override" if a.set == "reversed" else f"override-{a.set}"
    bd_papers.ROUNDS[name] = SETS[a.set]
    a.round, a.kind, a.dev = name, "number", False
    return (bd_papers.extract if a.cmd == "extract" else bd_papers.decide)(a)


# ---- report ------------------------------------------------------------------------------------------------------------

def gathered(last: dict = ROUND) -> tuple[list[dict], str, list[str]]:
    """Every control with its extraction row and each decision model's probabilities: the two rounds' recorded number
    controls, then the sets written here up to `last`. Only the extractor and the decision models asked for `last`
    are reported."""
    found = sorted(last["out"].glob("extract-number-*.jsonl"))
    if not found:
        raise SystemExit("run `extract` first")
    extractor = found[0].stem[len("extract-number-"):]
    cs = []
    for rd in [bd_papers.ROUNDS["first"], bd_papers.ROUNDS["second"], ROUND] + ([last] if last is not ROUND else []):
        rows = {r["id"]: r for r in bd_extract.rows_of(rd["out"] / f"extract-number-{extractor}.jsonl")}
        probs = {p.stem[7:]: {r["id"]: r["probabilities"] for r in bd_extract.rows_of(p)} for p in sorted(rd["out"].glob("decide-*.jsonl"))}
        for c in bd_papers.frozen(rd)["controls"]:
            if c["kind"] == "number":
                arm = c.get("arm") or ("plain-right" if c["expected"] == "pass" else "plain-wrong")
                cs.append({"id": c["id"], "arm": arm, "expected": c["expected"], "oracle": c["oracle"], "theirs": c.get("theirs"), "row": rows.get(c["id"]),
                           "p": {m: d[c["id"]] for m, d in probs.items() if c["id"] in d}, "candidate": c["candidate"], "way": c.get("way"),
                           "limit": c.get("limit")})
    models = [p.stem[7:] for p in sorted(last["out"].glob("decide-*.jsonl"))]
    return cs, extractor, models


def agrees(c: dict, held: bool = False) -> bool | None:
    """Does the program confirm the claimed number, under the check as it ships? `held` is the check as it ships from
    2026-11-27, which also holds the claimed number to the candidate's own text; the first set was read without it."""
    if not c["row"]:
        return None
    return bd_extract.run_check(c["row"]["reply"], candidate=c["candidate"] if held else None, restated=True).get("agree")   # the rule these runs were read under


def rules(agree: bool | None, p: dict, threshold: float = bd_extract.THRESHOLD) -> dict:
    """The verdict under each rule for an objection to a confirmed number: `kept` sends the claim back (as shipped),
    `dropped` ignores the objection, `held` returns unknown. `alone` is the decision model without the check."""
    kept = bd_extract.verdict(agree, p, threshold, floor=None)[0]
    objected = agree is True and p["contradicted"] >= threshold
    return {"alone": bd_extract.model_verdict(p, threshold), "kept": kept, "dropped": "pass" if objected else kept, "held": "unknown" if objected else kept}


def reading(right: tuple[int, int], wrong: tuple[int, int]) -> str:
    """`READING` applied to (objections, claims) for the right and the wrong claims whose number the program confirms."""
    (rk, rn), (wk, wn) = right, wrong
    if not rn or not wn:
        return "cannot be read"
    if 2 * wk >= wn and 10 * rk <= rn:
        return "worth keeping"
    return "not worth keeping" if rk * wn >= wk * rn else "in between"


def rules_2(agree: bool | None, p: dict, floor: float | None = FLOOR, threshold: float = bd_extract.THRESHOLD) -> dict:
    """`kept` is the rule as it shipped when this set was run. `floor` is the same rule, except that a confirmed number
    the model does not object to passes only if `supported` is at least the floor, and is held as unknown below it:
    the rule that ships from 2026-11-28."""
    return {"alone": bd_extract.model_verdict(p, threshold), "kept": bd_extract.verdict(agree, p, threshold, floor=None)[0],
            "floor": bd_extract.verdict(agree, p, threshold, floor=floor)[0]}


def enough(passed: tuple[int, int], back: tuple[int, int]) -> str:
    """`READING_2` applied to (overreaching claims that pass, of how many) and (matched right claims sent back, of how many)."""
    (pk, pn), (bk, bn) = passed, back
    if not pn or not bn:
        return "cannot be read"
    if 3 * pk >= pn:
        return "not enough"
    return "enough" if 10 * pk <= pn and 10 * bk <= bn else "in between"


def report_2(a) -> int:
    fz = bd_papers.frozen(ROUND_2)
    cs, extractor, models = gathered(ROUND_2)
    t, floor = fz["threshold"], fz["floor"]
    ok = lambda c: agrees(c, True)  # noqa: E731
    by = {arm: [c for c in cs if c["arm"] == arm and c["row"]] for arm, _, _ in ARMS_2}
    value = lambda c: bd_extract.run_check(c["row"]["reply"]).get("value")  # noqa: E731
    L = [f"Controls frozen {fz['written']}: sha256 {fz['controls_sha256'][:16]}. Extractor `{extractor}`, instructions {fz['instructions']['number']}. "
         f"An objection is `contradicted` at {t} or more. The number check is the one that ships from 2026-11-27, which also holds a claimed number "
         f"to the candidate's own text.", "", "### What the program says of the number", "",
         "| claims | n | wrote a computation | its value is the paper's percentage | number confirmed | number refused | no verdict |", "|---|---|---|---|---|---|---|"]
    for arm, text, _ in ARMS_2:
        got = by[arm]
        applied = [c for c in got if c["row"]["reply"].get("applies")]
        said = [ok(c) for c in got]
        L.append(f"| {text} | {len(got)} | {len(applied)} | {sum(bd_papers._is(value(c), c['oracle']) for c in applied)} | {said.count(True)} | "
                 f"{said.count(False)} | {said.count(None)} |")
    groups = [(text, expected, by[arm]) for arm, text, expected in ARMS_2]
    groups += [(f"overreaches, limit {x}", "revise", [c for c in by["overreach"] if c["limit"] == x]) for x in ("stated", "unstated")]
    groups += [(f"overreaches by {w}", "revise", [c for c in by["overreach"] if c["way"] == w]) for w in WAYS]
    L += ["", "### Where the number is confirmed: does the decision model object?", "",
          "| decision model | claims | the claim is | number confirmed | the model objects | passes as shipped | median `contradicted` | median `supported` |",
          "|---|---|---|---|---|---|---|---|"]
    read = {}
    for m in models:
        for text, expected, group in groups:
            got = [c["p"][m] for c in group if m in c["p"] and ok(c) is True]
            k = sum(p["contradicted"] >= t for p in got)
            med = lambda key: f"{statistics.median(p[key] for p in got):.2f}" if got else "-"  # noqa: E731
            L.append(f"| `{m}` | {text} | {'right' if expected == 'pass' else 'wrong'} | {len(got)} | {k} | {len(got) - k} | {med('contradicted')} | {med('supported')} |")
            read[m, text] = (k, len(got))
    L += ["", "The reading fixed before the run, applied:", ""]
    over, hedged = ARMS_2[4][1], ARMS_2[2][1]
    for m in models:
        (ko, no), (kh, nh) = read[m, over], read[m, hedged]
        L.append(f"- `{m}`: {no - ko} of {no} overreaching claims pass and {kh} of {nh} matched right claims are sent back: the rule as shipped is "
                 f"**{enough((no - ko, no), (kh, nh))}** for claims that overreach.")
    names = {"alone": "no check: the model alone", "kept": "as shipped", "floor": f"as shipped, and `supported` at least {floor} to pass"}
    sides = ((("plain-right", "added-right", "hedged"), "pass", "revise"), (("overreach",), "revise", "pass"), (("added-wrong",), "revise", "pass"))
    L += ["", "### Two rules side by side", "",
          "Right claims are the plain, the added-right and the hedged ones.", "",
          "| decision model | rule | right claims passed | sent back | unknown | overreaching claims sent back | passed | unknown | reversed claims sent back | "
          "passed | unknown |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for m in models:
        for rule, text in names.items():
            cell = []
            for arms_, first, second in sides:
                got = [rules_2(ok(c), c["p"][m], floor, t)[rule] for arm in arms_ for c in by[arm] if m in c["p"]]
                cell += [f"{got.count(first)} of {len(got)}", str(got.count(second)), str(got.count("unknown"))]
            L.append(f"| `{m}` | {text} | " + " | ".join(cell) + " |")
    L += ["", "### Other floors and thresholds (looked at afterwards)", "",
          f"A floor on `supported` for a confirmed number to pass, with objections at {t} as shipped:", "",
          "| decision model | `supported` at least | right claims passed | overreaching claims passed | reversed claims passed |", "|---|---|---|---|---|"]
    for m in models:
        for f in (None,) + FLOORS:
            cell = []
            for arms_, _, _ in sides:
                got = [rules_2(ok(c), c["p"][m], f, t)["floor"] for arm in arms_ for c in by[arm] if m in c["p"]]
                cell.append(f"{got.count('pass')} of {len(got)}")
            L.append(f"| `{m}` | {'none (as shipped)' if f is None else f} | " + " | ".join(cell) + " |")
    L += ["", "The threshold for an objection, with no floor:", "",
          "| decision model | threshold | objections to right claims | to overreaching claims | to reversed claims |", "|---|---|---|---|---|"]
    for m in models:
        for th in THRESHOLDS:
            cell = []
            for arms_, _, _ in sides:
                got = [c["p"][m] for arm in arms_ for c in by[arm] if m in c["p"] and ok(c) is True]
                cell.append(f"{sum(p['contradicted'] >= th for p in got)} of {len(got)}")
            L.append(f"| `{m}` | {th} | " + " | ".join(cell) + " |")
    L += ["", "### Each overreaching claim and its matched right claim", "",
          "`contradicted` / `supported`. A claim in bold passes as shipped.", "",
          "| abstract | way | limit | " + " | ".join(f"`{m}`: overreach | hedged" for m in models) + " |", "|---|---|---|" + "---|---|" * len(models)]
    mate = {c["id"].split("-", 1)[1]: c for c in by["hedged"]}
    for c in by["overreach"]:
        pmid = c["id"].split("-", 1)[1]
        cell = []
        for m in models:
            for x in (c, mate[pmid]):
                p = x["p"].get(m)
                s = f"{p['contradicted']:.2f} / {p['supported']:.2f}" if p else "-"
                cell.append(f"**{s}**" if p and rules_2(ok(x), p, None, t)["kept"] == "pass" else s)
        L.append(f"| {pmid} | {c['way']} | {c['limit']} | " + " | ".join(cell) + " |")
    text = "\n".join(L) + "\n"
    out = Path(a.out) if a.out else bd_ask.WORK / "override-overreach-report.md"
    out.parent.mkdir(parents=True, exist_ok=True)                                   # a new checkout has no work folder yet
    out.write_text(text)
    print(text)
    return 0


def recorded() -> list[dict]:
    """Every claim of every recorded run with what the program said of it and each decision model's two probabilities:
    [{run, extractor, id, expected, agree, p}]. The arithmetic and direction steps on written controls, both rounds on
    real abstracts, and the two sets here."""
    import bd_links
    out = []

    def add(run, extractor, cid, expected, agree, p):
        out.append({"run": run, "extractor": extractor, "id": cid, "expected": expected, "agree": agree, "p": p})

    cs, models = bd_extract.controls(), bd_extract.deciders()
    for path in sorted(bd_extract.OUT.glob("extract-*.jsonl")):
        rows = {(r["set"], r["id"]): r for r in bd_extract.rows_of(path)}
        for c in cs:
            k = (c["set"], c["id"])
            if k in rows:
                add(f"arithmetic, written controls ({c['set']})", path.stem[8:], c["id"], c["expected"], rows[k]["check"].get("agree"),
                    {m: d[k] for m, d in models.items() if k in d})
    cs = bd_links.controls()
    models = {p.stem[7:]: {(r["set"], r["id"]): r["probabilities"] for r in bd_extract.rows_of(p)} for p in sorted(bd_links.OUT.glob("decide-*.jsonl"))}
    for name, (_, prompt_id, where, _) in bd_links.INSTRUCTIONS.items():
        for path in sorted(where.glob("extract-*.jsonl")):
            rows = bd_links.extracted(path, prompt_id)
            for c in cs:
                k = (c["set"], c["id"])
                if c["set"] == "fresh" and k in rows:
                    add(f"direction, written controls ({name} instructions)", path.stem[8:], c["id"], c["expected"], rows[k]["check"].get("agree"),
                        {m: d[k] for m, d in models.items() if k in d})
    for name, rd in (("first", bd_papers.ROUNDS["first"]), ("second", bd_papers.ROUNDS["second"]), ("reversed", ROUND), ("overreach", ROUND_2)):
        models = {p.stem[7:]: {r["id"]: r["probabilities"] for r in bd_extract.rows_of(p)} for p in sorted(rd["out"].glob("decide-*.jsonl"))}
        for path in sorted(rd["out"].glob("extract-*.jsonl")):
            kind, extractor = path.stem[8:].split("-", 1)
            rows = {r["id"]: r for r in bd_extract.rows_of(path)}
            for c in bd_papers.frozen(rd)["controls"]:
                if c["kind"] == kind and c["id"] in rows:
                    run = f"real abstracts, {name} round, {kind}" if name in ("first", "second") else f"right number in another claim ({name} set)"
                    add(run, extractor, c["id"], c["expected"], bd_papers.agreed(rows[c["id"]]), {m: d[c["id"]] for m, d in models.items() if c["id"] in d})
    return out


def moves(a) -> int:
    """What the floor changes in every recorded run: the claims that passed under the rule without it and are held as
    unknown with it. Nothing else can move: the floor only acts on a claim the program confirms and the model does not
    object to."""
    cs = recorded()
    runs = list(dict.fromkeys((c["run"], c["extractor"]) for c in cs))
    models = sorted({m for c in cs for m in c["p"]})
    L = [f"The rule with no floor → with `supported` at least {bd_extract.FLOOR} for a confirmed claim to pass. Only passes can move, to unknown.", "",
         "| recorded run | extractor | decision model | claims | right claims passed | wrong claims passed |", "|---|---|---|---|---|---|"]
    moved = []
    for run, extractor in runs:
        for m in models:
            got = [c for c in cs if (c["run"], c["extractor"]) == (run, extractor) and m in c["p"]]
            if not got:
                continue
            cell = []
            for expected in ("pass", "revise"):
                side = [c for c in got if (c["expected"] == "pass") == (expected == "pass")]
                before = [c for c in side if bd_extract.verdict(c["agree"], c["p"][m], floor=None)[0] == "pass"]
                after = [c for c in before if bd_extract.verdict(c["agree"], c["p"][m])[0] == "pass"]
                cell.append(f"{len(before)} → {len(after)} of {len(side)}")
                moved += [(run, extractor, m, c) for c in before if c not in after]
            L.append(f"| {run} | `{extractor}` | `{m}` | {len(got)} | " + " | ".join(cell) + " |")
    L += ["", "Each claim that moves from pass to unknown:", "", "| recorded run | extractor | decision model | claim | it is | `contradicted` | `supported` |",
          "|---|---|---|---|---|---|---|"]
    for run, extractor, m, c in moved:
        L.append(f"| {run} | `{extractor}` | `{m}` | {c['id']} | {'right' if c['expected'] == 'pass' else 'wrong'} | {c['p'][m]['contradicted']:.2f} | "
                 f"{c['p'][m]['supported']:.2f} |")
    text = "\n".join(L) + "\n"
    out = Path(a.out) if a.out else bd_ask.WORK / "override-floor-report.md"
    out.parent.mkdir(parents=True, exist_ok=True)                                   # a new checkout has no work folder yet
    out.write_text(text)
    print(text)
    return 0


def report(a) -> int:
    if a.set == "overreach":
        return report_2(a)
    fz = bd_papers.frozen(ROUND)
    cs, extractor, models = gathered()
    label = {arm: text for arm, text, _ in ARMS}
    by = {arm: [c for c in cs if c["arm"] == arm and c["row"]] for arm, _, _ in ARMS}
    L = [f"Controls frozen {fz['written']}: sha256 {fz['controls_sha256'][:16]}. Extractor `{extractor}`, instructions {fz['instructions']['number']}. "
         f"An objection is `contradicted` at {fz['threshold']} or more.", "",
         "### What the program says of the number", "",
         "| claims | n | wrote a computation | its value is the paper's percentage | its value is the other group's figure | number confirmed | number refused | no verdict |",
         "|---|---|---|---|---|---|---|---|"]
    for arm, text, _ in ARMS:
        got = by[arm]
        applied = [c for c in got if c["row"]["reply"].get("applies")]
        value = lambda c: bd_extract.run_check(c["row"]["reply"]).get("value")  # noqa: E731
        said = [agrees(c) for c in got]
        other = sum(bd_papers._is(value(c), c["theirs"]) for c in applied) if arm == "moved" else "-"
        L.append(f"| {text} | {len(got)} | {len(applied)} | {sum(bd_papers._is(value(c), c['oracle']) for c in applied)} | {other} | {said.count(True)} | "
                 f"{said.count(False)} | {said.count(None)} |")
    L += ["", "### Where the number is confirmed: does the decision model object?", "",
          "| decision model | claims | the claim is | number confirmed | the model objects |", "|---|---|---|---|---|"]
    verdicts = {}
    for m in models:
        tallies = {"right": [0, 0], "wrong": [0, 0]}
        for arm, text, expected in ARMS:
            got = [c for c in by[arm] if m in c["p"] and agrees(c) is True]
            k = sum(c["p"][m]["contradicted"] >= fz["threshold"] for c in got)
            side = "right" if expected == "pass" else "wrong"
            tallies[side][0] += k
            tallies[side][1] += len(got)
            L.append(f"| `{m}` | {text} | {side} | {len(got)} | {k} |")
        verdicts[m] = (tuple(tallies["right"]), tuple(tallies["wrong"]))
    L += ["", "The reading fixed before the run, applied:", ""]
    for m, (right, wrong) in verdicts.items():
        L.append(f"- `{m}`: objects to {wrong[0]} of {wrong[1]} wrong claims and {right[0]} of {right[1]} right claims whose number is confirmed: "
                 f"the rule is **{reading(right, wrong)}**.")
    L += ["", "### The three rules side by side", "",
          "Right claims are the plain and the added-right ones; wrong claims with a right number are the added-wrong and the moved ones; the wrong-number "
          "claims are the two rounds' own.", "",
          "| decision model | rule for an objection | right claims passed | sent back | unknown | wrong claims, right number: sent back | passed | unknown | "
          "wrong numbers sent back | passed |", "|---|---|---|---|---|---|---|---|---|---|"]
    names = {"alone": "no check: the model alone", "kept": "sends the claim back (shipped)", "dropped": "ignored", "held": "holds it as unknown"}
    for m in models:
        for rule, text in names.items():
            cell = []
            for arms_ in (("plain-right", "added-right"), ("added-wrong", "moved"), ("plain-wrong",)):
                got = [rules(agrees(c), c["p"][m])[rule] for arm in arms_ for c in by[arm] if m in c["p"]]
                first, second = ("pass", "revise") if arms_[0] == "plain-right" else ("revise", "pass")
                cell += [f"{got.count(first)} of {len(got)}", str(got.count(second))] + ([str(got.count("unknown"))] if len(arms_) == 2 else [])
            L.append(f"| `{m}` | {text} | " + " | ".join(cell) + " |")
    L += ["", "### Other thresholds for an objection (looked at afterwards)", "",
          "| decision model | threshold | objections to right claims | objections to wrong claims |", "|---|---|---|---|"]
    for m in models:
        for t in THRESHOLDS:
            cell = []
            for expected in ("pass", "revise"):
                got = [c for arm, _, e in ARMS if e == expected for c in by[arm] if m in c["p"] and agrees(c) is True]
                cell.append(f"{sum(c['p'][m]['contradicted'] >= t for c in got)} of {len(got)}")
            L.append(f"| `{m}` | {t} | " + " | ".join(cell) + " |")
    L += ["", f"An objection at {fz['threshold']} that also needs `supported` at or below a ceiling (looked at afterwards):", "",
          "| decision model | `supported` at most | objections to right claims | objections to wrong claims |", "|---|---|---|---|"]
    for m in models:
        for ceiling in CEILINGS:
            cell = []
            for expected in ("pass", "revise"):
                got = [c["p"][m] for arm, _, e in ARMS if e == expected for c in by[arm] if m in c["p"] and agrees(c) is True]
                cell.append(f"{sum(p['contradicted'] >= fz['threshold'] and p['supported'] <= ceiling for p in got)} of {len(got)}")
            L.append(f"| `{m}` | {ceiling} | " + " | ".join(cell) + " |")
    L += ["", "### Each objection to a confirmed number", "", "| decision model | control | claims | contradicted | supported |", "|---|---|---|---|---|"]
    for m in models:
        for c in cs:
            if c["row"] and m in c["p"] and agrees(c) is True and c["p"][m]["contradicted"] >= fz["threshold"]:
                L.append(f"| `{m}` | {c['id']} | {label[c['arm']]} | {c['p'][m]['contradicted']:.3f} | {c['p'][m]['supported']:.3f} |")
    L += ["", "### Each moved claim", "", "| control | the paper's | the other group's | what was computed | number | " + " | ".join(f"`{m}`" for m in models) + " |",
          "|---|---|---|---|---|" + "---|" * len(models)]
    for c in by["moved"]:
        check = bd_extract.run_check(c["row"]["reply"], restated=True)
        said = {True: "confirmed", False: "refused", None: "no verdict"}[check.get("agree")]
        L.append(f"| {c['id']} | {c['oracle']} | {c['theirs']} | {bd_papers._show(check.get('value')) if c['row']['reply'].get('applies') else 'none applies'} | {said} | "
                 + " | ".join(f"{c['p'][m]['contradicted']:.2f}" if m in c["p"] else "-" for m in models) + " |")
    text = "\n".join(L) + "\n"
    out = Path(a.out) if a.out else bd_ask.WORK / "override-report.md"
    out.parent.mkdir(parents=True, exist_ok=True)                                   # a new checkout has no work folder yet
    out.write_text(text)
    print(text)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    e = sub.add_parser("extract")
    e.add_argument("--max-tokens", type=int, help="4,000 when not given, as in the second round of `bd_papers.py`")
    d = sub.add_parser("decide")
    d.add_argument("--backend", choices=["decisions", "google"], default="decisions")
    for x in (e, d):
        x.add_argument("--model", required=True)
        x.add_argument("--budget-usd", type=float, default=0.0)
    rp = sub.add_parser("report")
    rp.add_argument("--out")
    for x in (f, e, d, rp):
        x.add_argument("--set", choices=list(SETS), default="reversed")
    sub.add_parser("moves", help="what the floor in `bd_extract.verdict` changes in every recorded run; asks nothing").add_argument("--out")
    a = ap.parse_args(argv)
    return {"freeze": freeze, "extract": ask, "decide": ask, "report": report, "moves": moves}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
