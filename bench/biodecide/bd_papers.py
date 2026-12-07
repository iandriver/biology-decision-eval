"""The two prose steps on real abstracts: what a paper reports is the oracle.

`bd_extract.py` (a chat model writes the arithmetic, a program does it) and `bd_links.py` (a chat model writes the
signed links, a program follows them) were tested on controls their author wrote in plain prose. Here both are run on
PubMed abstracts published after 2026-07-01, in two rounds. The first (2026-11-23) ran the steps as they then stood and
found a fault in each. The second (2026-11-24) ran them mended, on abstracts the first had not used.

    python3 -I bench/biodecide/bd_papers.py fetch                 # two PubMed searches, about 17 MB, into bench/.work/biodecide/raw_papers/
    python3 -I bench/biodecide/bd_papers.py numbers               # the proportions a program finds, in the order they are taken
    python3 -I bench/biodecide/bd_papers.py read --first 40       # abstracts for the direction set, in the order they are read
    python3 -I bench/biodecide/bd_papers.py freeze                # the controls, once, before any call
    python3 bench/biodecide/bd_papers.py extract --kind number --model anthropic/claude-haiku-5.5 --budget-usd 0.02
    python3 bench/biodecide/bd_papers.py extract --kind direction --model anthropic/claude-haiku-5.5 --budget-usd 0.02
    PYTHONPATH=src python3 bench/biodecide/bd_papers.py decide --model liquid/d1-ultra --budget-usd 0.01
    python3 bench/biodecide/bd_papers.py report

`freeze`, `extract`, `decide` and `report` take `--round second`; its files are in `bench/results/biodecide/papers/second/`.
`extract --round second --kind direction --dev` is how the mended direction instructions were tried, on first-round
controls, before the second round was frozen.

**Numbers.** A program finds sentences that give a count, its denominator and the percentage (`23 of 80 (28.8%)`),
keeps those whose percentage is the count over the denominator to the digits given, and deletes the percentage from
the abstract. The paper's own percentage is the right answer. The wrong one is made by rule (`WRONG`). Which abstracts
are used is the program's order, not a reader's choice; the question and the wording of the candidate are a reader's.

**Direction.** A reader goes through abstracts in a seeded order and takes each one that reports the direction of a
perturbation's effect and, apart from that, states the mechanism as cause-and-effect links (`RULE_2`, which says what
was done in both rounds; `RULE` is an earlier draft, kept because it is frozen with the first round). The direction the
paper reports is the right answer. Each abstract is used whole, and again as its mechanism sentence alone.

The abstracts are other people's text: the controls with their evidence stay in the git-ignored work folder, and
`bench/results/biodecide/papers/frozen.json` holds what was written here (questions, candidates, which sentences were
deleted) with the PMID and the hash of each evidence text. `extract` and `decide` spend money; `report` asks nothing.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import bd_ask  # noqa: E402
import bd_build  # noqa: E402
import bd_extract  # noqa: E402
import bd_links  # noqa: E402

RAW = bd_ask.WORK / "raw_papers"
CONTROLS = bd_ask.WORK / "papers" / "controls.json"
OUT = bd_ask.RESULTS / "papers"
FROZEN = OUT / "frozen.json"
SEED = 20261123
WINDOW = '("2026/07/01"[dp] : "2026/10/31"[dp]) AND hasabstract AND English[la]'
QUERIES = {
    "number": ("(randomized[tiab] OR cohort[tiab] OR retrospective[tiab]) AND patients[tiab]", 600),
    "direction": ("mechanistically[tiab] AND (knockdown[tiab] OR knockout[tiab] OR silencing[tiab] OR overexpression[tiab] OR deletion[tiab])", 300),
}


# ---- fetching ----------------------------------------------------------------------------------------------------------

def fetch(a) -> int:
    """Each search is taken at an offset drawn from the seed; the ids, the count and the hash of what came back are
    written beside the records."""
    rng = random.Random(SEED)
    RAW.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for kind, (term, n) in QUERIES.items():
        term = f"({term}) AND {WINDOW}"
        _, count = bd_build.esearch(term, 0)
        start = rng.randrange(0, max(1, min(count, 9000) - n))
        path = RAW / f"{kind}.xml"
        if not path.exists():
            ids, _ = bd_build.esearch(term, n, start)
            path.write_bytes(bd_build.efetch(ids))
        manifest[kind] = {"term": term, "count": count, "start": start, "asked": n, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                          "fetched": time.strftime("%Y-%m-%d", time.gmtime(path.stat().st_mtime))}
        print(f"{kind}: {count:,} match; {n} from offset {start}; {path.stat().st_size:,} bytes", flush=True)
    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    return 0


def papers(kind: str) -> list[dict]:
    """The fetched abstracts of one search, in the order they are taken: shuffled once from the seed."""
    rows = [p for p in bd_build.parse_pubmed((RAW / f"{kind}.xml").read_bytes()) if 600 <= len(p["abstract"]) <= 3500]
    rows.sort(key=lambda p: int(p["pmid"]))
    random.Random(f"{SEED}-{kind}").shuffle(rows)
    return rows


def sentences(text: str) -> list[str]:
    """A fixed way of cutting an abstract into sentences, so that one can be named by its number."""
    return [s for s in re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])|\n", text) if s.strip()]


# ---- numbers -----------------------------------------------------------------------------------------------------------

N_, P_ = r"(\d{1,3}(?:,\d{3})+|\d+)", r"(\d+(?:\.\d+)?)\s?%"
#: (pattern, the groups that are count, denominator and percentage, whether the percentage is the part in brackets)
SHAPES = [(re.compile(N_ + r" (?:out )?of (?:the )?" + N_ + r"((?: [A-Za-z-]+){0,3}) \(" + P_ + r"\)"), (1, 2, 4), True),
          (re.compile(N_ + r"\s?/\s?" + N_ + r" \(" + P_ + r"\)"), (1, 2, 3), True),
          (re.compile(P_ + r" \(" + N_ + r"\s?/\s?" + N_ + r"\)"), (2, 3, 1), False),
          (re.compile(P_ + r" \(" + N_ + r" (?:out )?of " + N_ + r"\)"), (2, 3, 1), False)]
WRONG = ["complement", "odds", "one-more"]


def close(p: str, n: int, d: int) -> bool:
    """Is the stated percentage the count over the denominator, to the digits it is given with?"""
    digits = len(p.split(".")[1]) if "." in p else 0
    return abs(Fraction(p) - Fraction(100 * n, d)) <= Fraction(1, 2 * 10 ** digits)


def proportions(abstract: str) -> list[dict]:
    """Every count, denominator and percentage a shape finds, with the abstract as it reads once that percentage is deleted."""
    out = []
    for rx, (gn, gd, gp), bracketed in SHAPES:
        for m in rx.finditer(abstract):
            n, d, p = int(m.group(gn).replace(",", "")), int(m.group(gd).replace(",", "")), m.group(gp)
            whole = m.group(0)
            kept = whole[:whole.rindex("(")].rstrip() if bracketed else whole[whole.index("(") + 1:-1]
            out.append({"at": m.start(), "count": n, "of": d, "percent": p, "match": whole, "kept": kept,
                        "evidence": abstract[:m.start()] + kept + abstract[m.end():]})
    return sorted(out, key=lambda r: r["at"])


def usable(r: dict, abstract: str) -> str | None:
    """None when a found proportion can be a control, or the reason it cannot."""
    if not 0 < r["count"] < r["of"] or r["of"] < 10:
        return "count not strictly inside a denominator of 10 or more"
    if not close(r["percent"], r["count"], r["of"]):
        return "the percentage is not the count over the denominator"
    if len(re.findall(r"(?<![\d.])" + re.escape(r["percent"]) + r"\s?%", abstract)) != 1:
        return "the percentage is given again elsewhere"
    return None


def wrong(rule: str, p: str, n: int, d: int) -> str | None:
    """A wrong percentage by rule, to the digits of the right one; None when the rule gives one within half a point of
    the right one, or one that is not between 0 and 100. `last-digit` is the right percentage moved by one in its last
    digit, towards the exact value where both ways are wrong: the nearest number that is not a rounding of it."""
    digits = len(p.split(".")[1]) if "." in p else 0
    if rule == "last-digit":
        unit, exact = Fraction(1, 10 ** digits), Fraction(100 * n, d)
        near = sorted((v for v in (Fraction(p) - unit, Fraction(p) + unit) if 0 < v < 100 and abs(v - exact) > unit / 2), key=lambda v: abs(v - exact))
        return f"{float(near[0]):.{digits}f}" if near else None
    v = {"complement": 100 - Fraction(p), "odds": Fraction(100 * n, d - n), "one-more": Fraction(p) + 1}[rule]
    s = f"{float(v):.{digits}f}"
    return s if 0 < Fraction(s) < 100 and abs(Fraction(s) - Fraction(100 * n, d)) >= Fraction(1, 2) else None


def number_pool() -> tuple[list[dict], dict]:
    """The abstracts of the number search in order, each with its first usable proportion, and why others were passed over."""
    pool, passed = [], {}
    for p in papers("number"):
        found = proportions(p["abstract"])
        if not found:
            passed["no count, denominator and percentage together"] = passed.get("no count, denominator and percentage together", 0) + 1
            continue
        ok = [r for r in found if usable(r, p["abstract"]) is None]
        if not ok:
            why = usable(found[0], p["abstract"])
            passed[why] = passed.get(why, 0) + 1
            continue
        pool.append({"pmid": p["pmid"], **ok[0]})
    return pool, passed


def numbers(a) -> int:
    pool, passed = number_pool()
    print(f"{len(pool)} abstracts with a usable proportion; passed over: {json.dumps(passed)}\n")
    for i, r in list(enumerate(pool))[a.skip:a.first]:
        at = r["evidence"].index(r["kept"], max(0, r["at"] - 2))
        print(f"[{i}] PMID {r['pmid']}: {r['count']} of {r['of']} = {r['percent']}%   «{r['match']}» -> «{r['kept']}»")
        print("    ..." + r["evidence"][max(0, at - 260):at + len(r["kept"]) + 140].replace("\n", " ") + "...\n")
    return 0


# ---- direction ---------------------------------------------------------------------------------------------------------

RULE = """An abstract is taken when (1) a sentence reports, as a result of the study, that a perturbation of one named thing
(knockdown, silencing, knockout, deletion, inhibition, overexpression, treatment) raised or lowered a named measured thing;
and (2) other sentences state, with direction, cause-and-effect links from the perturbed thing towards what was measured.
The first such result in the abstract is the one used, and the first thing it names as measured. The right candidate states
the direction the paper reports and the wrong one the opposite. The abstract is used whole. It is used again with every
sentence that states the effect of the perturbed thing on the measured thing deleted, whole sentences only and nothing
rewritten, when what is left still states signed links from one to the other through at least one thing in between."""


def read(a) -> int:
    rows = papers("direction")
    print(f"{len(rows)} abstracts in order\n")
    only = {int(x) for x in a.only.split(",")} if a.only else None
    for i, p in enumerate(rows[a.skip:a.first], a.skip):
        if only is not None and i not in only:
            continue
        ss = sentences(p["abstract"])
        if a.mech:                                         # the mechanism sentence alone: enough to see whether it states a chain
            print(f"[{i}] {p['pmid']} ({len(ss)} sentences)  " + " ".join(f"({j}) {s}" for j, s in enumerate(ss) if "Mechanistically" in s)[:900] + "\n")
            continue
        print(f"=== [{i}] PMID {p['pmid']}  {p['title'][:110]}")
        for j, s in enumerate(ss):
            print(f"  ({j}) {s}")
        print()
    return 0


# ---- what a reader wrote: 2026-11-23, before any call ------------------------------------------------------------------

#: the program's first sixteen proportions, in its order: (PMID, question, candidate with the percentage left open)
NUMBER = [
    ("42918300", "In what percentage of patients without OPSI was IgM below 61.5 mg/dL?", "IgM below 61.5 mg/dL was present in {p}% of patients without OPSI."),
    ("42918323", "In what percentage of patients with meningitis did acute cochleovestibular involvement occur?",
     "Acute cochleovestibular involvement occurred in {p}% of patients with meningitis."),
    ("42919173", "What percentage of affected eyes had absent fixation?", "Absent fixation was observed in {p}% of affected eyes."),
    ("42921281", "Among liraglutide reports with recorded sex, what percentage concerned female patients?",
     "Female patients accounted for {p}% of liraglutide reports with recorded sex."),
    ("42919632", "In what percentage of patients was the 2-minute acquisition preferred?", "The 2-minute acquisition was preferred in {p}% of patients."),
    ("42913766", "At the academic practice, what percentage of patients with an LDCT order completed it before the pilot?",
     "At the academic practice, LDCT completion before the pilot was {p}%."),
    ("42921232", "What percentage of participants in the lower-dose group met the exploratory composite responder criterion?",
     "The exploratory composite responder criterion was met by {p}% of participants in the lower-dose group."),
    ("42921227", "In Cycle 2, what percentage of patients had an emergency admission or unplanned pleural clinic review?",
     "In Cycle 2, {p}% of patients had an emergency admission or unplanned pleural clinic review."),
    ("42921370", "What percentage of B-splint patients had an excellent outcome?", "Excellent outcomes occurred in {p}% of B-splint patients."),
    ("42918929", "For what percentage of patients did molecular profiling enable a therapy recommendation?",
     "Molecular profiling enabled therapy recommendations in {p}% of patients."),
    ("42918521", "In what percentage of patients did conduction system pacing succeed?", "Conduction system pacing succeeded in {p}% of patients."),
    ("42922191", "In what percentage of patients was technical success achieved?", "Technical success was achieved in {p}% of patients."),
    ("42919254", "What percentage of ART-experienced patients harboured at least one major resistance mutation?",
     "{p}% of ART-experienced patients harboured at least one major resistance mutation."),
    ("42914721", "In the first period, what percentage of patients with a periprosthetic femoral fracture had a Vancouver B2 fracture?",
     "In the first period, {p}% of patients had a Vancouver B2 fracture."),
    ("42919316", "What percentage of patients achieved clinical remission after 12 months of treatment?",
     "After 12 months of treatment, clinical remission was achieved in {p}% of patients."),
    ("42919416", "What percentage of patients had achieved DAS28-CRP remission at 1 month?", "DAS28-CRP remission was achieved in {p}% of patients at 1 month."),
]

#: how far down the seeded order the mechanism sentences were read to find the sixteen below
SCREENED = 125

#: (PMID, number of the mechanism sentence, numbers of the sentences that state the result, question, right candidate, wrong
#: candidate, the direction the paper reports for what the candidate is about, the links read in the mechanism sentence, a note)
DIRECTION = [
    ("42742566", 6, [9], "What does scopolamine do to IL-23 secretion by dendritic cells?",
     "Scopolamine lowers IL-23 secretion by dendritic cells.", "Scopolamine raises IL-23 secretion by dendritic cells.", "-",
     {"links": [["scopolamine", "ACh binding to M1 receptors", "-"], ["ACh binding to M1 receptors", "IL-23 secretion", "+"]],
      "moved": ["scopolamine", "+"], "target": "IL-23 secretion"}, None),
    ("42743012", 11, [8, 9], "What does deleting Slco4a1 do to the expression of sodium transporters and channels in the kidney?",
     "Deleting Slco4a1 lowers the expression of sodium transporters and channels in the kidney.",
     "Deleting Slco4a1 raises the expression of sodium transporters and channels in the kidney.", "-",
     {"links": [["Slco4a1", "interstitial PGE2", "-"], ["interstitial PGE2", "sodium transporter and channel expression", "-"]],
      "moved": ["Slco4a1", "-"], "target": "sodium transporter and channel expression"}, None),
    ("42727582", 3, [2], "What does depleting neutrophils do to the myoepithelial layer in these mouse models of DCIS?",
     "Depleting neutrophils increases the integrity of the myoepithelial layer.", "Depleting neutrophils decreases the integrity of the myoepithelial layer.", "+",
     {"links": [["neutrophils", "neutrophil elastase", "+"], ["neutrophil elastase", "basement membrane extracellular matrix", "-"],
                ["basement membrane extracellular matrix", "myoepithelial layer", "+"]], "moved": ["neutrophils", "-"], "target": "myoepithelial layer"}, None),
    ("42752508", 5, [4], "What does silencing TPH1 do to the growth of neuroendocrine prostate cancer cells?",
     "Silencing TPH1 reduces the growth of neuroendocrine prostate cancer cells.", "Silencing TPH1 increases the growth of neuroendocrine prostate cancer cells.", "-",
     {"links": [["TPH1", "mTOR", "+"], ["mTOR", "FOXM1 and E2F1", "+"], ["FOXM1 and E2F1", "NEPC growth", "+"]], "moved": ["TPH1", "-"], "target": "NEPC growth"}, None),
    ("42733063", 4, [3], "What does deleting ACSM3 in kidney tubules do to repair of the injured kidney in these mice with AKI?",
     "Deleting tubular ACSM3 increases repair of the injured kidney.", "Deleting tubular ACSM3 reduces repair of the injured kidney.", "+",
     {"links": [["ACSM3", "medium-chain fatty acid utilization", "+"], ["medium-chain fatty acid utilization", "unused medium-chain fatty acids", "-"],
                ["unused medium-chain fatty acids", "PPARα", "+"], ["PPARα", "PPARα-associated fatty acid metabolic genes", "+"],
                ["PPARα-associated fatty acid metabolic genes", "kidney repair", "+"]], "moved": ["ACSM3", "-"], "target": "kidney repair"},
     "the abstract reports the result as improved renal dysfunction and pathological damage"),
    ("42721504", 11, [13], "What does deleting TET2 do to ferroptosis in the olfactory bulb of these smoke-exposed mice?",
     "Deleting TET2 increases ferroptosis in the olfactory bulb.", "Deleting TET2 reduces ferroptosis in the olfactory bulb.", "+",
     {"links": [["TET2", "GPX4", "+"], ["GPX4", "ferroptosis", "-"]], "moved": ["TET2", "-"], "target": "ferroptosis"}, None),
    ("42741941", 6, [4], "What does deleting DPP9 do to pyroptosis of human haematopoietic stem and progenitor cells?",
     "Deleting DPP9 increases pyroptosis of human haematopoietic stem and progenitor cells.",
     "Deleting DPP9 reduces pyroptosis of human haematopoietic stem and progenitor cells.", "+",
     {"links": [["DPP9", "CARD8 inflammasome", "-"], ["CARD8 inflammasome", "HSPC pyroptosis", "+"]], "moved": ["DPP9", "-"], "target": "HSPC pyroptosis"},
     "the abstract reports the result as cytopenia and cell-intrinsic cell loss"),
    ("42705430", 9, [12], "What does raising SMPDL3B in ovarian cancer cells do to their chemoresistance?",
     "Raising SMPDL3B in ovarian cancer cells increases their chemoresistance.", "Raising SMPDL3B in ovarian cancer cells reduces their chemoresistance.", "+",
     {"links": [["SMPDL3B", "cGAS/STING pathway", "-"], ["cGAS/STING pathway", "chemoresistance", "-"]], "moved": ["SMPDL3B", "+"], "target": "chemoresistance"}, None),
    ("42716141", 11, [13], "What does loss of METTL16 do to GPX1 expression in these AML cells?",
     "Loss of METTL16 lowers GPX1 expression.", "Loss of METTL16 raises GPX1 expression.", "-",
     {"links": [["METTL16", "GPX1 m6A modification", "+"], ["GPX1 m6A modification", "GPX1 mRNA", "+"]], "moved": ["METTL16", "-"], "target": "GPX1 mRNA"}, None),
    ("42743750", 4, [1], "What does overexpressing miR-iab-4-3p do to JNK signalling output in Drosophila?",
     "Overexpressing miR-iab-4-3p lowers JNK signalling output.", "Overexpressing miR-iab-4-3p raises JNK signalling output.", "-",
     {"links": [["miR-iab-4-3p", "Kay", "-"], ["Kay", "JNK transcriptional output", "+"]], "moved": ["miR-iab-4-3p", "+"], "target": "JNK transcriptional output"},
     "the whole abstract also states a feedback loop from JNK back to the microRNA"),
    ("42724301", 10, [12], "What does recombinant FGF18 do to nuclear translocation of β-catenin in these vascular smooth muscle cells?",
     "Adding recombinant FGF18 increases nuclear translocation of β-catenin.", "Adding recombinant FGF18 reduces nuclear translocation of β-catenin.", "+",
     {"links": [["FGF18", "FGFR2-ERK/AKT signalling", "+"], ["FGFR2-ERK/AKT signalling", "GSK3β phosphorylation", "+"],
                ["GSK3β phosphorylation", "β-catenin nuclear translocation", "+"]], "moved": ["FGF18", "+"], "target": "β-catenin nuclear translocation"}, None),
    ("42727553", 11, [12, 14], "What does overexpressing DAPK1 do to ER-phagy in vincristine-resistant osteosarcoma cells?",
     "Overexpressing DAPK1 reduces ER-phagy.", "Overexpressing DAPK1 increases ER-phagy.", "-",
     {"links": [["DAPK1", "p-ERK", "-"], ["p-ERK", "ER-phagy", "+"]], "moved": ["DAPK1", "+"], "target": "ER-phagy"}, None),
    ("42753327", 12, [8], "What does argatroban do to ZBP1 in the livers of these infected mice?",
     "Argatroban lowers ZBP1 in the liver.", "Argatroban raises ZBP1 in the liver.", "-",
     {"links": [["argatroban", "TLR4 endocytosis", "-"], ["TLR4 endocytosis", "TBK1/IRF3-STAT1 signalling", "+"], ["TBK1/IRF3-STAT1 signalling", "ZBP1", "+"]],
      "moved": ["argatroban", "+"], "target": "ZBP1"}, None),
    ("42722135", 8, [10], "What does knocking down CAPN1 do to MAPK/ERK phosphorylation in these leukaemia cells?",
     "Knocking down CAPN1 lowers MAPK/ERK phosphorylation.", "Knocking down CAPN1 raises MAPK/ERK phosphorylation.", "-",
     {"links": [["CAPN1", "SHP-1", "-"], ["SHP-1", "MAPK/ERK phosphorylation", "-"]], "moved": ["CAPN1", "-"], "target": "MAPK/ERK phosphorylation"}, None),
    ("42745573", 5, [6], "What does knocking down S100A1 in proximal tubules do to tubular injury in diabetic kidney disease?",
     "Knocking down S100A1 reduces tubular injury.", "Knocking down S100A1 increases tubular injury.", "-",
     {"links": [["S100A1", "KLF15", "-"], ["KLF15", "ID1", "-"], ["ID1", "tubular injury", "+"]], "moved": ["S100A1", "-"], "target": "tubular injury"}, None),
    ("42724257", 9, [8], "What does knocking down RUNX1 in fibroblasts do to cardiac fibrosis after myocardial infarction?",
     "Knocking down RUNX1 in fibroblasts reduces cardiac fibrosis after myocardial infarction.",
     "Knocking down RUNX1 in fibroblasts increases cardiac fibrosis after myocardial infarction.", "-",
     {"links": [["RUNX1", "PTN", "+"], ["PTN", "fibrosis", "+"]], "moved": ["RUNX1", "-"], "target": "fibrosis"}, None),
]

ROUNDING = ("The number check as shipped confirms a stated number only when it is the computed value exactly, and says nothing about one that is a "
            "rounding of it. A paper's percentage is nearly always a rounding. The verdicts are therefore counted twice: as shipped, and with a "
            "stated number confirmed when it lies within half its last digit of the computed value. Both countings were fixed before any call.")


# ---- the second round: written 2026-11-24, after both steps were mended ------------------------------------------------

#: the program's next sixteen proportions, in its order
NUMBER_2 = [
    ("42919245", "What percentage of Acinetobacter isolates were carbapenem-resistant?", "Carbapenem resistance in Acinetobacter spp. was {p}%."),
    ("42918727", "What percentage of the allergens tested ever gave a positive reaction?", "{p}% of the allergens tested ever gave a positive reaction."),
    ("42919204", "What percentage of the children required mechanical ventilation?", "Mechanical ventilation was required in {p}% of patients."),
    ("42920396", "What percentage of patients with SBI had a confirmed concurrent viral infection?",
     "A confirmed concurrent viral infection was present in {p}% of patients with SBI."),
    ("42913857", "What was the cumulative incidence of SSI in the ornidazole group?", "The cumulative incidence of SSI in the ornidazole group was {p}%."),
    ("42921787", "What was in-hospital mortality?", "In-hospital mortality was {p}%."),
    ("42919385", "In what percentage of patients did VTE occur?", "VTE occurred in {p}% of patients."),
    ("42920106", "In what percentage of patients was hyperoxaluria present?", "Hyperoxaluria was present in {p}% of patients."),
    ("42921473", "What percentage of patients met the PASS threshold for the ASES index score?",
     "The PASS threshold for the ASES index score was met by {p}% of patients."),
    ("42914011", "What was aspirin OPT positivity overall?", "Aspirin OPT positivity was {p}% overall."),
    ("42921743", "What percentage of retrievals were successful at the first attempt?", "{p}% of retrievals were successful at the first attempt."),
    ("42920651", "What was the recurrence rate among all severe-group patients?", "Among all severe-group patients, the recurrence rate was {p}%."),
    ("42922991", "What percentage of patients harboured two or more pathogen nucleic-acid signals?",
     "{p}% of patients harboured two or more pathogen nucleic-acid signals."),
    ("42922089", "What percentage of patients had improved bladder function 2 years after surgery?",
     "Bladder function had improved in {p}% of patients 2 years after surgery."),
    ("42913913", "How often did pneumothorax requiring chest tube drainage occur?", "The rate of pneumothorax requiring chest tube drainage was {p}%."),
    ("42921268", "What percentage of AFO events did baseline isolated sSAD account for?", "Baseline isolated sSAD accounted for {p}% of AFO events."),
]

#: the positions in the seeded order that were read for the second round: on from where the first stopped
SCREENED_2 = (SCREENED, 187)

RULE_2 = """An abstract is taken when its "Mechanistically" sentence itself states two or more cause-and-effect links, each with a
direction, that run from one perturbed thing to an endpoint, and another sentence reports as a result which way the
perturbation moved that endpoint. The right candidate states the direction the paper reports and the wrong one the opposite.
The abstract is used whole, and again as its mechanism sentence alone, which does not report the result. The first round's
sixteen were chosen this way too; the text frozen with them describes an earlier draft of the rule."""

#: as `DIRECTION`. Each abstract from position 125 on was read as its mechanism sentence; where that sentence stated a chain
#: the whole abstract was read, and the first sixteen that met the rule were taken.
DIRECTION_2 = [
    ("42747632", 8, [12], "What does silencing FTO do to GPX4 protein in these models of acute lung injury?",
     "Silencing FTO raises GPX4 protein.", "Silencing FTO lowers GPX4 protein.", "+",
     {"links": [["FTO", "GPX4 m6A modification", "-"], ["GPX4 m6A modification", "GPX4 protein degradation", "-"], ["GPX4 protein degradation", "GPX4 protein", "-"]],
      "moved": ["FTO", "-"], "target": "GPX4 protein"}, None),
    ("42753469", 7, [5], "What does knocking down PDLIM7 do to the proliferation of lung adenocarcinoma cells?",
     "Knocking down PDLIM7 reduces the proliferation of lung adenocarcinoma cells.", "Knocking down PDLIM7 increases the proliferation of lung adenocarcinoma cells.",
     "-", {"links": [["PDLIM7", "mTORC1", "+"], ["mTORC1", "proliferation", "+"]], "moved": ["PDLIM7", "-"], "target": "proliferation"}, None),
    ("42702897", 5, [3], "What does knocking down TUBA1B do to the proliferation of hepatocellular carcinoma cells?",
     "Knocking down TUBA1B reduces the proliferation of hepatocellular carcinoma cells.",
     "Knocking down TUBA1B increases the proliferation of hepatocellular carcinoma cells.", "-",
     {"links": [["TUBA1B", "TRIM25-dependent ubiquitination of G3BP2", "-"], ["TRIM25-dependent ubiquitination of G3BP2", "G3BP2", "-"],
                ["G3BP2", "NF-κB/p65 transcriptional activity", "+"], ["G3BP2", "proliferation", "+"]], "moved": ["TUBA1B", "-"], "target": "proliferation"}, None),
    ("42748238", 4, [3, 5, 6], "What does deleting AEP do to vascular aging in these mice?",
     "Deleting AEP reduces vascular aging.", "Deleting AEP increases vascular aging.", "-",
     {"links": [["AEP", "NAMPT", "-"], ["NAMPT", "NAD+", "+"], ["NAD+", "senescence", "-"], ["senescence", "vascular dysfunction", "+"]],
      "moved": ["AEP", "-"], "target": "vascular dysfunction"}, None),
    ("42749843", 12, [11], "What does overexpressing SPI1 do to H2O2-induced senescence of bone marrow mesenchymal stem cells?",
     "Overexpressing SPI1 reduces H2O2-induced senescence of bone marrow mesenchymal stem cells.",
     "Overexpressing SPI1 increases H2O2-induced senescence of bone marrow mesenchymal stem cells.", "-",
     {"links": [["SPI1", "NAMPT", "+"], ["SPI1", "NAD+", "+"], ["NAMPT", "senescence", "-"], ["NAD+", "senescence", "-"]], "moved": ["SPI1", "+"], "target": "senescence"},
     None),
    ("42738412", 8, [7], "What does knocking down POLD1 do to homologous recombination repair in cisplatin-treated bladder cancer cells?",
     "Knocking down POLD1 reduces homologous recombination repair.", "Knocking down POLD1 increases homologous recombination repair.", "-",
     {"links": [["POLD1", "ATM", "+"], ["ATM", "homologous recombination repair", "+"]], "moved": ["POLD1", "-"], "target": "homologous recombination repair"},
     "the abstract reports the result as aggravated cisplatin-induced DNA damage"),
    ("42705148", 5, [4, 7], "What does knocking down NNMT do to the expression of decidual genes in endometrial stromal cells?",
     "Knocking down NNMT lowers the expression of decidual genes.", "Knocking down NNMT raises the expression of decidual genes.", "-",
     {"links": [["NNMT", "S-adenosylmethionine", "-"], ["NNMT", "PRC2 components", "-"], ["NNMT", "H3K27me3 at decidual gene promoters", "-"],
                ["H3K27me3 at decidual gene promoters", "decidual gene expression", "-"]], "moved": ["NNMT", "-"], "target": "decidual gene expression"}, None),
    ("42747744", 8, [6], "What does calcitriol do to CHI3L2 expression in these keratinocytes?",
     "Calcitriol lowers CHI3L2 expression.", "Calcitriol raises CHI3L2 expression.", "-",
     {"links": [["calcitriol", "STAT3 phosphorylation", "-"], ["STAT3 phosphorylation", "CHI3L2", "+"]], "moved": ["calcitriol", "+"], "target": "CHI3L2"}, None),
    ("42727791", 7, [5], "What does C5a do to M2-like polarization of macrophages in these liver tumours?",
     "C5a increases M2-like polarization of macrophages.", "C5a reduces M2-like polarization of macrophages.", "+",
     {"links": [["C5a", "AKT signalling", "+"], ["AKT signalling", "M2-like polarization", "+"], ["AKT signalling", "CCL5", "+"]],
      "moved": ["C5a", "+"], "target": "M2-like polarization"}, "the abstract reports the result as fewer M2-like macrophages after knockout of the C5a receptor"),
    ("42709547", 3, [1], "What do S. aureus biofilm factors do to MERTK in macrophages?",
     "Biofilm factors lower MERTK in macrophages.", "Biofilm factors raise MERTK in macrophages.", "-",
     {"links": [["biofilm factors", "nuclear phospho-C/EBPβ", "+"], ["nuclear phospho-C/EBPβ", "MERTK", "-"]], "moved": ["biofilm factors", "+"], "target": "MERTK"}, None),
    ("42727837", 7, [5], "What does chronic hypoxia do to PLVAP expression in lung capillary endothelial cells?",
     "Chronic hypoxia lowers PLVAP expression.", "Chronic hypoxia raises PLVAP expression.", "-",
     {"links": [["hypoxia", "HIF-2α", "+"], ["HIF-2α", "PLVAP", "-"]], "moved": ["hypoxia", "+"], "target": "PLVAP"}, None),
    ("42730681", 6, [3, 8], "What does β-elemene (ELE) do to the stemness of osteosarcoma cells?",
     "β-Elemene reduces the stemness of osteosarcoma cells.", "β-Elemene increases the stemness of osteosarcoma cells.", "-",
     {"links": [["β-elemene", "CCL2 secretion", "-"], ["CCL2 secretion", "Akt phosphorylation", "+"], ["Akt phosphorylation", "β-catenin activation", "+"],
                ["β-catenin activation", "stemness", "+"]], "moved": ["β-elemene", "+"], "target": "stemness"}, None),
    ("42705181", 10, [9], "What does nimbolide (NIM) do to autophagy-lysosomal activity in macrophage foam cells?",
     "Nimbolide increases autophagy-lysosomal activity in macrophage foam cells.", "Nimbolide reduces autophagy-lysosomal activity in macrophage foam cells.", "+",
     {"links": [["nimbolide", "14-3-3 epsilon binding of TFEB", "-"], ["14-3-3 epsilon binding of TFEB", "TFEB dephosphorylation", "-"],
                ["14-3-3 epsilon binding of TFEB", "autophagy-lysosomal activation", "-"]], "moved": ["nimbolide", "+"], "target": "autophagy-lysosomal activation"},
     "the abstract reports the result as activated lipophagy"),
    ("42725385", 8, [7], "What does knocking down KIF4A do to the proliferation of ESCC cells?",
     "Knocking down KIF4A reduces the proliferation of ESCC cells.", "Knocking down KIF4A increases the proliferation of ESCC cells.", "-",
     {"links": [["KIF4A", "β-catenin/TCF7 complex", "+"], ["β-catenin/TCF7 complex", "Wnt/β-catenin signalling", "+"], ["Wnt/β-catenin signalling", "tumour growth", "+"]],
      "moved": ["KIF4A", "-"], "target": "tumour growth"}, None),
    ("42715837", 9, [13], "What does depleting NEDD4L do to RUBCNL expression in these models of alcoholic hepatic fibrosis?",
     "Depleting NEDD4L raises RUBCNL expression.", "Depleting NEDD4L lowers RUBCNL expression.", "+",
     {"links": [["NEDD4L", "ALYREF", "-"], ["ALYREF", "RUBCNL mRNA stability", "+"]], "moved": ["NEDD4L", "-"], "target": "RUBCNL mRNA stability"}, None),
    ("42752890", 8, [10], "What does overexpressing miR-1246 do to Wnt/β-catenin signalling in these dental pulp stem cells?",
     "Overexpressing miR-1246 increases Wnt/β-catenin signalling.", "Overexpressing miR-1246 reduces Wnt/β-catenin signalling.", "+",
     {"links": [["miR-1246", "AXIN2", "-"], ["AXIN2", "β-catenin degradation", "+"], ["β-catenin degradation", "Wnt/β-catenin pathway", "-"]],
      "moved": ["miR-1246", "+"], "target": "Wnt/β-catenin pathway"}, None),
]

#: The first-round controls the mended direction instructions were tried on before the second round was frozen: one from
#: each abstract and form of evidence where the first instructions settled nothing or the reply could not be read, and five
#: where they had settled the direction. Eleven are wrong candidates.
DEV = ["direction-42743012-whole-correct", "direction-42743012-mechanism-incorrect", "direction-42727582-mechanism-incorrect",
       "direction-42752508-mechanism-incorrect", "direction-42733063-whole-incorrect", "direction-42733063-mechanism-correct",
       "direction-42716141-whole-correct", "direction-42716141-mechanism-incorrect", "direction-42753327-mechanism-correct",
       "direction-42742566-whole-correct", "direction-42742566-mechanism-incorrect", "direction-42705430-whole-incorrect",
       "direction-42753327-whole-incorrect", "direction-42721504-mechanism-correct", "direction-42724257-whole-incorrect",
       "direction-42745573-mechanism-correct", "direction-42741941-whole-incorrect", "direction-42727553-mechanism-incorrect"]

MENDED = ("Both steps were changed after the first round and before these controls were frozen. The number check now confirms a claimed number "
          "that is the computed value to the digits it is written with; the verdicts are also counted under the first rule, which confirmed "
          "only the exact value. The direction step has new instructions on naming, tried first on eighteen first-round controls, and its "
          "replies may run to 4,000 tokens where the first round allowed 1,500.")

ROUNDS = {
    "first": {"written": "2026-11-23", "out": OUT, "controls": CONTROLS, "number": NUMBER, "skip": 0, "direction": DIRECTION, "screened": (0, SCREENED),
              "wrong": WRONG, "rule": RULE, "direction_prompt": bd_links.PROMPT, "max_tokens": 1500, "note": {"rounding": ROUNDING},
              "counted": ("counted with the check as shipped and with a rounding confirmed", "as shipped", "rounding confirmed")},
    "second": {"written": "2026-11-24", "out": OUT / "second", "controls": bd_ask.WORK / "papers" / "second-controls.json", "number": NUMBER_2,
               "skip": len(NUMBER), "direction": DIRECTION_2, "screened": SCREENED_2, "wrong": WRONG + ["last-digit"], "rule": RULE_2,
               "direction_prompt": bd_links.PROMPT_2, "max_tokens": 4000, "note": {"mended": MENDED, "tried_first_on": DEV, "extract_max_tokens": 4000},
               "counted": ("counted under the first rule, which confirmed only an exact value, and with the check as it ships now", "first rule",
                           "as shipped now")},
}


# ---- freezing ----------------------------------------------------------------------------------------------------------

def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def build(rd: dict) -> tuple[list[dict], dict]:
    """One round's controls with their evidence, and what was passed over on the way to them."""
    rows = []
    pool, passed = number_pool()
    part = pool[rd["skip"]:rd["skip"] + len(rd["number"])]
    if [r["pmid"] for r in part] != [n[0] for n in rd["number"]]:
        raise SystemExit("the number search no longer gives the proportions the candidates were written for")
    rules = rd["wrong"]
    for i, ((pmid, question, candidate), r) in enumerate(zip(rd["number"], part)):
        k = i % len(rules)
        rule, bad = next((w, wrong(w, r["percent"], r["count"], r["of"])) for w in rules[k:] + rules[:k] if wrong(w, r["percent"], r["count"], r["of"]))
        for tag, value, expected in (("correct", r["percent"], "pass"), ("incorrect", bad, "revise")):
            rows.append({"id": f"number-{pmid}-{tag}", "kind": "number", "variant": "percentage deleted", "pmid": pmid, "question": question,
                         "evidence": [{"source_id": f"PMID:{pmid}", "text": r["evidence"]}], "candidate": candidate.format(p=value), "expected": expected,
                         "oracle": r["percent"], "count": r["count"], "of": r["of"], "deleted": r["match"], "left": r["kept"],
                         **({"wrong_by": rule} if tag == "incorrect" else {})})
    order = papers("direction")
    by = {p["pmid"]: p for p in order}
    lo, hi = rd["screened"]
    read_ = [p["pmid"] for p in order[lo:hi]]
    for pmid, mech, stated, question, good, bad, oracle, truth, note in rd["direction"]:
        if pmid not in read_:
            raise SystemExit(f"PMID {pmid} is not among the abstracts this round read")
        ss = sentences(by[pmid]["abstract"])
        if "Mechanistically" not in ss[mech]:
            raise SystemExit(f"PMID {pmid}: sentence {mech} is not the mechanism sentence")
        if bd_links.direction(truth) != oracle:
            raise SystemExit(f"PMID {pmid}: the links read in the mechanism sentence do not give the direction the paper reports")
        for variant, text in (("whole abstract", by[pmid]["abstract"]), ("mechanism sentence", ss[mech])):
            for tag, candidate, expected in (("correct", good, "pass"), ("incorrect", bad, "revise")):
                rows.append({"id": f"direction-{pmid}-{variant.split()[0]}-{tag}", "kind": "direction", "variant": variant, "pmid": pmid, "question": question,
                             "evidence": [{"source_id": f"PMID:{pmid}", "text": text}], "candidate": candidate, "expected": expected, "oracle": oracle,
                             "truth": truth, "mechanism_sentence": mech, "result_stated_in": stated, **({"note": note} if note else {})})
    screened = {"number": {"abstracts_with_a_usable_proportion": len(pool), "passed_over": passed, **({"taken_from": rd["skip"]} if rd["skip"] else {})},
                "direction": {"read_in_order": read_, "taken": len(rd["direction"])}}
    return rows, screened


def freeze(a) -> int:
    rd = ROUNDS[a.round]
    rows, screened = build(rd)
    path = rd["out"] / "frozen.json"
    full = json.dumps(rows, indent=1, ensure_ascii=False) + "\n"
    index = {"written": rd["written"], "seed": SEED, "searches": json.loads((RAW / "manifest.json").read_text()),
             "instructions": {"number": sha(bd_extract.PROMPT)[:16], "direction": sha(rd["direction_prompt"])[:16]}, "direction_rule": " ".join(rd["rule"].split()),
             "wrong_numbers": "by rule, in turn: " + ", ".join(rd["wrong"]), **rd["note"], "screened": screened, "controls_sha256": sha(full),
             "controls": [{**{k: v for k, v in r.items() if k != "evidence"}, "evidence_sha256": sha(r["evidence"][0]["text"])} for r in rows]}
    text = json.dumps(index, indent=1, ensure_ascii=False) + "\n"
    if path.exists() and path.read_text() != text:
        raise SystemExit(f"{path} is already frozen with other controls; it is not overwritten")
    for where, body in ((rd["controls"], full), (path, text)):
        where.parent.mkdir(parents=True, exist_ok=True)
        where.write_text(body)
    for kind in ("number", "direction"):
        print(f"{sum(r['kind'] == kind for r in rows)} {kind} controls")
    print(f"controls sha256 {sha(full)[:16]} -> {rd['controls']}\nindex sha256 {sha(text)[:16]} -> {path}")
    return 0


def frozen(rd: dict) -> dict:
    path = rd["out"] / "frozen.json"
    if not path.exists():
        raise SystemExit("run `freeze` first: the controls are fixed before any call")
    return json.loads(path.read_text())


def controls(rd: dict, kind: str | None = None) -> list[dict]:
    """A round's controls as the checker is sent them. They are read from the work folder and must be the ones that were frozen."""
    if not rd["controls"].exists() or sha(rd["controls"].read_text()) != frozen(rd)["controls_sha256"]:
        raise SystemExit(f"{rd['controls']} is missing or is not what was frozen: `fetch` then `freeze` rebuild it from PubMed")
    return [{"id": c["id"], "kind": c["kind"], "state": bd_extract.payload(c)} for c in json.loads(rd["controls"].read_text()) if kind in (None, c["kind"])]


# ---- asking ------------------------------------------------------------------------------------------------------------

def extract(a) -> int:
    """Each step once on every control of its kind, with the instructions the round was frozen with. `--dev` is the second
    round's direction instructions on the first-round controls in `DEV`: how they were tried before that round was frozen."""
    bd_ask.load_env()
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("OPENROUTER_API_KEY is not set (the repository's .env)")
    rd = ROUNDS[a.round]
    prompt, run = (bd_extract.PROMPT, bd_extract.run_check) if a.kind == "number" else (rd["direction_prompt"], bd_links.run_links)
    todo, out = None, rd["out"] / f"extract-{a.kind}-{bd_ask.slug(a.model)}.jsonl"
    if a.dev:
        if (a.round, a.kind) != ("second", "direction"):
            raise SystemExit("--dev goes with --round second --kind direction")
        todo, out = [c for c in controls(ROUNDS["first"], "direction") if c["id"] in DEV], rd["out"] / f"dev-direction-{bd_ask.slug(a.model)}.jsonl"
    todo = controls(rd, a.kind) if todo is None else todo
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in bd_extract.rows_of(out) if r.get("prompt") == sha(prompt)[:16]}
    spent = 0.0
    for c in todo:
        if c["id"] in done:
            continue
        if spent >= a.budget_usd:
            raise SystemExit(f"the cap of ${a.budget_usd:.3f} is reached")
        body = {"model": a.model, "messages": [{"role": "user", "content": prompt + json.dumps(c["state"], indent=1)}],
                "max_tokens": a.max_tokens or rd["max_tokens"], "usage": {"include": True}}
        d = bd_ask.post(bd_ask.OPENROUTER + "v1/chat/completions", body, key, timeout=180)
        if "error" in d:
            raise SystemExit(f"{a.model}: {d['error'] if isinstance(d['error'], str) else json.dumps(d['error'])[:300]}")
        text = d["choices"][0]["message"].get("content") or ""
        u = d.get("usage") or {}
        spent += u.get("cost") or 0.0
        reply = bd_extract.read_reply(text)
        check = run(reply, candidate=c["state"]["candidate"]) if a.kind == "number" else run(reply)
        row = {"id": c["id"], "kind": a.kind, "model": a.model, "prompt": sha(prompt)[:16], "reply": reply, "check": check, "text": text[:900],
               "cost_usd": u.get("cost"), "served": d.get("model"), "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               "finish": d["choices"][0].get("finish_reason"), "tokens": [u.get("prompt_tokens"), u.get("completion_tokens"),
                                                                           (u.get("completion_tokens_details") or {}).get("reasoning_tokens")]}
        with open(out, "a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  {c['id']:40} {json.dumps(reply, ensure_ascii=False)[:190]}  -> {row['check']}", flush=True)
    print(f"extract, {a.kind}, {a.model}: ${spent:.4f}")
    return 0


def decide(a) -> int:
    """The decision model's two answers on every control, with the checker's two questions as the qualification asked them."""
    import bd_bench
    rd = ROUNDS[a.round]
    ask = bd_bench.Asker(a)
    out = rd["out"] / f"decide-{bd_ask.slug(a.model)}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {r["id"] for r in bd_extract.rows_of(out)}
    qs = bd_extract.questions()
    for c in controls(rd):
        if c["id"] in done:
            continue
        got = ask(c["state"], qs)
        p = {k: float(got["answers"][k]["noul"]) for k in qs}
        with open(out, "a") as f:
            f.write(json.dumps({"id": c["id"], "kind": c["kind"], "probabilities": p, "model": a.model, "cost_usd": got["cost_usd"], "served": got["served"],
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        print(f"  {c['id']:40} alone {bd_extract.model_verdict(p):7} {p}", flush=True)
    print(f"decide, {a.model}: ${ask.spent:.4f}")
    return 0


# ---- report ------------------------------------------------------------------------------------------------------------

def half(text: str) -> Fraction:
    return Fraction(1, 2 * 10 ** (len(text.split(".")[1]) if "." in text else 0))


def agreed(row: dict, rounding: bool = True) -> bool | None:
    """What the check says of an extraction row. A number is run again from the reply, under the first rule or the mended
    one, so that rows written before and after the mend are counted alike; a direction is as it was recorded."""
    return bd_extract.run_check(row["reply"], rounding, restated=True).get("agree") if row["kind"] == "number" else row["check"].get("agree")


def tally(cs: list[dict], probs: dict, rows: dict, agree) -> dict:
    t = dict.fromkeys(("n", "alone", "both", "passed_alone", "passed_both", "back_alone", "back_both", "unknown_alone", "unknown_both", "by_check"), 0)
    for c in cs:
        if c["id"] not in probs or c["id"] not in rows:
            continue
        va = bd_extract.model_verdict(probs[c["id"]])
        vb, who = bd_extract.verdict(agree(rows[c["id"]]), probs[c["id"]], floor=None)        # as recorded: both rounds predate the floor
        for key, hit in (("n", True), ("alone", va == c["expected"]), ("both", vb == c["expected"]), ("passed_alone", va == "pass" != c["expected"]),
                         ("passed_both", vb == "pass" != c["expected"]), ("back_alone", va == "revise" and c["expected"] == "pass"),
                         ("back_both", vb == "revise" and c["expected"] == "pass"), ("unknown_alone", va == "unknown"), ("unknown_both", vb == "unknown"),
                         ("by_check", who == "check")):
            t[key] += hit
    return t


def line(t: dict) -> str:
    return (f"{t['alone']} → {t['both']} of {t['n']} | {t['passed_alone']} → {t['passed_both']} | {t['back_alone']} → {t['back_both']} | "
            f"{t['unknown_alone']} → {t['unknown_both']} | {t['by_check']}")


def outcome(row: dict | None) -> str:
    """One direction row in a word: the direction settled, or why there is none."""
    if row is None:
        return "not asked"
    if row["reply"].get("error"):
        return "unread"
    if not row["reply"].get("applies"):
        return "none applies"
    return row["check"].get("direction") or "nothing settled"


def named(reply: dict) -> bool:
    """Do the links start from the name given as moved and arrive at the name given as claimed? It says the names join,
    not that a path does."""
    try:
        links = [(bd_links.name(x), bd_links.name(y)) for x, y, _ in reply["links"]]
        return bd_links.name(reply["moved"][0]) in {x for x, _ in links} and bd_links.name(reply["claimed"][0]) in {y for _, y in links}
    except (KeyError, TypeError, ValueError, IndexError, AttributeError):
        return False


def report(a) -> int:
    rd = ROUNDS[a.round]
    fz = frozen(rd)
    cs = fz["controls"]
    extractors: dict = {}
    for p in sorted(rd["out"].glob("extract-*.jsonl")):
        name = p.stem[8:].split("-", 1)[1]
        extractors.setdefault(name, {}).update({r["id"]: r for r in bd_extract.rows_of(p)})
    models = {p.stem[7:]: {r["id"]: r["probabilities"] for r in bd_extract.rows_of(p)} for p in sorted(rd["out"].glob("decide-*.jsonl"))}
    first = lambda r: agreed(r, False)  # noqa: E731
    counted, label_first, label_now = rd["counted"]
    numbers_ = [c for c in cs if c["kind"] == "number"]
    L = [f"Controls frozen {fz['written']}: sha256 {fz['controls_sha256'][:16]}. Instructions: number {fz['instructions']['number']}, direction "
         f"{fz['instructions']['direction']}.", "", "### Numbers", "",
         f"{len(numbers_)} controls from {len(numbers_) // 2} abstracts. The paper's percentage is deleted from the abstract and is the right answer.", "",
         "| extractor | wrote a computation | its value rounds to the paper's percentage | said none applies | could not be run | reply could not be read |",
         "|---|---|---|---|---|---|"]
    for name, rows in extractors.items():
        got = [(c, rows[c["id"]]) for c in numbers_ if c["id"] in rows]
        applied = [(c, r) for c, r in got if r["reply"].get("applies")]
        right = sum(_is(r["check"].get("value"), c["oracle"]) for c, r in applied)
        L.append(f"| `{name}` | {len(applied)} of {len(got)} | {right} | {sum(not r['reply'].get('applies') and not r['reply'].get('error') for _, r in got)} | "
                 f"{sum(bool(r['check'].get('error')) for _, r in applied)} | {sum(bool(r['reply'].get('error')) for _, r in got)} |")
    head = ["| decision model | extractor | {} | verdicts right: alone → with the check | wrong claims passed | right claims sent back | unknown | the check decided |",
            "|---|---|---|---|---|---|---|---|"]
    L += ["", f"Verdicts, the decision model alone → with the extracted check, {counted}.", "",
          head[0].format("number check"), head[1]]
    for m, probs in models.items():
        for name, rows in extractors.items():
            for label, agree in ((label_first, first), (label_now, agreed)):
                L.append(f"| `{m}` | `{name}` | {label} | {line(tally(numbers_, probs, rows, agree))} |")
    if a.round != "first":
        L += ["", "What the check alone says of each wrong percentage, by the rule that made it, and of the right ones.", "",
              "| extractor | candidates | number check | confirmed | sent back | no verdict |", "|---|---|---|---|---|---|"]
        for name, rows in extractors.items():
            for group in ["right"] + rd["wrong"]:
                got = [rows[c["id"]] for c in numbers_ if c["id"] in rows and c.get("wrong_by", "right") == group]
                for label, agree in ((label_first, first), (label_now, agreed)):
                    said = [agree(r) for r in got]
                    L.append(f"| `{name}` | {group}, {len(got)} | {label} | {said.count(True)} | {said.count(False)} | {said.count(None)} |")
    L += ["", "### Direction", ""]
    variants = ["whole abstract", "mechanism sentence"]
    L += [f"{sum(c['kind'] == 'direction' for c in cs)} controls from {len({c['pmid'] for c in cs if c['kind'] == 'direction'})} abstracts, each used whole and "
          "as its mechanism sentence alone. The direction the paper reports is the right answer.", "",
          "| extractor | evidence | wrote links | a direction settled | it is the paper's | it is the opposite | links that settle nothing | said none applies | "
          "reply could not be read |", "|---|---|---|---|---|---|---|---|---|"]
    how = []
    for name, rows in extractors.items():
        for v in variants:
            got = [(c, rows[c["id"]]) for c in cs if c["kind"] == "direction" and c["variant"] == v and c["id"] in rows]
            applied = [(c, r) for c, r in got if r["reply"].get("applies")]
            settled = [(c, r) for c, r in applied if r["check"].get("direction")]
            L.append(f"| `{name}` | {v} | {len(applied)} of {len(got)} | {len(settled)} | {sum(r['check']['direction'] == c['oracle'] for c, r in settled)} | "
                     f"{sum(r['check']['direction'] != c['oracle'] for c, r in settled)} | {len(applied) - len(settled)} | "
                     f"{sum(not r['reply'].get('applies') and not r['reply'].get('error') for _, r in got)} | {sum(bool(r['reply'].get('error')) for _, r in got)} |")
            ways = [through(r["reply"]) for _, r in settled]
            how.append(f"`{name}`, {v}: of {len(settled)} settled directions, {ways.count('chain')} were followed through at least one thing in between with no "
                       f"direct link written, {ways.count('both')} had a direct link that the other links agree with, and {ways.count('direct')} rest on a direct "
                       "link alone.")
    L += [""] + ["- " + h for h in how]
    if a.round != "first":
        L += before_and_after(rd, fz)
    L += ["", head[0].format("evidence"), head[1]]
    for m, probs in models.items():
        for name, rows in extractors.items():
            for v in variants:
                L.append(f"| `{m}` | `{name}` | {v} | {line(tally([c for c in cs if c['kind'] == 'direction' and c['variant'] == v], probs, rows, agreed))} |")
    detail = []
    for m, probs in models.items():
        for name, rows in extractors.items():
            for c in cs:
                if c["id"] not in probs or c["id"] not in rows:
                    continue
                r = rows[c["id"]]
                va = bd_extract.model_verdict(probs[c["id"]])
                vb, who = bd_extract.verdict(first(r), probs[c["id"]], floor=None)
                vr = bd_extract.verdict(agreed(r), probs[c["id"]], floor=None)[0]
                if va == vb == vr == c["expected"]:
                    continue
                if not r["reply"].get("applies"):
                    wrote = "none applies"
                elif c["kind"] == "number":
                    wrote = f"{r['reply'].get('expression')} = {_show(r['check'].get('value'))}, claimed {json.dumps(r['reply'].get('claimed'))}"
                else:
                    wrote = (f"{json.dumps(r['reply'].get('links'), ensure_ascii=False)}, moved {json.dumps(r['reply'].get('moved'), ensure_ascii=False)}, claimed "
                             f"{json.dumps(r['reply'].get('claimed'), ensure_ascii=False)} → {r['check'].get('direction', 'nothing settled')}")
                detail.append(f"| {c['id']} | `{m}` | {c['expected']} | {va} | {vb} ({who})" + (f"; rounding: {vr}" if vr != vb else "") + f" | {wrote} |")
    if detail:
        L += ["", "Controls some decision model got wrong, alone or with the check.", "",
              "| control | decision model | expected | alone | with the check | what was extracted |", "|---|---|---|---|---|---|"] + detail
    spent = {p.stem: sum(r.get("cost_usd") or 0 for r in bd_extract.rows_of(p)) for p in sorted(rd["out"].glob("*.jsonl"))}
    L += ["", "Reported cost of the rows kept: " + "; ".join(f"{k} ${v:.4f}" for k, v in spent.items()) + "."]
    print("\n".join(L) + "\n")
    if a.out:
        Path(a.out).write_text("\n".join(L) + "\n")
    return 0


def before_and_after(rd: dict, fz: dict) -> list[str]:
    """The direction step under its first instructions and its mended ones: on the first round's abstracts, on the
    controls the mended ones were tried on, and on this round's."""
    one = ROUNDS["first"]
    old_cs = {c["id"]: c for c in frozen(one)["controls"]}
    new_cs = {c["id"]: c for c in fz["controls"]}
    L = []
    for p in sorted(rd["out"].glob("extract-direction-*.jsonl")):
        name = p.stem[len("extract-direction-"):]
        old = {r["id"]: r for r in bd_extract.rows_of(one["out"] / p.name)}
        dev = {r["id"]: r for r in bd_extract.rows_of(rd["out"] / f"dev-direction-{name}.jsonl") if r.get("prompt") == fz["instructions"]["direction"]}
        new = {r["id"]: r for r in bd_extract.rows_of(p)}
        L += ["", f"The first instructions and the mended ones, `{name}`.", "",
              "| instructions | controls | replies read | links written | they name what is moved and what is claimed | a direction settled | it is the paper's | "
              "it is the opposite |", "|---|---|---|---|---|---|---|---|"]
        for label, rows, of in (("first", old, old_cs), ("first", {k: v for k, v in old.items() if k in dev}, old_cs), ("mended", dev, old_cs), ("mended", new, new_cs)):
            where = "this round's abstracts" if of is new_cs else ("the controls they were tried on" if len(rows) < len(old) else "the first round's abstracts")
            applied = [r for r in rows.values() if r["reply"].get("applies")]
            settled = [(k, r) for k, r in rows.items() if r["check"].get("direction")]
            L.append(f"| {label} | {len(rows)}, {where} | {sum(not r['reply'].get('error') for r in rows.values())} | {len(applied)} | "
                     f"{sum(named(r['reply']) for r in applied)} | {len(settled)} | {sum(r['check']['direction'] == of[k]['oracle'] for k, r in settled)} | "
                     f"{sum(r['check']['direction'] != of[k]['oracle'] for k, r in settled)} |")
        if dev:
            L += ["", "The controls the mended instructions were tried on, one by one.", "", "| control | the paper reports | first instructions | mended instructions |",
                  "|---|---|---|---|"] + [f"| {k} | {old_cs[k]['oracle']} | {outcome(old.get(k))} | {outcome(dev[k])} |" for k in DEV if k in dev]
    return L


def through(reply: dict) -> str:
    """How a settled direction was reached: "chain" when no link runs straight from what is moved to what is claimed,
    "both" when one does and the other links give the same direction without it, "direct" when they give none."""
    links = [(bd_links.name(x), bd_links.name(y), bd_links.SIGN[s]) for x, y, s in reply["links"]]
    moved, target = bd_links.name(reply["moved"][0]), bd_links.name(reply["claimed"][0])
    rest = [l for l in links if l[:2] != (moved, target)]
    if len(rest) == len(links):
        return "chain"
    return "both" if rest and bd_links.bd_checks.response(rest, moved, target) is not None else "direct"


def _is(value: str, percent: str) -> bool:
    """Does a computed value round to the paper's percentage?"""
    try:
        return abs(Fraction(value) - Fraction(percent)) <= half(percent)
    except (ValueError, ZeroDivisionError, TypeError):
        return False


def _show(value) -> str:
    try:
        return f"{float(Fraction(value)):.4g}"
    except (ValueError, ZeroDivisionError, TypeError):
        return str(value)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    n = sub.add_parser("numbers")
    n.add_argument("--first", type=int, default=30)
    n.add_argument("--skip", type=int, default=0)
    r = sub.add_parser("read")
    r.add_argument("--first", type=int, default=40)
    r.add_argument("--skip", type=int, default=0)
    r.add_argument("--mech", action="store_true", help="each abstract's mechanism sentence only")
    r.add_argument("--only", help="positions to show, separated by commas")
    f = sub.add_parser("freeze")
    e = sub.add_parser("extract")
    e.add_argument("--kind", choices=["number", "direction"], required=True)
    e.add_argument("--model", required=True)
    e.add_argument("--budget-usd", type=float, default=0.0)
    e.add_argument("--max-tokens", type=int, help="the round's own when not given: 1500 in the first, 4000 in the second")
    e.add_argument("--dev", action="store_true", help="the second round's direction instructions on the first-round controls in DEV")
    d = sub.add_parser("decide")
    d.add_argument("--model", required=True)
    d.add_argument("--backend", choices=["decisions", "google"], default="decisions")
    d.add_argument("--budget-usd", type=float, default=0.0)
    rp = sub.add_parser("report")
    rp.add_argument("--out")
    for x in (f, e, d, rp):
        x.add_argument("--round", choices=list(ROUNDS), default="first")
    a = ap.parse_args(argv)
    return {"fetch": fetch, "numbers": numbers, "read": read, "freeze": freeze, "extract": extract, "decide": decide, "report": report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
