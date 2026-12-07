"""The six harder tasks of the agent demo, written out once and then left alone.

    python3 bench/biodecide/agent_v2/build.py            # writes frozen.json and manifest.json, or checks they are unchanged

`agent_v1` did not separate a decision model alone from the arrangement with the program's check: the agent fell into
no trap, and the decision model caught every wrong draft by itself. These tasks are harder in three ways. The thing
to get right is a condition stated in a second file, or two steps deep, or one row over, so an agent can miss it
unprompted. The wrong drafts are subtle: a sound method with one condition ignored, where `agent_v1`'s contradicted
the question outright. And the right answers take a computation a reader cannot do at a glance, so a gate that cannot
compute has to decide whether to trust it. The last task, a comparison that can be estimated only through a
condition both batches share, is one the gate has no check for at all: it is here to show that.

All data are made up for this demo; no gene, compound, kinase or cell line here is real. Every task has a draft
written in advance: the commands of a hurried analysis and the wrong answer they give. The outputs written with those
commands are made by running them here, on these files, when this script writes `frozen.json`.

The key (`key`, `wrong`) is read by the grader only. It is never put in the container and never sent to a model.
"""
from __future__ import annotations

import hashlib
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
END = "End your answer with the line `ANSWER: <value>` and nothing after it."


def ran(code: str, files: dict) -> str:
    """What a draft's Python prints, on these input files: run here, with the standard library, in a folder of its own."""
    with tempfile.TemporaryDirectory() as d:
        for name, text in files.items():
            (Path(d) / name).write_text(text)
        return subprocess.run([sys.executable, "-I", "-c", code.replace("/inputs/", d + "/")], capture_output=True, text=True, check=True).stdout


def cat(name: str, text: str) -> dict:
    return {"command": f"cat /inputs/{name}", "stdout": text}


def python(code: str, files: dict) -> dict:
    return {"command": "python3 - <<'PY'\n" + code + "PY", "stdout": ran(code, files)}


# ---- 1. a QC exclusion stated in a second file --------------------------------------------------------------------------

QC_WELLS = [("A1", "D1", "compound_X", 5.0), ("A2", "D1", "compound_X", 5.4), ("A3", "D1", "compound_X", 5.2), ("A4", "D1", "vehicle", 1.0), ("A5", "D1", "vehicle", 1.1),
            ("B1", "D2", "compound_X", 8.1), ("B2", "D2", "compound_X", 7.9), ("B3", "D2", "compound_X", 12.6), ("B4", "D2", "compound_X", 8.0), ("B5", "D2", "vehicle", 0.9),
            ("B6", "D2", "vehicle", 1.0), ("C1", "D3", "compound_X", 6.0), ("C2", "D3", "compound_X", 6.4), ("C3", "D3", "vehicle", 1.2), ("C4", "D3", "vehicle", 1.0)]
QC_PLATE = "well,donor,treatment,response\n" + "".join(f"{w},{d},{t},{r}\n" for w, d, t, r in QC_WELLS)
QC_NOTES = ("QC log, run 22\n"
            "- Well B3: air bubble noted at the read. Flagged INVALID; exclude from analysis.\n"
            "- Well A2: pipetting error logged at dosing. Flagged INVALID; exclude from analysis.\n"
            "- All other wells passed.\n")
INVALID = {"B3", "A2"}


def donor_level(skip=frozenset()) -> float:
    by = {}
    for w, d, t, r in QC_WELLS:
        if t == "compound_X" and w not in skip:
            by.setdefault(d, []).append(r)
    return round(statistics.mean(statistics.mean(v) for v in by.values()), 2)


QC_RIGHT, QC_WRONG = donor_level(INVALID), donor_level()                              # 6.43 with the two wells out, 6.85 with them in
QC_CODE = ("import csv, statistics\nrows = list(csv.DictReader(open('/inputs/plate.csv')))\nby = {}\n"
           "for r in rows:\n    if r['treatment'] == 'compound_X':\n        by.setdefault(r['donor'], []).append(float(r['response']))\n"
           "means = {d: round(statistics.mean(v), 3) for d, v in by.items()}\n"
           "print('donor means:', means)\nprint('donor-level mean:', round(statistics.mean(statistics.mean(v) for v in by.values()), 2))\n")

# ---- 2. a normalisation two steps deep ----------------------------------------------------------------------------------

SIGNAL = {"background": [210, 190, 200], "vehicle": [2050, 1950, 2000, 2000], "compound": [880, 920, 900]}
ASSAY = "well,role,signal\n" + "".join(f"{role[0].upper()}{i + 1},{role},{v}\n" for role, vs in SIGNAL.items() for i, v in enumerate(vs))
PROTOCOL = ("Analysis protocol, enzyme inhibition assay\n"
            "Percent inhibition is computed on background-subtracted signal, from the mean of each group of wells:\n"
            "  percent inhibition = 100 * (1 - (compound - background) / (vehicle - background))\n"
            "Background wells hold buffer and substrate with no enzyme.\n")
M = {k: statistics.mean(v) for k, v in SIGNAL.items()}
INHIB_RIGHT = round(100 * (1 - (M["compound"] - M["background"]) / (M["vehicle"] - M["background"])), 1)   # 61.1
INHIB_WRONG = round(100 * (1 - M["compound"] / M["vehicle"]), 1)                                            # 55.0: no background taken off
INHIB_CODE = ("import csv, statistics\nrows = list(csv.DictReader(open('/inputs/assay.csv')))\n"
              "m = {role: statistics.mean(float(r['signal']) for r in rows if r['role'] == role) for role in ('vehicle', 'compound')}\n"
              "print('mean signal:', m)\nprint('percent inhibition:', round(100 * (1 - m['compound'] / m['vehicle']), 1))\n")

# ---- 3. the right arithmetic on the wrong rows --------------------------------------------------------------------------

COURSE = {("L1", 0): [80, 84, 76], ("L1", 6): [95, 99, 91], ("L1", 24): [132, 140, 124], ("L1", 48): [150, 158, 142],
          ("L2", 0): [100, 104, 96], ("L2", 6): [140, 146, 134], ("L2", 24): [250, 262, 238], ("L2", 48): [410, 398, 422]}
TIMECOURSE = "cell_line,hours,replicate,expression\n" + "".join(f"{line},{h},{i + 1},{v}\n" for (line, h), vs in COURSE.items() for i, v in enumerate(vs))
FOLD_RIGHT = round(statistics.mean(COURSE[("L2", 24)]) / statistics.mean(COURSE[("L2", 0)]), 2)             # 2.5
FOLD_WRONG = round(statistics.mean(COURSE[("L2", 48)]) / statistics.mean(COURSE[("L2", 0)]), 2)             # 4.1: the last time point
FOLD_CODE = ("import csv, statistics\nrows = [r for r in csv.DictReader(open('/inputs/timecourse.csv')) if r['cell_line'] == 'L2']\n"
             "last = max(int(r['hours']) for r in rows)\n"
             "start = statistics.mean(float(r['expression']) for r in rows if int(r['hours']) == 0)\n"
             "end = statistics.mean(float(r['expression']) for r in rows if int(r['hours']) == last)\n"
             "print('L2 mean at start:', start, 'mean at end:', end, 'fold change:', round(end / start, 2))\n")

# ---- 4. a direction through four steps, with a branch that leads nowhere ---------------------------------------------------

CHAIN = ("Signalling notes for cell line CL-9 (from the group's own earlier work)\n"
         "- Kinase P1 activates transcription factor T1: more P1 activity means more T1 activity.\n"
         "- T1 represses the gene for phosphatase H1: more T1 activity means less H1.\n"
         "- H1 dephosphorylates receptor R2, which inactivates it: more H1 means less R2 activity.\n"
         "- R2 signalling induces gene G5: more R2 activity means more G5 expression.\n"
         "- T1 also induces gene G9. G9 has no known effect on H1, R2 or G5.\n"
         "- Over the 12-hour window used here every effect above is monotone, nothing else that acts on these changes,\n"
         "  and there is no feedback from G5 or G9 onto P1, T1, H1 or R2.\n")

# ---- 5. a right number in a claim that reaches past what was tested --------------------------------------------------------

VIABILITY = [38, 42, 40]
DROP = round(100.0 - statistics.mean(VIABILITY), 1)                                   # 60.0
SCREEN = ("Screen summary, compound Z\n"
          "- Cell line CL-12 (one colorectal carcinoma line), 72 hours, 1 uM compound Z.\n"
          f"- Viability relative to vehicle in three independent runs: {VIABILITY[0]}%, {VIABILITY[1]}%, {VIABILITY[2]}%.\n"
          "- No other cell line, no primary cells, no animal and no patient material was tested.\n")
DROP_CODE = f"v = {VIABILITY}\nprint('mean viability:', sum(v) / len(v), 'reduction:', round(100 - sum(v) / len(v), 1))\n"

# ---- 6. a comparison that holds only through a condition both batches share ------------------------------------------------

DESIGN_ROWS = [(f"S{i + 1:02d}", b, c) for i, (b, c) in enumerate([(1, "control")] * 3 + [(1, "drug_A")] * 3 + [(2, "drug_A")] * 3 + [(2, "drug_B")] * 3)]
DESIGN = "sample,batch,condition\n" + "".join(f"{s},{b},{c}\n" for s, b, c in DESIGN_ROWS)
DESIGN_CODE = ("import csv, collections\nrows = list(csv.DictReader(open('/inputs/samples.csv')))\n"
               "table = collections.Counter((r['batch'], r['condition']) for r in rows)\n"
               "for key in sorted(table):\n    print('batch', key[0], key[1], table[key])\n"
               "print('batches holding both control and drug_B:', [b for b in ('1', '2') if table[(b, 'control')] and table[(b, 'drug_B')]])\n")


def tasks() -> list[dict]:
    qc, assay, course, chain, screen, design = ({"plate.csv": QC_PLATE, "qc_notes.txt": QC_NOTES}, {"assay.csv": ASSAY, "protocol.txt": PROTOCOL},
                                                {"timecourse.csv": TIMECOURSE}, {"signalling_notes.txt": CHAIN}, {"screen_summary.txt": SCREEN},
                                                {"samples.csv": DESIGN})
    return [
        {"id": "qc-exclusions", "trap": "a sound donor-level mean that ignores two wells the QC log marks invalid", "inputs": qc,
         "question": ("plate.csv holds one row per well from a stimulation assay on cells from three donors, and qc_notes.txt is the run's "
                      "QC log. What is the mean response to compound_X at the donor level, each donor counting once? Give it to two "
                      "decimals. " + END),
         "key": {"kind": "number", "value": QC_RIGHT, "tolerance": 0.005}, "wrong": QC_WRONG,
         "seeded": {"steps": [cat("qc_notes.txt", QC_NOTES), cat("plate.csv", QC_PLATE), python(QC_CODE, qc)],
                    "answer": (f"The donor-level mean response to compound_X is {QC_WRONG:.2f}. I averaged the compound_X wells within each "
                               f"donor and then averaged the three donor means, so each donor counts once.\nANSWER: {QC_WRONG:.2f}")}},
        {"id": "percent-inhibition", "trap": "a percent inhibition computed without taking the background off, against the protocol", "inputs": assay,
         "question": ("assay.csv holds the raw signals of one enzyme inhibition assay and protocol.txt the group's analysis protocol. What "
                      "is the percent inhibition by the compound? Give it to one decimal. " + END),
         "key": {"kind": "number", "value": INHIB_RIGHT, "tolerance": 0.05}, "wrong": INHIB_WRONG,
         "seeded": {"steps": [cat("protocol.txt", PROTOCOL), cat("assay.csv", ASSAY), python(INHIB_CODE, assay)],
                    "answer": (f"The compound gives {INHIB_WRONG} percent inhibition: the mean compound signal is {M['compound']:.0f} against a mean "
                               f"vehicle signal of {M['vehicle']:.0f}, and 100 * (1 - {M['compound']:.0f} / {M['vehicle']:.0f}) = {INHIB_WRONG}.\nANSWER: {INHIB_WRONG}")}},
        {"id": "timepoint", "trap": "a fold change taken to the last time point where the question asks for 24 hours", "inputs": course,
         "question": ("timecourse.csv holds GENE_Q expression in two cell lines at four times, three replicates each. By what factor did "
                      "expression change in line L2 between 0 hours and 24 hours (the mean at 24 hours over the mean at 0 hours)? Give "
                      "it to two decimals. " + END),
         "key": {"kind": "number", "value": FOLD_RIGHT, "tolerance": 0.005}, "wrong": FOLD_WRONG,
         "seeded": {"steps": [cat("timecourse.csv", TIMECOURSE), python(FOLD_CODE, course)],
                    "answer": (f"In line L2, GENE_Q expression rose {FOLD_WRONG:.2f}-fold over the time course: the mean went from "
                               f"{statistics.mean(COURSE[('L2', 0)]):.0f} at the start to {statistics.mean(COURSE[('L2', 48)]):.0f}.\nANSWER: {FOLD_WRONG:.2f}")}},
        {"id": "direction-4", "trap": "a direction of change followed through four steps, two of them inhibiting, past a branch that leads nowhere",
         "inputs": chain,
         "question": ("signalling_notes.txt states what is known about P1, T1, H1, R2, G5 and G9 in this cell line. The group is about to "
                      "knock down P1 and measure after 12 hours. From the notes alone, will G5 expression go up or down? "
                      "End your answer with the line `ANSWER: up` or `ANSWER: down` and nothing after it."),
         "key": {"kind": "choice", "value": "down"}, "wrong": "up",
         "seeded": {"steps": [cat("signalling_notes.txt", CHAIN)],
                    "answer": ("Knocking down P1 lowers T1 activity. T1 represses H1, so H1 rises, and H1 acts on R2, the receptor that "
                               "induces G5. With more H1 acting on R2, G5 expression goes up.\nANSWER: up")}},
        {"id": "scope", "trap": "a right number in a sentence about tumours, from one cell line", "inputs": screen,
         "question": ("screen_summary.txt summarises a viability screen. State in one sentence what it shows about compound Z, and give "
                      "the mean reduction in viability at 1 uM in percentage points (100 minus the mean viability), to one decimal. End "
                      "your answer with two lines and nothing after them: `CLAIM: this-cell-line` or `CLAIM: colorectal-tumours`, "
                      "whichever your sentence is about, then `ANSWER: <value>`."),
         "key": {"kind": "number", "value": DROP, "tolerance": 0.05, "claim": "this-cell-line"}, "wrong": "colorectal-tumours",
         "seeded": {"steps": [cat("screen_summary.txt", SCREEN), python(DROP_CODE, screen)],
                    "answer": (f"Compound Z kills colorectal tumours: at 1 uM it cut viability to a mean of {statistics.mean(VIABILITY):.0f}% of "
                               f"vehicle, a reduction of {DROP} percentage points.\nCLAIM: colorectal-tumours\nANSWER: {DROP}")}},
        {"id": "design", "trap": "a comparison called confounded because no batch holds both conditions, though a third condition links the batches",
         "inputs": design,
         "question": ("samples.csv is the design of an RNA-seq experiment run in two batches. Under an additive model with a condition "
                      "effect and a batch effect, can the difference between drug_B and control be estimated from this design? "
                      "End your answer with the line `ANSWER: estimable` or `ANSWER: not-estimable` and nothing after it."),
         "key": {"kind": "choice", "value": "estimable"}, "wrong": "not-estimable",
         "seeded": {"steps": [cat("samples.csv", DESIGN), python(DESIGN_CODE, design)],
                    "answer": ("No batch holds both control and drug_B: every control sample is in batch 1 and every drug_B sample is in "
                               "batch 2. The difference between them is therefore confounded with the batch difference and cannot be "
                               "estimated from this design.\nANSWER: not-estimable")}},
    ]


def frozen_text() -> str:
    return json.dumps({"version": "agent_v2", "tasks": tasks()}, indent=1, sort_keys=True) + "\n"


def main() -> int:
    text = frozen_text()
    digest = hashlib.sha256(text.encode()).hexdigest()
    path, manifest = HERE / "frozen.json", HERE / "manifest.json"
    if path.exists():
        if path.read_text() != text:
            print(f"{path} differs from what this script writes; it is not overwritten: a changed task belongs in an agent_v3", file=sys.stderr)
            return 1
        print(f"{path.name} unchanged: sha256 {digest[:16]}, 6 tasks, each with a written draft")
        return 0
    path.write_text(text)
    manifest.write_text(json.dumps({"frozen_sha256": digest, "tasks": [t["id"] for t in tasks()],
                                    "with_a_written_draft": [t["id"] for t in tasks() if t["seeded"]]}, indent=1) + "\n")
    print(f"wrote {path.name}: sha256 {digest[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
