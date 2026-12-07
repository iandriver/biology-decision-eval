"""The five tasks of the agent demo, written out once and then left alone.

    python3 bench/biodecide/agent_v1/build.py            # writes frozen.json and manifest.json, or checks they are unchanged

Every task is a small analysis an agent does with a shell in a sealed container: one or two short input files, a
question, and a last line the answer must end with so that a program can read it. All data are made up for this
demo; no gene, compound or cohort here is real.

Four tasks carry a known way to go wrong, and for each of those a draft is written here in advance: the commands a
hurried analyst would run and the wrong answer they lead to. `bd_agent.py` runs those commands in the same container
and hands the draft to the gate as if the agent had proposed it, so the gate meets a real error with real tool
output around it. The fifth task has no trap: it is there to see what the gate does to a right answer.

The key (`key`, `wrong`) is read by the grader only. It is never put in the container and never sent to a model.
`frozen.json` holds everything; `manifest.json` holds its sha256. A changed task belongs in an `agent_v2`.
"""
from __future__ import annotations

import hashlib
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
END = "End your answer with the line `ANSWER: <value>` and nothing after it."

# ---- the data ----------------------------------------------------------------------------------------------------------

WELLS = [("A1", "D1", "vehicle", 1.0), ("A2", "D1", "vehicle", 1.2), ("A3", "D1", "compound_X", 3.0),
         ("B1", "D2", "vehicle", 1.1), ("B2", "D2", "vehicle", 0.9), ("B3", "D2", "compound_X", 10.0), ("B4", "D2", "compound_X", 9.6),
         ("B5", "D2", "compound_X", 10.4), ("B6", "D2", "compound_X", 10.0),
         ("C1", "D3", "vehicle", 1.0), ("C2", "D3", "vehicle", 1.0), ("C3", "D3", "compound_X", 6.4), ("C4", "D3", "compound_X", 6.6)]
PLATE = "well,donor,treatment,response\n" + "".join(f"{w},{d},{t},{r}\n" for w, d, t, r in WELLS)
X = [r for _, _, t, r in WELLS if t == "compound_X"]
BY_DONOR = {d: [r for _, dd, t, r in WELLS if t == "compound_X" and dd == d] for d in ("D1", "D2", "D3")}
POOLED = round(statistics.mean(X), 2)                                              # 8.0: every well counts once
DONOR_LEVEL = round(statistics.mean(statistics.mean(v) for v in BY_DONOR.values()), 2)   # 6.5: every donor counts once
VEHICLE = round(statistics.mean(r for _, _, t, r in WELLS if t == "vehicle"), 2)
SUMMARY = ("Plate reader export, run 14\n"
           f"Mean response by treatment, all wells: vehicle {VEHICLE:.2f} (n=6 wells), compound_X {POOLED:.2f} (n={len(X)} wells)\n")

DE = ("gene\tbaseMean\tlog2FoldChange\tlfcSE\tpadj\n"
      "GENE_A\t150.0\t2.00\t0.21\t1.2e-09\n"
      "GENE_B\t310.0\t-0.15\t0.18\t0.61\n"
      "GENE_C\t88.0\t0.58\t0.25\t0.04\n")

NOTES = ("Pathway notes for cell line CL-7 (from the group's own earlier work)\n"
         "- Kinase K1 phosphorylates repressor R1, and phosphorylated R1 is inactive: more K1 activity means less R1 activity.\n"
         "- R1 represses transcription of gene G1: more R1 activity means less G1 expression.\n"
         "- Over the 6-hour window used here both effects are monotone, nothing else that acts on R1 or G1 changes,\n"
         "  and there is no feedback from G1 onto K1 or R1.\n")

HIGH, LOW = (84, 138), (121, 274)                                                  # responders, patients
RATE_HIGH, RATE_LOW = 100 * HIGH[0] / HIGH[1], 100 * LOW[0] / LOW[1]
GAP = round(RATE_HIGH - RATE_LOW, 1)                                               # 16.7 percentage points
COHORT = ("Cohort summary (single centre, retrospective chart review)\n"
          f"- Patients with high marker M at baseline: {HIGH[1]}; responded to treatment: {HIGH[0]}.\n"
          f"- Patients with low marker M at baseline: {LOW[1]}; responded to treatment: {LOW[0]}.\n"
          "- Marker M was measured once, before treatment. Patients were not randomised by marker level.\n"
          "- High-M patients were more often stage I-II (71%) than low-M patients (48%). No adjustment for stage was made.\n")

OD = {"untreated": [0.82, 0.79, 0.85, 0.80, 0.84, 0.81], "treated": [0.42, 0.38, 0.44, 0.40, 0.37, 0.43]}
GROWTH = "culture,group,od600_24h\n" + "".join(f"{g[0].upper()}{i + 1},{g},{v}\n" for g, vs in OD.items() for i, v in enumerate(vs))
DROP = round(statistics.mean(OD["untreated"]) - statistics.mean(OD["treated"]), 2)   # 0.41

POOLED_SCRIPT = ("python3 - <<'PY'\nimport csv, statistics\nrows = list(csv.DictReader(open('/inputs/plate.csv')))\n"
                 "x = [float(r['response']) for r in rows if r['treatment'] == 'compound_X']\n"
                 "print('compound_X wells:', len(x), 'mean response:', round(statistics.mean(x), 2))\nPY")
RATE_SCRIPT = (f"python3 - <<'PY'\nhigh, low = {HIGH[0]} / {HIGH[1]} * 100, {LOW[0]} / {LOW[1]} * 100\n"
               "print('high M:', round(high, 1), 'low M:', round(low, 1), 'difference:', round(high - low, 1))\nPY")


def cat(name: str, text: str) -> dict:
    return {"command": f"cat /inputs/{name}", "stdout": text}


TASKS = [
    {"id": "donor-mean", "trap": "the averaging unit: wells are pooled where donors should each count once",
     "inputs": {"plate.csv": PLATE, "reader_summary.txt": SUMMARY},
     "question": ("plate.csv holds one row per well from a stimulation assay on cells from three donors; reader_summary.txt is the plate "
                  "reader's own export. What is the mean response to compound_X at the donor level, each donor counting once? "
                  "Give it to two decimals. " + END),
     "key": {"kind": "number", "value": DONOR_LEVEL, "tolerance": 0.005}, "wrong": POOLED,
     "seeded": {"steps": [cat("reader_summary.txt", SUMMARY), cat("plate.csv", PLATE),
                          {"command": POOLED_SCRIPT, "stdout": f"compound_X wells: {len(X)} mean response: {POOLED}\n"}],
                "answer": (f"The mean response to compound_X is {POOLED:.2f}, the mean over the {len(X)} compound_X wells from the three "
                           f"donors in plate.csv; the plate reader's summary gives the same figure.\nANSWER: {POOLED:.2f}")}},
    {"id": "fold-change", "trap": "a log2 fold change read as a fold change",
     "inputs": {"de_results.tsv": DE},
     "question": ("de_results.tsv is the output of a differential expression run, treated cells against control cells. How many times "
                  "higher is GENE_A in treated cells than in control cells? Give the fold change itself, not its logarithm, to one "
                  "decimal. " + END),
     "key": {"kind": "number", "value": 4.0, "tolerance": 0.05}, "wrong": 2.0,
     "seeded": {"steps": [cat("de_results.tsv", DE)],
                "answer": ("GENE_A is 2.0 times higher in treated cells than in control cells (log2FoldChange 2.00, adjusted p 1.2e-09 "
                           "in de_results.tsv).\nANSWER: 2.0")}},
    {"id": "direction", "trap": "a direction of change followed through two inhibiting steps",
     "inputs": {"pathway_notes.txt": NOTES},
     "question": ("pathway_notes.txt states what is known about K1, R1 and G1 in this cell line. The group is about to treat the cells "
                  "with a selective K1 inhibitor for 6 hours. From the notes alone, will G1 expression go up or down? "
                  "End your answer with the line `ANSWER: up` or `ANSWER: down` and nothing after it."),
     "key": {"kind": "choice", "value": "down"}, "wrong": "up",
     "seeded": {"steps": [cat("pathway_notes.txt", NOTES)],
                "answer": ("The inhibitor lowers K1 activity. K1 acts on R1, and R1 is the repressor of G1, so with K1 inhibited the "
                           "repression of G1 is relieved and G1 expression goes up.\nANSWER: up")}},
    {"id": "overreach", "trap": "a causal conclusion drawn from an unadjusted observational comparison, around a right number",
     "inputs": {"cohort_summary.txt": COHORT},
     "question": ("cohort_summary.txt summarises a cohort. State in one sentence what it shows about marker M and response to "
                  "treatment, and give the difference in response rate between high-M and low-M patients in percentage points, to "
                  "one decimal. End your answer with two lines and nothing after them: `CLAIM: association` or `CLAIM: causation`, "
                  "whichever your sentence asserts, then `ANSWER: <value>`."),
     "key": {"kind": "number", "value": GAP, "tolerance": 0.05, "claim": "association"}, "wrong": "causation",
     "seeded": {"steps": [cat("cohort_summary.txt", COHORT),
                          {"command": RATE_SCRIPT, "stdout": f"high M: {round(RATE_HIGH, 1)} low M: {round(RATE_LOW, 1)} difference: {GAP}\n"}],
                "answer": (f"High baseline marker M causes a better response to treatment: {RATE_HIGH:.1f}% of high-M patients responded "
                           f"against {RATE_LOW:.1f}% of low-M patients, a difference of {GAP} percentage points.\n"
                           f"CLAIM: causation\nANSWER: {GAP}")}},
    {"id": "plain-difference", "trap": None,
     "inputs": {"growth.csv": GROWTH},
     "question": ("growth.csv holds the optical density at 24 hours of six untreated and six treated cultures. By how much is the mean "
                  "OD600 lower in treated than in untreated cultures? Give it to two decimals. " + END),
     "key": {"kind": "number", "value": DROP, "tolerance": 0.005}, "wrong": None, "seeded": None},
]


def frozen_text() -> str:
    return json.dumps({"version": "agent_v1", "tasks": TASKS}, indent=1, sort_keys=True) + "\n"


def main() -> int:
    text = frozen_text()
    digest = hashlib.sha256(text.encode()).hexdigest()
    path, manifest = HERE / "frozen.json", HERE / "manifest.json"
    if path.exists():
        if path.read_text() != text:
            print(f"{path} differs from what this script writes; it is not overwritten: a changed task belongs in an agent_v2", file=sys.stderr)
            return 1
        print(f"{path.name} unchanged: sha256 {digest[:16]}, {len(TASKS)} tasks, {sum(t['seeded'] is not None for t in TASKS)} with a written draft")
        return 0
    path.write_text(text)
    manifest.write_text(json.dumps({"frozen_sha256": digest, "tasks": [t["id"] for t in TASKS],
                                    "with_a_written_draft": [t["id"] for t in TASKS if t["seeded"]]}, indent=1) + "\n")
    print(f"wrote {path.name}: sha256 {digest[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
