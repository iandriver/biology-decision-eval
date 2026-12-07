"""The evidence questions every large hosted decision model gets wrong, set beside what the sources themselves record.

    python3 -I bench/biodecide/bd_misses.py        # needs the built items and the fetched raw files; asks no model

PubMedQA keeps two annotations for every question: one made without the paper's conclusion, which is what a model is
shown here, and one made with it. Its label is theirs where they agreed and what they settled on where they did not.
So for PubMedQA the report can say whose answer a model's was. HealthVer and SciFact keep one label, and for those the
report counts one reader's reading of each missed question (`evidence-misses-reading.jsonl`, beside the rows).

Standard library only. The raw files are other people's: run isolated, and the archive is read without unpacking it.
"""
from __future__ import annotations

import collections
import csv
import io
import json
import sys
import tarfile
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bd_ask  # noqa: E402

LARGE = ["liquid-d1-ultra", "google-gemini-decision-1", "baseten-mammoth-1", "perplexity-pplx-decider-v1.3-free"]
READING = bd_ask.RESULTS / "evidence-misses-reading.jsonl"
#: the readings that say a reader given the same text finds the label: the models' own misses
OWN = {"healthver": {"misread"}, "scifact": {"model-infers"}}


def label(item: dict) -> str:
    """The name of an item's right answer; a yes/no item's label is its own name."""
    return (item.get("names") or {}).get(item["label"], item["label"])


def answers(items: list[dict], models: list[str], results: Path = bd_ask.RESULTS) -> dict:
    """model -> item -> the name of the answer it gave when asked the first time (not the reversed-order pass)."""
    names = {i["id"]: i.get("names") or {} for i in items}
    got = {}
    for m in models:
        rows = bd_ask.load_rows(results / f"{m}.jsonl")
        got[m] = {item: names[item].get(r["pick"], r["pick"]) for (item, variant), r in rows.items() if variant == "base" and item in names}
    return got


def shared(items: list[dict], got: dict, family: str = "evidence") -> list[dict]:
    """The questions of a family that every model answered and none answered with the label."""
    return [i for i in items if i["family"] == family
            and all(i["id"] in a and a[i["id"]] != label(i) for a in got.values())]


def settled(unseen: str, seen: str, final: str) -> str:
    """How a PubMedQA label came about, from its two annotations: `unseen` made without the conclusion, `seen` with it.
    'both': each gave the label alone. 'not unseen': the annotator who read what a model reads did not give it.
    'not seen': that annotator did, and the one who read the conclusion did not."""
    if unseen == seen == final:
        return "both"
    return "not unseen" if unseen != final else "not seen"


def exact(a: int, n: int, b: int, m: int) -> float:
    """Two-sided exact test that a of n and b of m are one rate: the chance of a split this unlikely or less likely."""
    k, total = a + b, comb(n + m, a + b)
    p = [comb(n, x) * comb(m, k - x) / total for x in range(max(0, k - m), min(n, k) + 1)]
    here = comb(n, a) * comb(m, b) / total
    return sum(x for x in p if x <= here * (1 + 1e-9))


def scifact_claims(archive: Path) -> dict:
    with tarfile.open(archive) as tar:
        out = {}
        for m in tar.getmembers():
            if m.name.endswith(("claims_train.jsonl", "claims_dev.jsonl")) and "cross_validation" not in m.name:
                for l in io.TextIOWrapper(tar.extractfile(m), encoding="utf-8"):
                    c = json.loads(l)
                    out[c["id"]] = c
        return out


def of(k: int, n: int) -> str:
    return f"{k} of {n}"


def report(work: Path = bd_ask.WORK, results: Path = bd_ask.RESULTS, reading: Path = READING) -> str:
    items = bd_ask.load_items(work)
    by = {i["id"]: i for i in items}
    got = answers(items, LARGE, results)
    missed = shared(items, got)
    out = [f"The evidence questions all four large models answer wrongly: {len(missed)} of {sum(i['family'] == 'evidence' for i in items)}. "
           + "; ".join(f"{s} {n}" for s, n in collections.Counter(i["source"] for i in missed).most_common()) + ".", ""]

    # ---- PubMedQA: the source's own two annotations
    raw = json.loads((work / "raw/pubmedqa/ori_pqal.json").read_text())
    ann = lambda r: (r["reasoning_required_pred"], r["reasoning_free_pred"], r["final_decision"])   # noqa: E731
    n = len(raw)
    out += [f"PubMedQA's whole file, {n:,} questions: the annotation made without the conclusion is the final label on "
            f"{sum(ann(r)[0] == ann(r)[2] for r in raw.values()) / n:.1%}, the one made with it on "
            f"{sum(ann(r)[1] == ann(r)[2] for r in raw.values()) / n:.1%}, and the two agree on "
            f"{sum(ann(r)[0] == ann(r)[1] for r in raw.values()) / n:.1%}.", ""]
    pq = [i for i in items if i["source"] == "pubmedqa"]
    a = {i["id"]: ann(raw[str(i["meta"]["pmid"])]) for i in pq}
    cols = [("yes", [i for i in pq if label(i) == "yes"]), ("no", [i for i in pq if label(i) == "no"]),
            ("maybe", [i for i in pq if label(i) == "maybe"]), ("all", pq)]
    out += ["Right by the final label, on this eval's PubMedQA questions. The first reader is shown what a model is shown.", "",
            "| who answers | " + " | ".join(f"{c} ({len(v)})" for c, v in cols) + " |", "|---|" + "---|" * len(cols),
            "| annotator without the conclusion | " + " | ".join(str(sum(a[i["id"]][0] == label(i) for i in v)) for _, v in cols) + " |",
            "| annotator with the conclusion | " + " | ".join(str(sum(a[i["id"]][1] == label(i) for i in v)) for _, v in cols) + " |"]
    out += [f"| `{m}` | " + " | ".join(str(sum(got[m][i["id"]] == label(i) for i in v)) for _, v in cols) + " |" for m in LARGE]
    agree = [i for i in pq if a[i["id"]][0] == a[i["id"]][1]]
    differ = [i for i in pq if a[i["id"]][0] != a[i["id"]][1]]
    mix = lambda v: ", ".join(f"{k} {c}" for k, c in collections.Counter(label(i) for i in v).most_common())   # noqa: E731
    out += ["", f"Right by the final label where the two annotators gave one answer ({len(agree)} questions: {mix(agree)}) and where "
                f"they gave two ({len(differ)}: {mix(differ)}).", "",
            "| model | the annotators agreed | they did not |", "|---|---|---|"]
    out += [f"| `{m}` | {of(sum(got[m][i['id']] == label(i) for i in agree), len(agree))} "
            f"({sum(got[m][i['id']] == label(i) for i in agree) / len(agree):.0%}) | "
            f"{of(sum(got[m][i['id']] == label(i) for i in differ), len(differ))} "
            f"({sum(got[m][i['id']] == label(i) for i in differ) / len(differ):.0%}) |" for m in LARGE]
    every = [i for i in items if i["family"] == "evidence"]
    settled_ids = {i["id"] for i in agree}
    kept = [i for i in every if i["source"] != "pubmedqa" or i["id"] in settled_ids]
    firm = [i for i in kept if i["source"] != "healthver"]
    share = lambda m, v: f"{sum(got[m][i['id']] == label(i) for i in v) / len(v):.1%}"   # noqa: E731
    out += ["", f"Evidence as a family, right of the questions counted: as recorded ({len(every)}); with PubMedQA kept only where its two "
                f"annotators gave one answer ({len(kept)}); and those without HealthVer ({len(firm)}).", "",
            "| model | as recorded | PubMedQA where the annotators agreed | and without HealthVer |", "|---|---|---|---|"]
    out += [f"| `{m}` | {share(m, every)} | {share(m, kept)} | {share(m, firm)} |" for m in LARGE]
    mine = [i for i in missed if i["source"] == "pubmedqa"]
    how = collections.defaultdict(list)
    for i in mine:
        how[settled(*a[i["id"]])].append(i)
    one = lambda i: {got[m][i["id"]] for m in LARGE}                          # noqa: E731
    out += ["", f"The {len(mine)} PubMedQA questions all four miss ({mix(mine)}), by how the label came about:", "",
            f"- each annotator gave the label alone: {len(how['both'])} ({', '.join(i['id'] for i in how['both'])})",
            f"- the annotator who read what a model reads did not give it: {len(how['not unseen'])}; on "
            f"{sum(one(i) == {a[i['id']][0]} for i in how['not unseen'])} of them all four models gave that annotator's answer",
            f"- that annotator gave it and the one who read the conclusion did not: {len(how['not seen'])}; on "
            f"{sum(one(i) == {a[i['id']][1]} for i in how['not seen'])} of them all four models gave the answer of the one who read the conclusion",
            f"- the models' answers to the {len(mine)}: " + "; ".join(
                f"all four {k} {c}" if k != "mixed" else f"not one answer {c}" for k, c in collections.Counter(
                    next(iter(one(i))) if len(one(i)) == 1 else "mixed" for i in mine).most_common()), ""]

    # ---- HealthVer: one label; what the models answer for each
    hv = [i for i in items if i["source"] == "healthver"]
    rows = {r["id"]: r for r in csv.DictReader(open(work / "raw/healthver/healthver_dev.csv", newline=""))}
    name = {"Supports": "supports", "Refutes": "contradicts", "Neutral": "not_addressed"}
    same = sum(name[rows[str(i["meta"]["row"])]["label"]] == label(i) for i in hv)
    kinds = ("supports", "contradicts", "not_addressed")
    out += [f"HealthVer: {same} of {len(hv)} of this eval's questions carry the label of the source's own row. "
            "What the models answer, by label (supports / contradicts / not addressed):", "",
            "| model | " + " | ".join(f"label {k} ({sum(label(i) == k for i in hv)})" for k in kinds) + " |", "|---|---|---|---|"]
    out += [f"| `{m}` | " + " | ".join(" / ".join(str(sum(label(i) == k and got[m][i["id"]] == p for i in hv)) for p in kinds) for k in kinds) + " |"
            for m in LARGE]

    # ---- SciFact: what the source marks for each missed question
    claims = scifact_claims(work / "raw/scifact/data.tar.gz")
    sf = [i for i in missed if i["source"] == "scifact"]
    bare = [i for i in sf if not claims[i["meta"]["claim_id"]].get("evidence")]
    out += ["", f"SciFact: of the {len(sf)} all four miss, {len(bare)} are claims for which the source marks no evidence in the abstract "
                f"(the label here is 'not addressed') and {len(sf) - len(bare)} have sentences marked as supporting or contradicting.", ""]

    # ---- one reader's reading of every missed question
    read = {r["item"]: r for r in (json.loads(l) for l in reading.read_text().splitlines() if l.strip())}
    if set(read) != {i["id"] for i in missed}:
        raise SystemExit(f"{reading} does not cover the missed questions: {sorted(set(read) ^ {i['id'] for i in missed})[:6]}")
    out += ["One reader's reading of each (the notes are in `evidence-misses-reading.jsonl`):", ""]
    for s in ("pubmedqa", "healthver", "scifact"):
        c = collections.Counter(read[i["id"]]["reading"] for i in missed if i["source"] == s)
        out.append(f"- {s}: " + ", ".join(f"{k} {v}" for k, v in c.most_common()))
    own = len(how["both"]) + sum(read[i["id"]]["reading"] in OWN.get(i["source"], ()) for i in missed)
    out += ["", f"The models' own misses, where a reader given the same text finds the label: {own} of {len(missed)} "
                f"({len(how['both'])} PubMedQA questions each annotator labelled alike, and by the reading "
                + " and ".join(f"{sum(read[i['id']]['reading'] in k for i in missed if i['source'] == s)} of {s}'s" for s, k in OWN.items()) + ").",
            "", f"One of the PubMedQA questions (pubmedqa-0157) reports infection in 4 of 371 patients against 1 of 418 as P<0.01. "
                f"An exact test on those counts gives {exact(4, 371, 1, 418):.2f}."]
    return "\n".join(out)


if __name__ == "__main__":
    print(report())
