#!/usr/bin/env python3
"""Put back the text of the 840 questions that ask about someone else's record, and check each against its hash.

This folder holds 1,564 questions whole (`questions/items.jsonl`) and 840 without the record they ask about
(`questions/items-withheld.jsonl`): 640 ask about a PubMed abstract and 200 about a ClinicalTrials.gov record. A
withheld question keeps its id, its label, its PMID or trial number and the sha256 of every piece of text taken out.
This script fetches that text from where it is published, puts it back, and writes the full set where the eval's
scripts look for it:

    python3 -I rebuild.py          # PubMedQA's file, 428 records from PubMed, 200 from ClinicalTrials.gov
    python3 -I rebuild.py --pubmedqa ori_pqal.json --pubmed-xml a.xml b.xml --ctgov c.json    # from files on disk

It writes `bench/.work/biodecide/items.jsonl`. When every hash matches, that file is byte for byte the one the
recorded answers were given on, and the script says so (`questions/manifest.json` holds its sha256). A record that
has changed at its source since the set was built is named and its question left out; `--keep-changed` keeps it with
the text as it is now.

Standard library only. It sends no key, and its requests name nobody.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "bench" / "biodecide"))
import bd_build  # noqa: E402  (the builder: its parsers and its way of laying a record out are the ones used)

QUESTIONS = HERE / "questions"
OUT = HERE / "bench" / ".work" / "biodecide" / "items.jsonl"
PUBMEDQA = "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json"
CTGOV = "https://clinicaltrials.gov/api/v2/studies?"
BATCH = 100


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pubmedqa_texts(data: dict) -> dict:
    """PMID -> the two pieces a PubMedQA question takes from its paper: the abstract's sections and the question."""
    return {str(pmid): {"state": "\n".join(r["CONTEXTS"]), "instructions": r["QUESTION"]} for pmid, r in data.items()}


def pubmed_texts(xmls: list[bytes]) -> dict:
    """PMID -> the title and abstract, laid out as the builder lays them out."""
    out = {}
    for xml in xmls:
        for paper in bd_build.parse_pubmed(xml):
            out[str(paper["pmid"])] = {"state": bd_build.paper_state(paper)}
    return out


def trial_texts(pages: list[dict]) -> dict:
    """Trial number -> the eight lines the builder makes of a record. A record it would not use now has no entry."""
    out = {}
    for page in pages:
        for study in page.get("studies", []):
            state = bd_build.trial_state(study)
            if state:
                out[study["protocolSection"]["identificationModule"]["nctId"]] = {"state": state}
    return out


def fetch_trials(ncts: list[str]) -> list[dict]:
    pages = []
    for i in range(0, len(ncts), BATCH):
        q = {"filter.ids": "|".join(ncts[i:i + BATCH]), "pageSize": BATCH, "fields": bd_build.TRIAL_FIELDS}
        pages.append(json.loads(bd_build.get(CTGOV + urllib.parse.urlencode(q))))
        time.sleep(0.4)
    return pages


def record(row: dict) -> str:
    """The id of the record a withheld question asks about: a PMID or a trial number."""
    return str(row["meta"].get("pmid") or row["meta"].get("nct"))


def fill(row: dict, texts: dict) -> tuple[dict, list[str]]:
    """The question with its text back, and what is wrong with it: a piece not found, or one that no longer matches."""
    item = {k: v for k, v in row.items() if k != "withheld"}
    got = texts.get(record(row)) or {}
    wrong = []
    for field, digest in row["withheld"].items():
        if field not in got:
            wrong.append(f"{field} not found")
            continue
        item[field] = got[field]
        if sha(got[field]) != digest:
            wrong.append(f"{field} changed")
    return item, wrong


def assemble(order: list[str], whole: dict, filled: dict) -> str:
    """Every question that has its text, one JSON line each, in the order the set was built in."""
    lines = []
    for iid in order:
        if iid in whole:
            lines.append(whole[iid])
        elif iid in filled:
            lines.append(json.dumps(filled[iid], ensure_ascii=False))
    return "".join(line + "\n" for line in lines)


def rebuild(whole: dict, withheld: list[dict], order: list[str], texts: dict, keep_changed: bool = False) -> tuple[str, dict]:
    """`texts` is source -> record id -> pieces. Returns the file's text and, by question id, what was wrong."""
    filled, wrong = {}, {}
    for row in withheld:
        item, bad = fill(row, texts.get(row["source"], {}))
        if bad:
            wrong[row["id"]] = bad
        if not bad or (keep_changed and not any(b.endswith("not found") for b in bad)):
            filled[row["id"]] = item
    return assemble(order, whole, filled), wrong


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pubmedqa", help="PubMedQA's ori_pqal.json, already on disk")
    ap.add_argument("--pubmed-xml", nargs="*", help="PubMed efetch results (XML), already on disk")
    ap.add_argument("--ctgov", nargs="*", help="ClinicalTrials.gov API results (JSON with a `studies` list), already on disk")
    ap.add_argument("--keep-changed", action="store_true", help="keep a question whose text has changed at its source")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)

    manifest = json.loads((QUESTIONS / "manifest.json").read_text(encoding="utf-8"))
    whole = {}
    for line in (QUESTIONS / "items.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            whole[json.loads(line)["id"]] = line
    withheld = [json.loads(l) for l in (QUESTIONS / "items-withheld.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    if a.pubmedqa:
        data = json.loads(Path(a.pubmedqa).read_text(encoding="utf-8"))
    else:
        print("fetching PubMedQA's questions and abstracts", flush=True)
        data = json.loads(bd_build.get(PUBMEDQA))
    if a.pubmed_xml:
        xmls = [Path(p).read_bytes() for p in a.pubmed_xml]
    else:
        pmids = sorted({record(r) for r in withheld if r["source"] in ("pubmed_mesh", "retract")})
        print(f"fetching {len(pmids)} records from PubMed", flush=True)
        xmls = [bd_build.efetch(pmids[i:i + BATCH]) for i in range(0, len(pmids), BATCH)]
    if a.ctgov:
        pages = [json.loads(Path(p).read_text(encoding="utf-8")) for p in a.ctgov]
    else:
        ncts = sorted({record(r) for r in withheld if r["source"] == "trial"})
        print(f"fetching {len(ncts)} records from ClinicalTrials.gov", flush=True)
        pages = fetch_trials(ncts)
    papers = pubmed_texts(xmls)
    texts = {"pubmedqa": pubmedqa_texts(data), "pubmed_mesh": papers, "retract": papers, "trial": trial_texts(pages)}

    text, wrong = rebuild(whole, withheld, manifest["order"], texts, a.keep_changed)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(text.encode("utf-8"))
    n = text.count("\n")
    print(f"{n} of {manifest['items']} questions -> {out}")
    for iid, bad in sorted(wrong.items()):
        print(f"  {iid}: {'; '.join(bad)}")
    if hashlib.sha256(text.encode("utf-8")).hexdigest() == manifest["items_sha256"]:
        print("The file is byte for byte the set the recorded answers were given on.")
        return 0
    print(f"{len(wrong)} question(s) no longer match their source as it was when the set was built"
          + (" and were kept as they are now." if a.keep_changed else " and were left out."))
    return 2


if __name__ == "__main__":
    sys.exit(main())
