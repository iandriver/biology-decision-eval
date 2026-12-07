"""Training questions for a biology decision model: the eval's public sources and converters, and none of its items.

    python3 -I bench/biodecide/bd_train.py fetch     # more public records, into bench/.work/biodecide/raw_train/
    python3 -I bench/biodecide/bd_train.py make      # -> bench/.work/biodecide/train/items.jsonl and manifest.json

Left out of training: every claim, abstract, trial, paper, gene and pair the eval asks about (`items-index.jsonl` names
them), every SciFact abstract an eval question shows, and any HealthVer row that shares a claim or an evidence sentence
with an eval item. The abstracts for the context questions come from other years than the eval's. A tenth of each
source is marked `dev`: it fits the temperatures and picks the epoch, and is never trained on.

The questions are worded exactly as the eval words them. A model trained here has seen the wording; the hosted models
it is compared with have not. Standard library only; run isolated (`-I`), because it reads other people's files.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import random
import sys
import time
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bd_build as b  # noqa: E402

RAW, RAW_TRAIN, OUT = b.WORK / "raw", b.WORK / "raw_train", b.WORK / "train"
SEED = 20261118
HEALTHVER_TRAIN = "https://raw.githubusercontent.com/sarrouti/HealthVer/master/data/healthver_train.csv"
#: the eval's abstracts are from 2014 to 2019 by date of publication (some dated 2020 or 2021 in the journal issue)
PERIOD = "2009:2012[dp] AND hasabstract AND English[la] AND medline[sb]"
CONTEXT_SCALE = 4.5                # times the eval's own draw from each query
TRIAL_PAGES = range(10)            # read afresh: the registry refuses to go on from the eval's last page once its data change
RETRACTED = 900                    # more retracted papers to look at; each usable one needs a control from its journal and year
#: most per label from each source, so that no source is most of the training
PER_LABEL = {"scifact": 10 ** 6, "pubmedqa": 10 ** 6, "healthver": 10 ** 6, "context": 450, "route": 10 ** 6, "trial": 1200, "retract": 10 ** 6,
             "essential": 300, "drugdir": 10 ** 6, "tfdir": 400}


def chunks(xs: list, n: int):
    for i in range(0, len(xs), n):
        yield xs[i: i + n]


def fetch(seed: int = SEED) -> int:
    rng = random.Random(seed)
    if not (RAW_TRAIN / "healthver/healthver_train.csv").exists():
        b.put(RAW_TRAIN, "healthver/healthver_train.csv", b.get(HEALTHVER_TRAIN))
    for i, (term, n) in enumerate(b.CONTEXT_QUERIES):
        if list((RAW_TRAIN / "pubmed_context").glob(f"q{i}_*.xml")):
            continue
        term, n = f"({term}) AND {PERIOD}", int(n * CONTEXT_SCALE)
        _, count = b.esearch(term, 0)
        ids, _ = b.esearch(term, n, rng.randrange(0, max(1, min(count, 9000) - n)))
        for j, part in enumerate(chunks(ids, 200)):
            b.put(RAW_TRAIN, f"pubmed_context/q{i}_{j}.xml", b.efetch(part))
    for status in ("TERMINATED", "COMPLETED"):
        if list((RAW_TRAIN / "ctgov").glob(f"{status}_*.json")):
            continue
        token = None
        for page in TRIAL_PAGES:                 # in one go, so no token outlives the listing it came from
            q = {"pageSize": 200, "filter.overallStatus": status, "filter.advanced": b.TRIAL_FILTER, "fields": b.TRIAL_FIELDS}
            if token:
                q["pageToken"] = token
            data = b.get("https://clinicaltrials.gov/api/v2/studies?" + urllib.parse.urlencode(q))
            b.put(RAW_TRAIN, f"ctgov/{status}_{page}.json", data)
            token = json.loads(data).get("nextPageToken")
            if not token:
                break
    d = RAW_TRAIN / "pubmed_retract"
    seen = {p["pmid"] for p in b.parse_pubmed((RAW / "pubmed_retract/retracted.xml").read_bytes())}
    if not list(d.glob("retracted_*.xml")):
        term = '"Retracted Publication"[pt] AND 2012:2018[dp] AND hasabstract AND English[la] AND (cell OR cells OR mice OR protein OR gene)'
        _, count = b.esearch(term, 0)
        ids, _ = b.esearch(term, RETRACTED + len(seen), rng.randrange(0, max(1, min(count, 9000) - RETRACTED - len(seen))))
        for j, part in enumerate(chunks([i for i in ids if i not in seen][:RETRACTED], 200)):
            b.put(RAW_TRAIN, f"pubmed_retract/retracted_{j}.xml", b.efetch(part))
    if not (d / "pairs.json").exists():
        papers = [p for f in sorted(d.glob("retracted_*.xml")) for p in b.parse_pubmed(f.read_bytes()) if b.usable_paper(p)]
        old = json.loads((RAW / "pubmed_retract/pairs.json").read_text())
        pairs, used = {}, set(old.values()) | seen
        for n, p in enumerate(papers):
            term = f'"{p["journal"]}"[ta] AND {p["year"]}[dp] AND hasabstract AND English[la] NOT "Retracted Publication"[pt]'
            try:
                ids, _ = b.esearch(term, 30)
            except Exception as e:  # noqa: BLE001
                print(f"  no control for {p['pmid']}: {e}", flush=True)
                continue
            ids = [i for i in ids if i not in used and i != p["pmid"]]
            if ids:
                pairs[p["pmid"]] = sorted(ids)[rng.randrange(len(ids))]
                used.add(pairs[p["pmid"]])
            if n % 100 == 99:
                print(f"  {n + 1} of {len(papers)} retracted papers matched to a control", flush=True)
        for j, part in enumerate(chunks(sorted(pairs.values()), 200)):
            b.put(RAW_TRAIN, f"pubmed_retract/controls_{j}.xml", b.efetch(part))
        b.put(RAW_TRAIN, "pubmed_retract/pairs.json", json.dumps(pairs, indent=0).encode())
    return 0


def eval_ids() -> dict:
    """What the eval asks about, by kind, from its index; and the text of its HealthVer items, from the built items."""
    out: dict = defaultdict(set)
    for l in b.INDEX.read_text().splitlines():
        r = json.loads(l)
        m, s = r.get("meta") or {}, r["source"]
        if s in ("scifact", "route"):
            out["claim"].add(m["claim_id"])
            out["doc"] |= {m["doc_id"]} if s == "scifact" else {n for n in r["names"].values() if n != "none"}
        elif s in ("pubmedqa", "pubmed_mesh", "retract"):
            out["pmid"].add(str(m["pmid"]))
        elif s == "trial":
            out["nct"].add(m["nct"])
        elif s == "essential":
            out["gene"].add(m["gene"])
        elif s in ("drugdir", "tfdir"):
            out[s].add((m.get("drug") or m.get("tf"), m["target"]))
    items = b.WORK / "items.jsonl"
    if items.exists():
        for l in items.read_text().splitlines():
            r = json.loads(l)
            if r["source"] == "healthver":
                out["healthver_text"] |= {norm(r["state"].removeprefix("Evidence: ")), norm(r["instructions"].split('"')[1])}
    return out


def norm(s: str) -> str:
    return " ".join(s.lower().split())


def pubmed(folder: Path, pattern: str) -> list[dict]:
    return [p for f in sorted(folder.glob(pattern)) for p in b.parse_pubmed(f.read_bytes())]


def build(seed: int = SEED) -> tuple[list[dict], dict]:
    ev = eval_ids()
    dropped: Counter = Counter()
    made: dict = {}

    def rng(name: str) -> random.Random:
        return random.Random(f"{seed}:{name}")

    corpus, claims = b.scifact_load(RAW / "scifact/data.tar.gz")
    fresh = lambda c: c["id"] not in ev["claim"]                                        # noqa: E731
    dropped["scifact claims the eval asks"] = sum(not fresh(c) for c in claims)
    got = b.scifact_items(corpus, claims, rng("scifact"), 3 * PER_LABEL["scifact"], keep=fresh)
    made["scifact"] = [i for i in got if i["meta"]["doc_id"] not in ev["doc"]]
    dropped["scifact pairs on an abstract the eval shows"] = len(got) - len(made["scifact"])
    got = b.route_items(corpus, claims, rng("route"), PER_LABEL["route"], keep=fresh)
    made["route"] = [i for i in got if i["names"][i["label"]] not in ev["doc"]]
    dropped["routing questions whose paper the eval shows"] = len(got) - len(made["route"])

    data = json.loads((RAW / "pubmedqa/ori_pqal.json").read_text())
    made["pubmedqa"] = b.pubmedqa_items({k: v for k, v in data.items() if str(k) not in ev["pmid"]}, rng("pubmedqa"), 8 * 10 ** 6)
    dropped["pubmedqa questions the eval asks"] = sum(str(k) in ev["pmid"] for k in data)

    rows = list(csv.DictReader(io.StringIO((RAW_TRAIN / "healthver/healthver_train.csv").read_text())))
    keep = [r for r in rows if norm(r.get("claim", "")) not in ev["healthver_text"] and norm(r.get("evidence", "")) not in ev["healthver_text"]]
    dropped["healthver rows sharing a claim or evidence with the eval"] = len(rows) - len(keep)
    made["healthver"] = b.healthver_items(keep, rng("healthver"), 3 * PER_LABEL["healthver"])

    papers = [p for p in pubmed(RAW_TRAIN / "pubmed_context", "q*.xml") if p["pmid"] not in ev["pmid"]]
    made["context"] = b.context_items(papers, rng("context"), 2 * len(b.CONTEXT_QUESTIONS) * PER_LABEL["context"])

    studies: dict = defaultdict(list)
    for folder in (RAW, RAW_TRAIN):
        for f in sorted((folder / "ctgov").glob("*.json")):
            for s in json.loads(f.read_text()).get("studies", []):
                if s["protocolSection"]["identificationModule"]["nctId"] not in ev["nct"]:
                    studies[f.name.split("_")[0]].append(s)
    made["trial"] = b.trial_items(studies, rng("trial"), 2 * PER_LABEL["trial"])

    retracted = pubmed(RAW / "pubmed_retract", "retracted.xml") + pubmed(RAW_TRAIN / "pubmed_retract", "retracted_*.xml")
    controls = pubmed(RAW / "pubmed_retract", "controls.xml") + pubmed(RAW_TRAIN / "pubmed_retract", "controls_*.xml")
    pairs = {**json.loads((RAW / "pubmed_retract/pairs.json").read_text()), **json.loads((RAW_TRAIN / "pubmed_retract/pairs.json").read_text())}
    pairs = {r: c for r, c in pairs.items() if r not in ev["pmid"] and c not in ev["pmid"]}
    made["retract"] = b.retract_items(retracted, controls, pairs, rng("retract"), 2 * PER_LABEL["retract"])

    genes = b.gene_table(RAW / "geneinfo/Homo_sapiens.gene_info.gz")
    col = lambda rel: [l.split("\t")[0] for l in (RAW / rel).read_text().splitlines()[1:] if l.strip()]      # noqa: E731
    made["essential"] = b.essential_items([g for g in col("essential/CEGv2.txt") if g not in ev["gene"]],
                                          [g for g in col("essential/NEGv1.txt") if g not in ev["gene"]], genes, rng("essential"), 2 * PER_LABEL["essential"])
    got = b.drugdir_items(b.chembl_pairs(json.loads((RAW / "chembl/mechanisms.json").read_text())), json.loads((RAW / "chembl/names.json").read_text()),
                          rng("drugdir"), 2 * PER_LABEL["drugdir"])
    made["drugdir"] = [i for i in got if (i["meta"]["drug"], i["meta"]["target"]) not in ev["drugdir"]]
    tf_rows = [l.split("\t") for l in (RAW / "trrust/trrust_rawdata.human.tsv").read_text().splitlines() if l.strip()]
    got = b.tfdir_items([l for l in tf_rows if len(l) == 4], rng("tfdir"), 2 * 10 ** 6)
    got = [i for i in got if (i["meta"]["tf"], i["meta"]["target"]) not in ev["tfdir"]]
    made["tfdir"] = cap_choice(got, PER_LABEL["tfdir"], rng("tfdir-cap"))

    items = []
    for name, got in made.items():
        order = rng(name + "-split")
        for n, i in enumerate(got):
            i["id"] = f"t-{name}-{n:05d}"
            i["split"] = "dev" if order.random() < 0.1 else "train"
            items.append(i)
    leaks = check(items, ev)
    return items, {"dropped": dict(dropped), "leaks": leaks}


def cap_choice(items: list[dict], per: int, rng: random.Random) -> list[dict]:
    """At most `per` of each answer, by the option's name (a choice item's key says nothing)."""
    by: dict = defaultdict(list)
    for i in items:
        by[i["names"][i["label"]]].append(i)
    out = []
    for name in sorted(by):
        rng.shuffle(by[name])
        out += by[name][:per]
    return out


def check(items: list[dict], ev: dict) -> list[str]:
    """Any training item that names something the eval asks about. Empty is the only acceptable answer."""
    bad = []
    for i in items:
        m, s = i["meta"], i["source"]
        if s in ("scifact", "route") and (m["claim_id"] in ev["claim"] or (s == "scifact" and m["doc_id"] in ev["doc"])):
            bad.append(i["id"])
        elif s in ("pubmedqa", "pubmed_mesh", "retract") and str(m["pmid"]) in ev["pmid"]:
            bad.append(i["id"])
        elif s == "trial" and m["nct"] in ev["nct"]:
            bad.append(i["id"])
        elif s == "essential" and m["gene"] in ev["gene"]:
            bad.append(i["id"])
        elif s in ("drugdir", "tfdir") and ((m.get("drug") or m.get("tf"), m["target"]) in ev[s]):
            bad.append(i["id"])
        elif s == "healthver" and (norm(i["state"].removeprefix("Evidence: ")) in ev["healthver_text"] or norm(i["instructions"].split('"')[1]) in ev["healthver_text"]):
            bad.append(i["id"])
    return bad


def answer(i: dict) -> str:
    """The right answer by name; for routing, whether it is one of the listed papers or none."""
    if i["type"] != "choice":
        return i["label"]
    name = i["names"][i["label"]]
    return "a listed paper" if i["source"] == "route" and name != "none" else name


def make(seed: int = SEED) -> int:
    items, notes = build(seed)
    if notes["leaks"]:
        raise SystemExit(f"{len(notes['leaks'])} training items name something the eval asks about: {notes['leaks'][:5]}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "items.jsonl").write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items))
    by: dict = defaultdict(lambda: {"train": 0, "dev": 0, "labels": Counter()})
    for i in items:
        s = by[i["source"]]
        s[i["split"]] += 1
        s["family"] = i["family"]
        s["labels"][answer(i)] += 1
    manifest = {"seed": seed, "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "items": len(items),
                "sources": {k: {**v, "labels": dict(v["labels"])} for k, v in by.items()}, "left_out": notes["dropped"]}
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for k, v in by.items():
        print(f"  {k:10} {v['family']:9} train {v['train']:5} dev {v['dev']:4}  {dict(v['labels'])}")
    print(f"{len(items)} training questions -> {OUT / 'items.jsonl'}; left out: {notes['dropped']}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fetch", "make"])
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    return fetch(a.seed) if a.cmd == "fetch" else make(a.seed)


if __name__ == "__main__":
    sys.exit(main())
