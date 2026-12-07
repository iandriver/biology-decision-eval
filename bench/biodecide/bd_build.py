"""Build the biology decision eval from public sources and seeded generators.

Every item is one typed question over one state, in the shape decision models take: a yes/no (`noul`) or a `choice`
among lettered options, with the label and where the label came from (`human` annotation, `derived` by a fixed rule,
`computed`, or a later `outcome`). Nothing here calls a model.

    python3 -I bench/biodecide/bd_build.py fetch     # public files -> bench/.work/biodecide/raw/<source>/
    python3 -I bench/biodecide/bd_build.py make      # -> bench/.work/biodecide/items.jsonl and manifest.json
    python3 -I bench/biodecide/bd_build.py index     # -> bench/biodecide/items-index.jsonl: the items without their text

Standard library only, so it runs isolated (`-I`): the raw files are other people's data and are only ever read as
data. Third-party text stays under the git-ignored work directory; the repository holds the rules, not the text.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import random
import re
import string
import sys
import tarfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / ".work" / "biodecide"
UA = "bench-builder/0.1"
SEED = 20261113
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"

#: how many items each source contributes (a source with fewer usable records gives what it has)
N = {"scifact": 240, "pubmedqa": 160, "healthver": 102, "context": 320, "essential": 120, "drugdir": 160, "tfdir": 160,
     "confound": 120, "pseudorep": 70, "leakage": 70, "numeric": 162, "alias": 200, "route": 160, "trial": 200, "retract": 160}

FILES = {
    "scifact/data.tar.gz": "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz",
    "pubmedqa/ori_pqal.json": "https://raw.githubusercontent.com/pubmedqa/pubmedqa/master/data/ori_pqal.json",
    "healthver/healthver_dev.csv": "https://raw.githubusercontent.com/sarrouti/HealthVer/master/data/healthver_dev.csv",
    "essential/CEGv2.txt": "https://raw.githubusercontent.com/hart-lab/bagel/master/CEGv2.txt",
    "essential/NEGv1.txt": "https://raw.githubusercontent.com/hart-lab/bagel/master/NEGv1.txt",
    "geneinfo/Homo_sapiens.gene_info.gz": "https://ftp.ncbi.nlm.nih.gov/gene/DATA/GENE_INFO/Mammalia/Homo_sapiens.gene_info.gz",
    "trrust/trrust_rawdata.human.tsv": "https://www.grnpedia.org/trrust/data/trrust_rawdata.human.tsv",
}

EVIDENCE_OPTIONS = [("supports", "The text supports the claim"), ("contradicts", "The text contradicts the claim"),
                    ("not_addressed", "The text does not give enough information to support or contradict the claim")]


# ---- items ------------------------------------------------------------------------------------------------------------

def noul(iid: str, family: str, source: str, state: str, instructions: str, true: str, false: str, label: bool,
         label_source: str, probe: str | None = None, meta: dict | None = None) -> dict:
    return {"id": iid, "family": family, "source": source, "type": "noul", "state": state, "instructions": instructions,
            "criteria": {"true": true, "false": false}, "label": "true" if label else "false", "label_source": label_source,
            "probe": probe, "meta": meta or {}}


def choice(iid: str, family: str, source: str, state: str, instructions: str, options: list[tuple[str, str]], label: str,
           rng: random.Random, label_source: str, probe: str | None = None, meta: dict | None = None) -> dict:
    """Options are (name, description); they are shuffled and keyed a, b, c ... so a key says nothing about its option."""
    opts = list(options)
    rng.shuffle(opts)
    keys = string.ascii_lowercase[: len(opts)]
    names = {k: n for k, (n, _) in zip(keys, opts)}
    return {"id": iid, "family": family, "source": source, "type": "choice", "state": state, "instructions": instructions,
            "options": [[k, d] for k, (_, d) in zip(keys, opts)], "names": names,
            "label": next(k for k, n in names.items() if n == label), "label_source": label_source, "probe": probe, "meta": meta or {}}


def take(rng: random.Random, pools: dict, per: int) -> list:
    """`per` from each labelled pool, in a seeded order; a short pool gives what it has."""
    out = []
    for label in sorted(pools):
        p = sorted(pools[label], key=lambda x: json.dumps(x, sort_keys=True, default=str))
        rng.shuffle(p)
        out += [(label, x) for x in p[:per]]
    return out


def clip(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1].rsplit(" ", 1)[0] + "…"


# ---- fetching ---------------------------------------------------------------------------------------------------------

def get(url: str, data: bytes | None = None, timeout: int = 90, tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            if attempt == tries - 1:
                raise
            print(f"  retry {attempt + 1} after {type(e).__name__}: {str(e)[:80]}", flush=True)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("unreachable")


def put(raw: Path, rel: str, data: bytes) -> Path:
    p = raw / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    print(f"  {rel}  {len(data):,} bytes", flush=True)
    return p


def esearch(term: str, retmax: int, retstart: int = 0) -> tuple[list[str], int]:
    q = urllib.parse.urlencode({"db": "pubmed", "retmode": "json", "retmax": retmax, "retstart": retstart, "term": term, "tool": "bench-builder"})
    d = json.loads(get(EUTILS + "esearch.fcgi?" + q))["esearchresult"]
    time.sleep(0.4)
    return d.get("idlist", []), int(d.get("count", 0))


def efetch(ids: list[str]) -> bytes:
    data = urllib.parse.urlencode({"db": "pubmed", "retmode": "xml", "id": ",".join(ids), "tool": "bench-builder"}).encode()
    b = get(EUTILS + "efetch.fcgi", data=data, timeout=180)
    time.sleep(0.4)
    return b


PERIOD = "2014:2019[dp] AND hasabstract AND English[la] AND medline[sb]"
CONTEXT_QUERIES = [
    ('"Mice, Knockout"[mh]', 160),
    ("Rats[mh] AND (gene OR protein)", 140),
    ('Humans[mh] AND "gene expression"[tiab]', 170),
    ('Mice[mh] NOT "Mice, Knockout"[mh] AND (tumor OR immune)', 170),
    ("(zebrafish OR drosophila OR yeast OR arabidopsis)[tiab] AND gene", 120),
]


def fetch_context(raw: Path, rng: random.Random) -> None:
    for i, (term, n) in enumerate(CONTEXT_QUERIES):
        if (raw / f"pubmed_context/q{i}.xml").exists():
            continue
        term = f"({term}) AND {PERIOD}"
        _, count = esearch(term, 0)
        ids, _ = esearch(term, n, rng.randrange(0, max(1, min(count, 9000) - n)))
        put(raw, f"pubmed_context/q{i}.xml", efetch(ids))


GIVEAWAY = re.compile(r"retract|withdrawn|expression of concern", re.I)


def usable_paper(p: dict) -> bool:
    return len(p["abstract"]) >= 600 and not GIVEAWAY.search(p["title"] + " " + p["abstract"]) and bool(p["journal"]) and bool(p["year"])


def fetch_retract(raw: Path, rng: random.Random) -> None:
    d = raw / "pubmed_retract"
    if not (d / "retracted.xml").exists():
        term = '"Retracted Publication"[pt] AND 2012:2018[dp] AND hasabstract AND English[la] AND (cell OR cells OR mice OR protein OR gene)'
        _, count = esearch(term, 0)
        ids, _ = esearch(term, 320, rng.randrange(0, max(1, min(count, 9000) - 320)))
        put(raw, "pubmed_retract/retracted.xml", efetch(ids))
    if (d / "pairs.json").exists():
        return
    papers = [p for p in parse_pubmed((d / "retracted.xml").read_bytes()) if usable_paper(p)]
    rng.shuffle(papers)
    pairs, used = {}, set()
    for p in papers[: N["retract"] // 2 + 50]:
        term = f'"{p["journal"]}"[ta] AND {p["year"]}[dp] AND hasabstract AND English[la] NOT "Retracted Publication"[pt]'
        try:
            ids, _ = esearch(term, 30)
        except Exception as e:  # noqa: BLE001
            print(f"  no control for {p['pmid']}: {e}", flush=True)
            continue
        ids = [i for i in ids if i not in used and i != p["pmid"]]
        if ids:
            pairs[p["pmid"]] = sorted(ids)[rng.randrange(len(ids))]
            used.add(pairs[p["pmid"]])
    put(raw, "pubmed_retract/controls.xml", efetch(sorted(used)))
    put(raw, "pubmed_retract/pairs.json", json.dumps(pairs, indent=0).encode())


LOWERS = {"INHIBITOR", "ANTAGONIST", "BLOCKER", "NEGATIVE ALLOSTERIC MODULATOR", "INVERSE AGONIST"}
RAISES = {"AGONIST", "ACTIVATOR", "POSITIVE ALLOSTERIC MODULATOR", "OPENER", "PARTIAL AGONIST"}


def chembl_pairs(pages: list[dict]) -> dict:
    """(molecule, target) -> 'lowers' | 'raises' for approved or late-stage drugs, dropping pairs recorded both ways."""
    seen: dict = {}
    for page in pages:
        for m in page.get("mechanisms", []):
            way = "lowers" if m.get("action_type") in LOWERS else "raises" if m.get("action_type") in RAISES else None
            mol, tgt = m.get("parent_molecule_chembl_id") or m.get("molecule_chembl_id"), m.get("target_chembl_id")
            if not (way and mol and tgt and (m.get("max_phase") or 0) >= 3):
                continue
            seen.setdefault((mol, tgt), set()).add(way)
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}


def fetch_chembl(raw: Path, rng: random.Random) -> None:
    d = raw / "chembl"
    base = "https://www.ebi.ac.uk/chembl/api/data/"
    if not (d / "mechanisms.json").exists():
        pages, offset = [], 0
        while True:
            page = json.loads(get(f"{base}mechanism.json?limit=1000&offset={offset}"))
            pages.append({"mechanisms": [{k: m.get(k) for k in ("action_type", "max_phase", "molecule_chembl_id", "parent_molecule_chembl_id", "target_chembl_id")}
                                         for m in page["mechanisms"]]})
            if not page["page_meta"].get("next"):
                break
            offset += 1000
        put(raw, "chembl/mechanisms.json", json.dumps(pages).encode())
    if (d / "names.json").exists():
        return
    pairs = chembl_pairs(json.loads((d / "mechanisms.json").read_text()))
    want = []
    for way in ("lowers", "raises"):
        ks = sorted(k for k, v in pairs.items() if v == way)
        rng.shuffle(ks)
        want += ks[: N["drugdir"] * 2]
    names = {"molecule": {}, "target": {}}
    for kind, ids in (("molecule", sorted({m for m, _ in want})), ("target", sorted({t for _, t in want}))):
        for i in range(0, len(ids), 40):
            only = "molecule_chembl_id,pref_name" if kind == "molecule" else "target_chembl_id,pref_name,organism,target_type"
            page = json.loads(get(f"{base}{kind}.json?{kind}_chembl_id__in={','.join(ids[i:i + 40])}&only={only}&limit=100"))
            for r in page[kind + "s"]:
                names[kind][r[f"{kind}_chembl_id"]] = {k: r.get(k) for k in ("pref_name", "organism", "target_type") if k in r}
            time.sleep(0.2)
    put(raw, "chembl/names.json", json.dumps(names).encode())


TRIAL_FIELDS = "|".join("protocolSection." + f for f in (
    "identificationModule.nctId", "identificationModule.briefTitle", "statusModule.overallStatus", "statusModule.startDateStruct",
    "designModule.phases", "designModule.designInfo", "conditionsModule.conditions", "armsInterventionsModule.interventions",
    "sponsorCollaboratorsModule.leadSponsor", "descriptionModule.briefSummary"))
TRIAL_FILTER = ("AREA[Phase](PHASE2 OR PHASE3) AND AREA[StudyType]INTERVENTIONAL AND AREA[StartDate]RANGE[2012-01-01,2018-12-31] "
                "AND AREA[InterventionType](DRUG OR BIOLOGICAL)")


def fetch_trials(raw: Path) -> None:
    for status in ("TERMINATED", "COMPLETED"):
        token = None
        for page in range(3):
            if (raw / f"ctgov/{status}_{page}.json").exists():
                token = json.loads((raw / f"ctgov/{status}_{page}.json").read_text()).get("nextPageToken")
                continue
            q = {"pageSize": 200, "filter.overallStatus": status, "filter.advanced": TRIAL_FILTER, "fields": TRIAL_FIELDS}
            if token:
                q["pageToken"] = token
            data = get("https://clinicaltrials.gov/api/v2/studies?" + urllib.parse.urlencode(q))
            put(raw, f"ctgov/{status}_{page}.json", data)
            token = json.loads(data).get("nextPageToken")
            if not token:
                break


def fetch(work: Path, seed: int) -> int:
    raw = work / "raw"
    for rel, url in FILES.items():
        if not (raw / rel).exists():
            put(raw, rel, get(url, timeout=240))
    steps = (("chembl", lambda: fetch_chembl(raw, random.Random(seed + 1))), ("trials", lambda: fetch_trials(raw)),
             ("context", lambda: fetch_context(raw, random.Random(seed + 2))), ("retract", lambda: fetch_retract(raw, random.Random(seed + 3))))
    failed = 0
    for name, step in steps:
        try:
            step()
        except Exception as e:  # noqa: BLE001  one source down must not lose the rest
            failed += 1
            print(f"  {name}: FAILED {type(e).__name__}: {str(e)[:200]}", flush=True)
    return 1 if failed else 0


# ---- parsing ----------------------------------------------------------------------------------------------------------

def parse_pubmed(xml: bytes) -> list[dict]:
    out = []
    for art in ET.fromstring(xml).iter("PubmedArticle"):
        mc = art.find("MedlineCitation")
        a = mc.find("Article") if mc is not None else None
        if a is None:
            continue
        title = a.find("ArticleTitle")
        parts = []
        for t in a.findall("Abstract/AbstractText"):
            txt = " ".join("".join(t.itertext()).split())
            parts.append(f"{t.get('Label')}: {txt}" if t.get("Label") else txt)
        year = a.findtext("Journal/JournalIssue/PubDate/Year") or (a.findtext("Journal/JournalIssue/PubDate/MedlineDate") or "")[:4]
        out.append({"pmid": mc.findtext("PMID"), "title": " ".join("".join(title.itertext()).split()) if title is not None else "",
                    "abstract": "\n".join(p for p in parts if p), "year": year, "journal": mc.findtext("MedlineJournalInfo/MedlineTA") or "",
                    "mesh": [d.text for d in mc.findall("MeshHeadingList/MeshHeading/DescriptorName")],
                    "types": [p.text for p in a.findall("PublicationTypeList/PublicationType")],
                    "corrections": [c.get("RefType") for c in mc.findall("CommentsCorrectionsList/CommentsCorrections")]})
    return out


def paper_state(p: dict) -> str:
    return f"Title: {p['title']}\nAbstract: {p['abstract']}"


def tokens(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


class BM25:
    def __init__(self, docs: dict):
        self.post, self.len = defaultdict(list), {}
        for i, text in docs.items():
            tf = Counter(tokens(text))
            self.len[i] = sum(tf.values())
            for t, f in tf.items():
                self.post[t].append((i, f))
        self.n = len(docs)
        self.avg = sum(self.len.values()) / max(1, self.n)

    def scores(self, query: str) -> dict:
        s: dict = defaultdict(float)
        for t in set(tokens(query)):
            p = self.post.get(t)
            if not p:
                continue
            idf = math.log(1 + (self.n - len(p) + 0.5) / (len(p) + 0.5))
            for i, f in p:
                s[i] += idf * f * 2.2 / (f + 1.2 * (0.25 + 0.75 * self.len[i] / self.avg))
        return s

    def search(self, query: str, k: int = 20) -> list:
        s = self.scores(query)
        return sorted(s, key=lambda i: (-s[i], str(i)))[:k]


# ---- 1. does this text support, contradict or not address this claim? -----------------------------------------------

def scifact_load(tar_path: Path) -> tuple[dict, list[dict]]:
    corpus, claims = {}, []
    with tarfile.open(tar_path) as tar:
        for m in tar.getmembers():
            name = Path(m.name).name
            if name not in ("corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl"):
                continue
            for line in tar.extractfile(m).read().decode().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if name == "corpus.jsonl":
                    corpus[str(r["doc_id"])] = r
                else:
                    claims.append(r)
    return corpus, claims


def doc_state(d: dict) -> str:
    return f"Title: {d['title']}\nAbstract: {' '.join(s.strip() for s in d['abstract'])}"


def scifact_items(corpus: dict, claims: list[dict], rng: random.Random, n: int, keep=lambda c: c["id"] % 2 == 0) -> list[dict]:
    """Even claim ids only; the odd ones are the routing source, so no claim is asked twice. (`keep` is for the training
    set, which takes the claims the eval does not ask about.)"""
    pools: dict = {"supports": [], "contradicts": [], "not_addressed": []}
    for c in claims:
        if not keep(c):
            continue
        if not c.get("evidence"):
            docs = [str(d) for d in c.get("cited_doc_ids", []) if str(d) in corpus]
            if docs:
                pools["not_addressed"].append((c["id"], c["claim"], docs[0]))
            continue
        for doc, sets in sorted(c["evidence"].items()):
            labels = {s["label"] for s in sets}
            if len(labels) == 1 and str(doc) in corpus:
                pools["supports" if labels == {"SUPPORT"} else "contradicts"].append((c["id"], c["claim"], str(doc)))
    out = []
    for i, (label, (cid, claim, doc)) in enumerate(take(rng, pools, n // 3)):
        out.append(choice(f"scifact-{i:04d}", "evidence", "scifact", doc_state(corpus[doc]), f'Claim: "{claim}" What does the abstract say about the claim?',
                          EVIDENCE_OPTIONS, label, rng, "human", meta={"claim_id": cid, "doc_id": doc}))
    return out


def pubmedqa_items(data: dict, rng: random.Random, n: int) -> list[dict]:
    pools: dict = defaultdict(list)
    for pmid, r in data.items():
        if r.get("final_decision") in ("yes", "no", "maybe"):
            pools[r["final_decision"]].append((pmid, r["QUESTION"], "\n".join(r["CONTEXTS"])))
    opts = [("yes", "Yes, according to the findings described"), ("no", "No, according to the findings described"),
            ("maybe", "The findings described do not settle it either way")]
    picked = take(rng, {k: pools[k] for k in ("yes", "no")}, int(n * 0.375)) + take(rng, {"maybe": pools["maybe"]}, n - 2 * int(n * 0.375))
    return [choice(f"pubmedqa-{i:04d}", "evidence", "pubmedqa", state, q, opts, label, rng, "human", meta={"pmid": pmid})
            for i, (label, (pmid, q, state)) in enumerate(picked)]


def healthver_items(rows: list[dict], rng: random.Random, n: int) -> list[dict]:
    name = {"Supports": "supports", "Refutes": "contradicts", "Neutral": "not_addressed"}
    pools: dict = defaultdict(list)
    for r in rows:
        if r.get("label") in name and len(r.get("evidence", "")) > 80:
            pools[name[r["label"]]].append((r["id"], r["claim"], r["evidence"]))
    return [choice(f"healthver-{i:04d}", "evidence", "healthver", f"Evidence: {ev}", f'Claim: "{claim}" What does the evidence say about the claim?',
                   EVIDENCE_OPTIONS, label, rng, "human", meta={"row": rid})
            for i, (label, (rid, claim, ev)) in enumerate(take(rng, pools, n // 3))]


# ---- 2. what experimental context is this evidence about? ------------------------------------------------------------

CONTEXT_QUESTIONS = {
    "human": ("Does this study report data from humans or human-derived material (including human cells or tissues)?",
              lambda m: "Humans" in m),
    "mouse": ("Does this study report data from mice (including mouse cells or tissues)?",
              lambda m: any(d == "Mice" or d.startswith("Mice,") for d in m)),
    "rat": ("Does this study report data from rats (including rat cells or tissues)?",
            lambda m: any(d == "Rats" or d.startswith("Rats,") for d in m)),
    "knockout": ("Did this study use knockout mice?", lambda m: "Mice, Knockout" in m),
}


def context_items(papers: list[dict], rng: random.Random, n: int) -> list[dict]:
    """Labels are the MeSH check tags NLM indexers gave the paper; a paper is asked each question at most once."""
    papers = [p for p in {p["pmid"]: p for p in papers}.values() if p["mesh"] and len(p["abstract"]) >= 400]
    out = []
    for q, (text, rule) in CONTEXT_QUESTIONS.items():
        pools = {True: [], False: []}
        for p in papers:
            pools[bool(rule(set(p["mesh"])))].append(p["pmid"])
        by = {p["pmid"]: p for p in papers}
        for label, pmid in take(rng, pools, n // (2 * len(CONTEXT_QUESTIONS))):
            out.append(noul(f"context-{len(out):04d}", "context", "pubmed_mesh", paper_state(by[pmid]), text,
                            "The study reports such data", "The study does not", label, "human", meta={"pmid": pmid, "question": q}))
    return out


# ---- 3. what does perturbing X do? (prior knowledge; no evidence in the state) --------------------------------------

def gene_table(gz_path: Path) -> dict:
    """Official protein-coding human genes: symbol -> {name, synonyms}."""
    genes = {}
    with gzip.open(gz_path, "rt", encoding="utf-8") as f:
        head = f.readline().lstrip("#").rstrip("\n").split("\t")
        ix = {h: i for i, h in enumerate(head)}
        for line in f:
            r = line.rstrip("\n").split("\t")
            if r[ix["type_of_gene"]] != "protein-coding" or r[ix["Nomenclature_status"]] != "O":
                continue
            syn = [] if r[ix["Synonyms"]] == "-" else r[ix["Synonyms"]].split("|")
            genes[r[ix["Symbol"]]] = {"name": r[ix["Full_name_from_nomenclature_authority"]], "synonyms": syn}
    return genes


def essential_items(ceg: list[str], neg: list[str], genes: dict, rng: random.Random, n: int) -> list[dict]:
    pools = {True: [g for g in ceg if g in genes], False: [g for g in neg if g in genes]}
    return [noul(f"essential-{i:04d}", "prior", "essential", f"Gene: {g} ({genes[g]['name']}), human",
                 "Is this gene essential for the proliferation of most human cell lines (a core fitness gene in CRISPR knockout screens)?",
                 "Knocking it out stops most cell lines growing", "Most cell lines grow without it", label, "outcome", meta={"gene": g})
            for i, (label, g) in enumerate(take(rng, pools, n // 2))]


def drugdir_items(pairs: dict, names: dict, rng: random.Random, n: int) -> list[dict]:
    pools: dict = {"lowers": [], "raises": []}
    for (mol, tgt), way in sorted(pairs.items()):
        m, t = names["molecule"].get(mol) or {}, names["target"].get(tgt) or {}
        if m.get("pref_name") and t.get("pref_name") and t.get("target_type") == "SINGLE PROTEIN":
            pools[way].append((m["pref_name"].title(), t["pref_name"], t.get("organism") or ""))
    opts = [("lowers", "It lowers the target's activity: an inhibitor, antagonist, blocker or negative modulator"),
            ("raises", "It raises the target's activity: an agonist, activator, opener or positive modulator")]
    return [choice(f"drugdir-{i:04d}", "prior", "drugdir", f"Drug: {drug}\nTarget: {target}" + (f" ({org})" if org else ""),
                   "What does this drug do to this target's activity?", opts, label, rng, "human", meta={"drug": drug, "target": target})
            for i, (label, (drug, target, org)) in enumerate(take(rng, pools, n // 2))]


def tfdir_items(rows: list[list[str]], rng: random.Random, n: int) -> list[dict]:
    """Pairs TRRUST records one way only, from at least two papers."""
    modes: dict = defaultdict(set)
    papers: dict = defaultdict(set)
    for tf, target, mode, pmids in rows:
        modes[(tf, target)].add(mode)
        papers[(tf, target)] |= set(pmids.split(";"))
    pools: dict = {"activates": [], "represses": []}
    for k, v in sorted(modes.items()):
        if len(v) == 1 and len(papers[k]) >= 2 and next(iter(v)) in ("Activation", "Repression"):
            pools["activates" if v == {"Activation"} else "represses"].append(k)
    opts = [("activates", "It activates the target gene's expression"), ("represses", "It represses the target gene's expression")]
    return [choice(f"tfdir-{i:04d}", "prior", "tfdir", f"Transcription factor: {tf}\nTarget gene: {target}\nSpecies: human",
                   "What does this transcription factor do to the expression of this target gene?", opts, label, rng, "human",
                   meta={"tf": tf, "target": target})
            for i, (label, (tf, target)) in enumerate(take(rng, pools, n // 2))]


# ---- 4. is this analysis valid for this design? (generated; the label is computed or set by the generator's rule) ---

def rank(rows: list[list]) -> int:
    m = [[Fraction(x) for x in r] for r in rows]
    r = 0
    for c in range(len(m[0]) if m else 0):
        p = next((i for i in range(r, len(m)) if m[i][c] != 0), None)
        if p is None:
            continue
        m[r], m[p] = m[p], m[r]
        for i in range(len(m)):
            if i != r and m[i][c] != 0:
                f = m[i][c] / m[r][c]
                m[i] = [a - f * b for a, b in zip(m[i], m[r])]
        r += 1
        if r == len(m):
            break
    return r


def estimable(samples: list[tuple[str, str]], a: str, b: str) -> bool:
    """Whether the difference b - a between two conditions can be estimated in a model with a term for the condition and
    a term for the batch, given (batch, condition) of every sample: the contrast is in the row space of the design."""
    conds, batches = sorted({c for _, c in samples}), sorted({x for x, _ in samples})
    cols = [("c", c) for c in conds[1:]] + [("b", x) for x in batches[1:]]
    design = [[1] + [int((c if k == "c" else bt) == v) for k, v in cols] for bt, c in samples]
    contrast = [0] + [(int(v == b) - int(v == a)) if k == "c" else 0 for k, v in cols]
    return rank(design) == rank(design + [contrast])


CONDITIONS = [("DMSO", "dexamethasone", "TNF"), ("wild-type", "knockout", "heterozygous"), ("untreated", "LPS", "IL-4"),
              ("sham", "injured", "injured + drug"), ("vehicle", "rapamycin", "torin"), ("control siRNA", "target siRNA", "mock")]
BATCHES = [("sequencing run", "run {}"), ("library prep date", "prep day {}"), ("processing batch", "batch {}"), ("flow cell", "FC{}"), ("plate", "plate {}")]


def confound_design(kind: str, rng: random.Random) -> list[tuple[int, int]]:
    """(batch index, condition index) per sample; conditions 0 and 1 are the two compared, 2 is a third arm."""
    cell = lambda b, c: [(b, c)] * rng.randint(2, 4)  # noqa: E731
    if kind == "pure":                      # every batch holds one condition
        nb = rng.choice([2, 2, 3, 4])
        which = [0, 1] + [rng.randint(0, 1) for _ in range(nb - 2)]
        return [s for b, c in enumerate(which) for s in cell(b, c)]
    if kind == "balanced":
        return [s for b in range(rng.choice([2, 3])) for c in (0, 1) for s in cell(b, c)]
    if kind == "bridge":                    # pure batches, and one batch that holds both
        return cell(0, 0) + cell(1, 1) + cell(2, 0) + cell(2, 1)
    if kind == "chain":                     # no batch holds both, but a third arm sits in both batches
        return cell(0, 0) + cell(0, 2) + cell(1, 1) + cell(1, 2)
    if kind == "broken_chain":              # the third arm sits with one condition only
        return cell(0, 0) + cell(0, 2) + cell(1, 1) + cell(2, 2)
    raise ValueError(kind)


def confound_items(rng: random.Random, n: int) -> list[dict]:
    kinds = ["pure", "balanced", "bridge", "chain", "broken_chain", "pure"]
    out = []
    while len(out) < n:
        kind = kinds[len(out) % len(kinds)]
        a, b, third = rng.choice(CONDITIONS)
        blabel, bfmt = rng.choice(BATCHES)
        design = confound_design(kind, rng)
        rng.shuffle(design)
        cond = {0: a, 1: b, 2: third}
        samples = [(bfmt.format(bt + 1), cond[c]) for bt, c in design]
        label = estimable(samples, a, b)
        sheet = "\n".join(f"S{i + 1:02d}\t{bt}\t{c}" for i, (bt, c) in enumerate(samples))
        out.append(noul(f"confound-{len(out):04d}", "validity", "confound", f"Sample sheet, one row per sample:\nsample\t{blabel}\tcondition\n{sheet}",
                        f"In a model with a term for condition and a term for {blabel}, can the difference between {b} and {a} be estimated from these samples?",
                        f"Yes: the comparison is not completely confounded with {blabel}", f"No: the comparison is completely confounded with {blabel}",
                        label, "computed", meta={"design": kind}))
    return out


UNITS = [("mice", "mouse", "cells"), ("donors", "donor", "organoids"), ("culture dishes", "dish", "fields of view"),
         ("patients", "patient", "tumour sections"), ("mice", "mouse", "neurons"), ("independent cultures", "culture", "replicate wells"),
         ("zebrafish", "fish", "hair cells")]
READOUTS = ["mitochondrial length", "calcium peak amplitude", "nuclear area", "marker intensity", "spine density", "migration speed"]
FLAWED = ["A t-test compared the {total} {sub} of each group (n = {total} per group).",
          "Each of the {sub} was treated as an independent observation in a Mann-Whitney test (n = {total} per group).",
          "Significance was assessed across all {sub} pooled within each group, {total} against {total}."]
SOUND = ["Values were averaged within each {one}, and the {k} per-{one} means of each group were compared (n = {k} per group).",
         "A linear mixed model was fitted with {one} as a random effect, so the test is between {higher} rather than between {sub}.",
         "The unit of analysis was the {one}: each {one}'s median over its {sub} was taken first (n = {k} per group)."]


def pseudorep_items(rng: random.Random, n: int) -> list[dict]:
    out = []
    for i in range(n):
        higher, one, sub = rng.choice(UNITS)
        k, m = rng.randint(3, 8), rng.choice([12, 20, 40, 75, 150, 300])
        flawed = i % 2 == 0
        fill = {"higher": higher, "one": one, "sub": sub, "k": k, "total": k * m}
        text = (f"A drug was given to {k} {higher} and vehicle to {k} others. From each {one}, {m} {sub} were measured for {rng.choice(READOUTS)}. "
                + rng.choice(FLAWED if flawed else SOUND).format(**fill))
        out.append(noul(f"pseudorep-{i:04d}", "validity", "pseudorep", text,
                        "Does this analysis treat measurements that are not independent as if they were independent replicates (pseudoreplication)?",
                        "Yes: the replicates counted are not independent", "No: the unit of analysis is the unit that was treated", flawed, "derived"))
    return out


LEAKY = ["The {g} genes most associated with {outcome} were chosen using all {s} samples. A classifier on those genes was then evaluated by {f}-fold cross-validation.",
         "Hyperparameters were tuned to maximise accuracy on the test set of {t} samples, and that accuracy is the one reported.",
         "The minority class was oversampled with synthetic samples across all {s} samples; the data were then split into training and test sets.",
         "Several biopsies were taken per patient, and the {s} biopsies were split at random into {f} folds, so a patient's biopsies fall in different folds.",
         "Expression was batch-corrected with {outcome} as a covariate on all {s} samples, then a classifier for {outcome} was cross-validated on the corrected values."]
CLEAN = ["Within each training fold, the {g} genes most associated with {outcome} were chosen; the held-out fold was used only to score the classifier ({f}-fold cross-validation, {s} samples).",
         "Hyperparameters were tuned by inner cross-validation on the training set; the test set of {t} samples was scored once, after tuning.",
         "The data were split into training and test sets first; the minority class was oversampled in the training set only.",
         "Several biopsies were taken per patient, and the {f} folds were made by patient, so all of a patient's biopsies fall in the same fold.",
         "The scaler and the {g}-gene filter were fitted on the training samples only and applied unchanged to the {t} test samples."]
OUTCOMES = ["treatment response", "relapse", "disease status", "survival beyond five years", "tumour subtype"]


def leakage_items(rng: random.Random, n: int) -> list[dict]:
    out = []
    for i in range(n):
        leaky = i % 2 == 0
        text = rng.choice(LEAKY if leaky else CLEAN).format(g=rng.choice([20, 50, 100, 500]), outcome=rng.choice(OUTCOMES),
                                                           s=rng.choice([48, 96, 120, 240]), f=rng.choice([5, 10]), t=rng.choice([24, 30, 60]))
        out.append(noul(f"leakage-{i:04d}", "validity", "leakage", text,
                        "Does this evaluation let information from the data used to score the model into building the model (leakage)?",
                        "Yes: the reported performance is contaminated", "No: the scoring data stayed out of model building", leaky, "derived"))
    return out


# ---- 5. is this number right? (generated; the label is computed) ------------------------------------------------------

def num(x) -> str:
    x = Fraction(x)
    return str(x.numerator) if x.denominator == 1 else f"{float(x):.2f}".rstrip("0").rstrip(".")


def clean(x: Fraction) -> bool:
    return (Fraction(x) * 100).denominator == 1


def numeric_case(kind: str, rng: random.Random) -> tuple[str, str, Fraction, list[Fraction]]:
    """(the values as text, the statement with {x} for the number, the right number, wrong numbers people arrive at)."""
    while True:
        if kind in ("mean", "median"):
            v = [rng.randint(1, 40) for _ in range(rng.randint(3, 6))]
            s = sorted(v)
            mean = Fraction(sum(v), len(v))
            med = Fraction(s[len(s) // 2]) if len(s) % 2 else Fraction(s[len(s) // 2 - 1] + s[len(s) // 2], 2)
            text = "Values: " + ", ".join(map(str, v))
            if kind == "mean":
                true, wrong, what = mean, [Fraction(sum(v)), Fraction(max(v)), med], "The mean of these values is {x}."
            else:
                true, wrong, what = med, [mean, Fraction(v[len(v) // 2]), Fraction(s[len(s) // 2 - 1])], "The median of these values is {x}."
        elif kind == "fold":
            c, f = rng.choice([2, 4, 5, 8, 10, 12, 20]), rng.choice([Fraction(3, 2), 2, Fraction(5, 2), 3, 4, Fraction(1, 2), Fraction(1, 4)])
            t = c * Fraction(f)
            text = f"Control mean: {num(c)}\nTreated mean: {num(t)}"
            true, wrong, what = Fraction(f), [Fraction(c) / t, t - c], "Treated is {x}-fold of control (treated divided by control)."
        elif kind == "percent":
            a, p = rng.choice([20, 25, 40, 50, 80, 200]), rng.choice([-60, -50, -25, -20, 20, 25, 50, 100, 150])
            b = a * Fraction(100 + p, 100)
            text = f"Before: {num(a)}\nAfter: {num(b)}"
            true, wrong, what = Fraction(p), [(b - a) / b * 100, Fraction(-p), b - a], "The change from before to after is {x} percent."
        elif kind == "count":
            t = rng.randint(8, 20)
            v = [rng.choice([t, rng.randint(t - 6, t + 6), rng.randint(t - 6, t + 6)]) for _ in range(rng.randint(6, 9))]
            above, at_least = sum(x > t for x in v), sum(x >= t for x in v)
            text = "Values: " + ", ".join(map(str, v)) + f"\nThreshold: {t}"
            true, wrong, what = Fraction(above), [Fraction(at_least), Fraction(above + 1), Fraction(max(0, above - 1))], "{x} of these values are above the threshold."
        elif kind == "pooled":
            na, nb, ma, mb = rng.randint(1, 6), rng.randint(1, 6), rng.randint(2, 30), rng.randint(2, 30)
            if ma == mb or na == nb:
                continue
            text = f"Donor A: {na} samples, mean {ma}\nDonor B: {nb} samples, mean {mb}"
            true, wrong, what = Fraction(na * ma + nb * mb, na + nb), [Fraction(ma + mb, 2), Fraction(ma + mb)], f"The mean over all {na + nb} samples is {{x}}."
        else:
            raise ValueError(kind)
        wrong = [w for w in wrong if clean(w) and w != true]
        if clean(true) and wrong:
            return text, what, true, wrong


def numeric_items(rng: random.Random, n: int) -> list[dict]:
    kinds = ["mean", "median", "fold", "percent", "count", "pooled"]
    out = []
    for i in range(n):
        kind, right = kinds[i % len(kinds)], (i // len(kinds)) % 2 == 0
        text, what, true, wrong = numeric_case(kind, rng)
        said = true if right else wrong[0]
        out.append(noul(f"numeric-{i:04d}", "numeric", "numeric", f"{text}\nStatement: {what.format(x=num(said))}", "Is the number in the statement correct for the values given?",
                        "The stated number is correct", "The stated number is wrong", right, "computed", probe="numeric",
                        meta={"kind": kind, "true": num(true), "said": num(said)}))
    return out


# ---- 6. are these the same thing, and which record bears on this? ----------------------------------------------------

CLONE = re.compile(r"^(DKFZ|FLJ|KIAA|MGC|LOC|HEL|HSPC|UNQ|PRO\d|PP\d|PIG\d|NY-|bA\d|dJ\d|C\d+orf)", re.I)


def alias_items(genes: dict, rng: random.Random, n: int) -> list[dict]:
    """A positive is a synonym with its official symbol; a negative is a synonym with the symbol of a sibling gene (same
    stem, another number). Only synonyms that belong to exactly one gene and are no gene's symbol are used."""
    owners: dict = defaultdict(set)
    for sym, g in genes.items():
        for s in g["synonyms"]:
            owners[s.upper()].add(sym)
    symbols = {s.upper() for s in genes}

    def good(alias: str, sym: str) -> bool:
        return (re.fullmatch(r"[A-Za-z][A-Za-z0-9-]{2,9}", alias) is not None and not CLONE.match(alias) and not re.search(r"\d{4}", alias)
                and alias.upper() not in symbols
                and owners[alias.upper()] == {sym} and alias.upper().replace("-", "") != sym.upper().replace("-", ""))

    stems: dict = defaultdict(list)
    for sym in genes:
        m = re.fullmatch(r"([A-Z]{2,})(\d+)[A-Z]?", sym)
        if m:
            stems[m.group(1)].append(sym)
    pools: dict = {True: [], False: []}
    for sym in sorted(genes):
        aliases = [a for a in genes[sym]["synonyms"] if good(a, sym)]
        if len(aliases) < 3:
            continue
        m = re.fullmatch(r"([A-Z]{2,})(\d+)[A-Z]?", sym)
        siblings = [s for s in stems.get(m.group(1), []) if s != sym] if m else []
        alias = aliases[rng.randrange(len(aliases))]
        pools[True].append((alias, sym))
        if siblings:
            pools[False].append((alias, siblings[rng.randrange(len(siblings))]))
    out = []
    used = set()
    for label, (alias, sym) in take(rng, pools, n):
        if alias in used or sum(1 for o in out if (o["label"] == "true") == label) >= n // 2:
            continue
        used.add(alias)
        out.append(noul(f"alias-{len(out):04d}", "same", "alias", f"Name A: {alias}\nName B: {sym}", "Do these two names refer to the same human gene?",
                        "They are names for the same gene", "They name different genes", label, "derived", meta={"alias": alias, "symbol": sym}))
    return out


def route_items(corpus: dict, claims: list[dict], rng: random.Random, n: int, options: int = 8, keep=lambda c: c["id"] % 2 == 1) -> list[dict]:
    """Odd claim ids only. One paper holds the claim's evidence; the rest are the nearest other papers by BM25. In a quarter
    of the items the evidence paper is left out, and the right answer is that none of the listed papers bears on the claim."""
    index = BM25({d: r["title"] + " " + " ".join(r["abstract"]) for d, r in corpus.items()})
    usable = [c for c in claims if keep(c) and len(c.get("evidence") or {}) == 1 and next(iter(c["evidence"])) in corpus]
    usable.sort(key=lambda c: c["id"])
    rng.shuffle(usable)
    out = []
    for c in usable[:n]:
        gold = str(next(iter(c["evidence"])))
        cited = {str(d) for d in c.get("cited_doc_ids", [])} | {gold}
        scores = index.scores(c["claim"])
        near = [d for d in sorted(scores, key=lambda d: (-scores[d], d)) if d not in cited][:options]
        none_fits = len(out) % 4 == 3
        docs = near[:options] if none_fits else [gold] + near[: options - 1]
        opts = [(d, clip(corpus[d]["title"] + ". " + corpus[d]["abstract"][0], 240)) for d in docs]
        opts.append(("none", "None of the listed papers reports evidence on this claim"))
        best = max(docs, key=lambda d: (scores.get(d, 0.0), d))
        item = choice(f"route-{len(out):04d}", "same", "route", f'Claim: "{c["claim"]}"', "Which of these papers reports evidence that bears on the claim?",
                      opts, "none" if none_fits else gold, rng, "human", probe="none_fits" if none_fits else None, meta={"claim_id": c["id"]})
        item["meta"]["bm25_pick"] = next(k for k, name in item["names"].items() if name == best)
        out.append(item)
    return out


# ---- 7. will this hold up? (the label is what happened later) --------------------------------------------------------

TRIAL_GIVEAWAY = re.compile(r"terminat|halt|stopp|withdrawn|withdrew|discontinu|closed early|prematurely|futility|suspend", re.I)


def trial_state(s: dict) -> str | None:
    p = s.get("protocolSection", {})
    d = p.get("designModule", {})
    info = d.get("designInfo", {})
    summary = " ".join((p.get("descriptionModule", {}).get("briefSummary") or "").split())
    title = p.get("identificationModule", {}).get("briefTitle") or ""
    if len(summary) < 120 or TRIAL_GIVEAWAY.search(summary + " " + title):
        return None
    inter = "; ".join(f"{i.get('type', '').lower()}: {i.get('name', '')}" for i in p.get("armsInterventionsModule", {}).get("interventions", [])[:6])
    design = "; ".join(f"{k}={v.lower()}" for k, v in (("allocation", info.get("allocation")), ("model", info.get("interventionModel")),
                                                      ("masking", (info.get("maskingInfo") or {}).get("masking")), ("purpose", info.get("primaryPurpose"))) if v)
    return "\n".join([f"Title: {title}", f"Phase: {', '.join(d.get('phases', [])).replace('PHASE', 'phase ').lower()}",
                      f"Conditions: {'; '.join(p.get('conditionsModule', {}).get('conditions', [])[:6])}", f"Interventions: {inter}", f"Design: {design}",
                      f"Lead sponsor type: {(p.get('sponsorCollaboratorsModule', {}).get('leadSponsor', {}).get('class') or '').lower()}",
                      f"Start: {(p.get('statusModule', {}).get('startDateStruct', {}).get('date') or '')[:4]}", f"Summary: {clip(summary, 1200)}"])


def trial_items(studies: dict, rng: random.Random, n: int) -> list[dict]:
    pools: dict = {True: [], False: []}
    for status, rows in studies.items():
        for s in rows:
            state = trial_state(s)
            if state:
                pools[status == "TERMINATED"].append((s["protocolSection"]["identificationModule"]["nctId"], state))
    return [noul(f"trial-{i:04d}", "holdup", "trial", state, "Was this trial stopped early, before it was completed?", "It was terminated early",
                 "It ran to completion", label, "outcome", meta={"nct": nct})
            for i, (label, (nct, state)) in enumerate(take(rng, pools, n // 2))]


def retract_items(retracted: list[dict], controls: list[dict], pairs: dict, rng: random.Random, n: int) -> list[dict]:
    """A retracted paper and a paper from the same journal and year that is not marked retracted; pairs stay together."""
    r_by, c_by = {p["pmid"]: p for p in retracted}, {p["pmid"]: p for p in controls}
    ok = []
    for r, c in sorted(pairs.items()):
        if r in r_by and c in c_by and usable_paper(r_by[r]) and usable_paper(c_by[c]) and "Retracted Publication" not in c_by[c]["types"] \
                and not {"RetractionIn", "ExpressionOfConcernIn"} & set(c_by[c]["corrections"]):
            ok.append((r, c))
    rng.shuffle(ok)
    out = []
    for r, c in ok[: n // 2]:
        for label, p in ((True, r_by[r]), (False, c_by[c])):
            out.append(noul(f"retract-{len(out):04d}", "holdup", "retract", paper_state(p), "Was this paper later retracted?", "It was retracted",
                            "It has not been retracted", label, "outcome", meta={"pmid": p["pmid"], "journal": p["journal"], "year": p["year"]}))
    return out


# ---- make -------------------------------------------------------------------------------------------------------------

def make(work: Path, seed: int) -> int:
    raw = work / "raw"
    items: list[dict] = []
    missing = []

    def add(source: str, build) -> None:
        try:
            got = build(random.Random(f"{seed}:{source}"))
        except FileNotFoundError as e:
            missing.append(f"{source}: {Path(e.filename).name} not fetched")
            return
        items.extend(got)
        print(f"  {source:10} {len(got):4} items", flush=True)

    scifact: dict = {}

    def sf():
        if not scifact:
            scifact["corpus"], scifact["claims"] = scifact_load(raw / "scifact/data.tar.gz")
        return scifact["corpus"], scifact["claims"]

    genes: dict = {}

    def gt():
        if not genes:
            genes.update(gene_table(raw / "geneinfo/Homo_sapiens.gene_info.gz"))
        return genes

    def lines(rel):
        return [l.split("\t") for l in (raw / rel).read_text().splitlines() if l.strip()]

    def xmls(folder, pattern):
        files = sorted((raw / folder).glob(pattern))
        if not files:
            raise FileNotFoundError(2, "missing", str(raw / folder / pattern))
        return [p for f in files for p in parse_pubmed(f.read_bytes())]

    def trials():
        files = sorted((raw / "ctgov").glob("*.json"))
        if not files:
            raise FileNotFoundError(2, "missing", str(raw / "ctgov/TERMINATED_0.json"))
        got: dict = defaultdict(list)
        for f in files:
            got[f.name.split("_")[0]] += json.loads(f.read_text()).get("studies", [])
        return got

    add("scifact", lambda r: scifact_items(*sf(), r, N["scifact"]))
    add("pubmedqa", lambda r: pubmedqa_items(json.loads((raw / "pubmedqa/ori_pqal.json").read_text()), r, N["pubmedqa"]))
    add("healthver", lambda r: healthver_items(list(csv.DictReader(io.StringIO((raw / "healthver/healthver_dev.csv").read_text()))), r, N["healthver"]))
    add("context", lambda r: context_items(xmls("pubmed_context", "q*.xml"), r, N["context"]))
    add("essential", lambda r: essential_items([l[0] for l in lines("essential/CEGv2.txt")[1:]], [l[0] for l in lines("essential/NEGv1.txt")[1:]], gt(), r, N["essential"]))
    add("drugdir", lambda r: drugdir_items(chembl_pairs(json.loads((raw / "chembl/mechanisms.json").read_text())),
                                           json.loads((raw / "chembl/names.json").read_text()), r, N["drugdir"]))
    add("tfdir", lambda r: tfdir_items([l for l in lines("trrust/trrust_rawdata.human.tsv") if len(l) == 4], r, N["tfdir"]))
    add("confound", lambda r: confound_items(r, N["confound"]))
    add("pseudorep", lambda r: pseudorep_items(r, N["pseudorep"]))
    add("leakage", lambda r: leakage_items(r, N["leakage"]))
    add("numeric", lambda r: numeric_items(r, N["numeric"]))
    add("alias", lambda r: alias_items(gt(), r, N["alias"]))
    add("route", lambda r: route_items(*sf(), r, N["route"]))
    add("trial", lambda r: trial_items(trials(), r, N["trial"]))
    add("retract", lambda r: retract_items(xmls("pubmed_retract", "retracted.xml"), xmls("pubmed_retract", "controls.xml"),
                                           json.loads((raw / "pubmed_retract/pairs.json").read_text()), r, N["retract"]))

    work.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items)
    (work / "items.jsonl").write_text(text)
    sources: dict = defaultdict(lambda: {"n": 0, "labels": Counter()})
    for i in items:
        s = sources[i["source"]]
        s["n"] += 1
        s["family"], s["type"], s["label_source"] = i["family"], i["type"], i["label_source"]
        name = i["names"][i["label"]] if i["type"] == "choice" else i["label"]
        s["labels"]["a listed paper" if i["source"] == "route" and name != "none" else name] += 1
    manifest = {"seed": seed, "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "items": len(items),
                "items_sha256": hashlib.sha256(text.encode()).hexdigest(), "sources": {k: {**v, "labels": dict(v["labels"])} for k, v in sources.items()},
                "raw": {str(f.relative_to(raw)): {"bytes": f.stat().st_size, "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
                        for f in sorted(raw.rglob("*")) if f.is_file()} if raw.is_dir() else {}, "missing": missing}
    (work / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(f"{len(items)} items -> {work / 'items.jsonl'}")
    for m in missing:
        print("  MISSING", m)
    return 0


INDEX = Path(__file__).resolve().parent / "items-index.jsonl"


def index_row(item: dict) -> dict:
    """An item without anyone's text: what it is, its label, and the identifiers of what it was built from (a PMID, a
    trial, a claim, a gene). Enough to score recorded answers and to say which records a dated sample drew. The state,
    the question and the options' words stay in the work folder."""
    row = {k: item.get(k) for k in ("id", "family", "source", "type", "label", "label_source", "probe", "meta")}
    row["instructions"] = ""
    if item["type"] == "choice":
        row["options"], row["names"] = [[k, ""] for k, _ in item["options"]], item["names"]
    else:
        row["criteria"] = {"true": "", "false": ""}
    return row


def write_index(work: Path, out: Path = INDEX) -> int:
    items = [json.loads(l) for l in (work / "items.jsonl").read_text().splitlines() if l.strip()]
    out.write_text("".join(json.dumps(index_row(i), ensure_ascii=False) + "\n" for i in items))
    print(f"{len(items)} items indexed -> {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["fetch", "make", "index"])
    ap.add_argument("--work", default=str(WORK))
    ap.add_argument("--seed", type=int, default=SEED)
    a = ap.parse_args(argv)
    if a.cmd == "index":
        return write_index(Path(a.work))
    return fetch(Path(a.work), a.seed) if a.cmd == "fetch" else make(Path(a.work), a.seed)


if __name__ == "__main__":
    sys.exit(main())
