"""A small biology reader: a biomedical encoder trained to answer the eval's kinds of question.

    export BIODECIDE_READER_HOME=/path/with/room      # the encoder, a venv with torch and transformers, and the trained runs
    PY=$BIODECIDE_READER_HOME/venv/bin/python         # torch and transformers are not in the repository's environment
    $PY bench/biodecide/bd_reader.py train --name all
    $PY bench/biodecide/bd_reader.py train --name no-healthver --without healthver
    $PY bench/biodecide/bd_reader.py answer --name all
    python3 bench/biodecide/bd_reader.py report                          # no model needed

    E=$BIODECIDE_READER_HOME/ModernBERT-base-zeroshot-v2.0               # the same encoder, already trained on entailment
    $PY bench/biodecide/bd_reader.py train --name nli-zero --base $E --epochs 0      # as it comes: only a temperature is fitted
    $PY bench/biodecide/bd_reader.py train --name nli-all --base $E
    $PY bench/biodecide/bd_reader.py probe --name nli-zero               # the claim alone as the hypothesis
    python3 bench/biodecide/bd_reader.py compare                         # the two starts side by side; no model needed

A request is a state, a question and its options, as for any decision model. Each option is read together with the
question and the state in one pass of the encoder and gets one number; the softmax over a question's options is the
answer. So the order of the options cannot change it, and a question may have any number of them.

A base that already has an entailment head keeps it. The text is then read first and the question with its option
second, as that head was trained to read a premise and a hypothesis, and an option's number is the log-odds that it is
entailed.

It is trained on `bd_train.py`'s questions (none of the eval's items) and is not asked the families a table or a
computation answers: gene synonyms, arithmetic, and the generated design questions. One temperature, fitted on the
held-back tenth of the training questions, scales every answer: a request does not say what family it belongs to.
Rows go to `bench/results/biodecide/reader/<name>.jsonl` in `bd_ask.py`'s shape.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bd_ask  # noqa: E402

TRAIN = bd_ask.WORK / "train" / "items.jsonl"
ROWS = bd_ask.RESULTS / "reader"
#: where the encoder and the trained runs are kept: several gigabytes, so it is named by the machine, not the repository
HOME = Path(os.environ.get("BIODECIDE_READER_HOME") or bd_ask.WORK / "reader")
BASE = HOME / "BioClinical-ModernBERT-base"
#: sources left to a table or to code, which the reader is neither trained on nor asked
NOT_READ = {"alias", "numeric", "confound", "pseudorep", "leakage"}
SEED = 20261118


def sequences(item: dict) -> list[tuple[str, str, str]]:
    """(key, the question with one option, the state) for each option the encoder reads. A yes/no question is read
    once, with its yes: the number it gets is weighed against a fixed zero for no."""
    opts = [("true", item["criteria"]["true"])] if item["type"] == "noul" else [(k, d) for k, d in item["options"]]
    return [(k, f"{item['instructions']}\n{d}", item["state"]) for k, d in opts]


def keys_of(item: dict) -> list[str]:
    return ["true", "false"] if item["type"] == "noul" else [k for k, _ in item["options"]]


def batches(items: list[dict], budget: int, max_len: int, rng: random.Random | None = None) -> list[list[dict]]:
    """Questions of like length together, so little of a batch is padding; `budget` bounds sequences times tokens."""
    def size(i: dict) -> int:
        return min(max_len, (len(i["state"]) + len(i["instructions"]) + 80) // 3)
    order = list(items)
    if rng:
        rng.shuffle(order)
        order = [i for k in range(0, len(order), 512) for i in sorted(order[k: k + 512], key=size)]
    else:
        order.sort(key=size)
    out, cur, seqs, longest = [], [], 0, 0
    for i in order:
        n = 1 if i["type"] == "noul" else len(i["options"])
        if cur and (seqs + n) * max(longest, size(i)) > budget:
            out.append(cur)
            cur, seqs, longest = [], 0, 0
        cur.append(i)
        seqs += n
        longest = max(longest, size(i))
    if cur:
        out.append(cur)
    if rng:
        rng.shuffle(out)
    return out


def entail_index(id2label: dict | None) -> int | None:
    """Which output of an entailment-trained head says "entailed", or None for a head with no such output."""
    for k, v in (id2label or {}).items():
        if str(v).lower() == "entailment":
            return int(k)
    return None


class Reader:
    def __init__(self, path: Path, max_len: int = 512, device: str | None = None, half: bool = False, pooling: str | None = None):
        import torch
        from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(str(path))
        self.entail = entail_index(AutoConfig.from_pretrained(str(path)).id2label)
        extra = {"classifier_pooling": pooling} if pooling else {}             # a saved run carries its own
        if self.entail is None:
            extra["num_labels"] = 1                                            # no entailment head to keep: one new output
        # 32-bit weights whatever the file holds: a published encoder may be stored in 16 bits, which cannot be trained as it is
        self.model = AutoModelForSequenceClassification.from_pretrained(str(path), use_safetensors=True, dtype=torch.float32, **extra).to(self.device)
        self.max_len, self.half = max_len, half

    def logits(self, batch: list[dict]):
        """One row of option scores per question, padded with -inf where a question has fewer options."""
        torch = self.torch
        seqs = [sequences(i) for i in batch]
        asked, state = [a for s in seqs for _, a, _ in s], [b for s in seqs for _, _, b in s]
        if self.entail is None:
            enc = self.tok(asked, state, truncation="only_second", max_length=self.max_len, padding=True, return_tensors="pt").to(self.device)
        else:                                                # premise, then hypothesis; the longer of the two gives way
            enc = self.tok(state, asked, truncation="longest_first", max_length=self.max_len, padding=True, return_tensors="pt").to(self.device)
        with torch.autocast(device_type=self.device, dtype=torch.float16, enabled=self.half):
            raw = self.model(**enc).logits
        flat = self.entailed(raw.float())
        keys = [keys_of(i) for i in batch]
        out = torch.full((len(seqs), max(len(k) for k in keys)), float("-inf"), device=self.device)
        at = 0
        for q, (i, s) in enumerate(zip(batch, seqs)):
            out[q, : len(s)] = flat[at: at + len(s)]
            if i["type"] == "noul":
                out[q, 1] = 0.0
            at += len(s)
        return out, keys

    def entailed(self, raw):
        """One number a sequence: the head's single output, or the log-odds of "entailed" against its other outputs."""
        if self.entail is None:
            return raw.squeeze(-1)
        rest = [j for j in range(raw.shape[-1]) if j != self.entail]
        return raw[:, self.entail] - self.torch.logsumexp(raw[:, rest], dim=-1)

    def gold(self, batch: list[dict], keys: list[list[str]]):
        return self.torch.tensor([ks.index(i["label"]) for i, ks in zip(batch, keys)], device=self.device)

    def score(self, items: list[dict], budget: int) -> list[tuple[dict, list[str], list[float]]]:
        """(item, keys, option scores) for each item, no gradients."""
        self.model.eval()
        out = []
        with self.torch.no_grad():
            for batch in batches(items, budget, self.max_len):
                lg, keys = self.logits(batch)
                for i, ks, row in zip(batch, keys, lg.tolist()):
                    out.append((i, ks, row[: len(ks)]))
        return out


def answer_name(i: dict) -> str:
    """The right answer by what it says, not by its key; for routing, a listed paper or none."""
    if i["type"] != "choice":
        return i["label"]
    name = i["names"][i["label"]]
    return "a listed paper" if i["source"] == "route" and name != "none" else name


def label_weights(items: list[dict], cap: float = 6.0) -> dict:
    """(source, answer) -> a weight that gives every answer of a source the same say in the loss, however rare it is
    there. Without it the reader learns each source's mix of answers before it learns to read (the first runs never
    said "contradicts" or "maybe")."""
    n: dict = defaultdict(lambda: defaultdict(int))
    for i in items:
        n[i["source"]][answer_name(i)] += 1
    return {(s, a): min(cap, sum(c.values()) / (len(c) * k)) for s, c in n.items() for a, k in c.items()}


def softmax(xs: list[float], t: float = 1.0) -> list[float]:
    m = max(xs)
    e = [math.exp((x - m) / t) for x in xs]
    return [x / sum(e) for x in e]


def nll(scored: list, t: float = 1.0) -> float:
    return -sum(math.log(max(softmax(row, t)[ks.index(i["label"])], 1e-12)) for i, ks, row in scored) / max(1, len(scored))


def fit_temperature(scored: list) -> float:
    """The one number that makes the held-back questions' probabilities as likely as they can be."""
    return min((round(0.3 + 0.05 * k, 2) for k in range(95)), key=lambda t: nll(scored, t))


def by_source(scored: list) -> dict:
    out: dict = defaultdict(lambda: [0, 0])
    for i, ks, row in scored:
        out[i["source"]][0] += ks[max(range(len(row)), key=row.__getitem__)] == i["label"]
        out[i["source"]][1] += 1
    return {s: round(a / n, 4) for s, (a, n) in sorted(out.items())}


def train(a) -> int:
    import torch
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    items = [json.loads(l) for l in TRAIN.read_text().splitlines() if l.strip()]
    items = [i for i in items if i["source"] not in set(a.without or []) and (not a.only or i["family"] in a.only or i["source"] in a.only)]
    if a.limit:
        rng.shuffle(items)
        items = items[: a.limit]
    fit, dev = [i for i in items if i["split"] == "train"], [i for i in items if i["split"] == "dev"]
    run = Path(a.runs) / a.name
    run.mkdir(parents=True, exist_ok=True)
    headed = entail_index(json.loads((Path(a.base) / "config.json").read_text()).get("id2label")) is not None
    reader = Reader(Path(a.base), a.max_len, half=not a.full_precision, pooling=a.pooling or (None if headed else "cls"))   # a trained head keeps its own pooling
    model = reader.model
    steps = a.epochs * len(batches(fit, a.budget, a.max_len, random.Random(0)))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    warm = max(1, int(0.06 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
    meta = {"name": a.name, "without": a.without or [], "only": a.only or [], "base": Path(a.base).name, "max_len": a.max_len, "lr": a.lr, "epochs": a.epochs, "seed": a.seed,
            "train": len(fit), "dev": len(dev), "device": reader.device, "half": reader.half, "pooling": model.config.classifier_pooling, "entailment_head": headed, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "history": []}
    print(f"{a.name}: {len(fit)} questions to train on, {len(dev)} held back, {steps} steps on {reader.device}", flush=True)
    weight = label_weights(fit)
    step, best, t0, seen = 0, None, time.time(), 0

    def mark(epoch: int, running: list) -> None:
        """Score the held-back questions, fit the temperature, and keep the model if it is the best so far."""
        nonlocal best
        scored = reader.score(dev, a.budget * 2)
        temp = fit_temperature(scored)
        entry = {"epoch": epoch, "train_loss": round(sum(running) / len(running), 4) if running else None, "temperature": temp, "dev_nll": round(nll(scored, temp), 4),
                 "dev_correct": by_source(scored), "minutes": round((time.time() - t0) / 60, 1)}
        meta["history"].append(entry)
        print(f"  epoch {epoch}: {json.dumps(entry)}", flush=True)
        if best is None or entry["dev_nll"] < best:
            best = entry["dev_nll"]
            model.save_pretrained(str(run), safe_serialization=True)
            reader.tok.save_pretrained(str(run))
            meta.update(kept_epoch=epoch, temperature=temp)
        (run / "meta.json").write_text(json.dumps({**meta, "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}, indent=1))

    if a.epochs == 0:
        mark(0, [])                                          # the base as it comes: nothing is trained, a temperature is fitted
    for epoch in range(a.epochs):
        model.train()
        running = []
        for batch in batches(fit, a.budget, a.max_len, rng):
            lg, keys = reader.logits(batch)
            w = torch.tensor([weight[(i["source"], answer_name(i))] for i in batch], device=reader.device)
            loss = (torch.nn.functional.cross_entropy(lg, reader.gold(batch, keys), reduction="none") * w).sum() / w.sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            running.append(loss.item())
            seen += sum(len(k) for k in keys)
            step += 1
            if step % 25 == 0 and reader.device == "mps":
                torch.mps.empty_cache()                      # the pool grows with every new batch shape until the machine has none left
            if step % a.log == 0:
                print(f"  step {step}/{steps} loss {sum(running[-a.log:]) / len(running[-a.log:]):.3f}  {seen / (time.time() - t0):.0f} sequences a second", flush=True)
        mark(epoch + 1, running)
    print(f"{a.name}: kept epoch {meta['kept_epoch']}, temperature {meta['temperature']}, {round((time.time() - t0) / 60, 1)} minutes -> {run}", flush=True)
    return 0


def answer(a) -> int:
    run = Path(a.runs) / a.name
    meta = json.loads((run / "meta.json").read_text())
    reader = Reader(run, meta["max_len"], half=meta.get("half", False))
    items = [i for i in bd_ask.load_items() if i["source"] not in NOT_READ]
    out = ROWS / f"{a.name}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    scored = reader.score(items, a.budget * 2)
    with open(out, "w") as f:
        for i, ks, row in scored:
            p = softmax(row, meta["temperature"])
            probs = dict(zip(ks, (round(x, 6) for x in p)))
            pick, conf = bd_ask.top(probs)
            f.write(json.dumps({"item": i["id"], "variant": "base", "model": f"reader-{a.name}", "backend": "reader", "label": i["label"], "probs": probs,
                                "pick": pick, "confidence": conf, "cost_usd": 0.0, "seconds": round((time.time() - t0) / len(scored), 4),
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
    right = sum(max(range(len(row)), key=row.__getitem__) == ks.index(i["label"]) for i, ks, row in scored)
    print(f"{a.name}: {len(scored)} eval questions answered in {time.time() - t0:.0f} s, {right} right -> {out}")
    return 0


CLAIM = re.compile(r'^Claim: "(.*)" What does', re.S)
PROBED = ("scifact", "healthver")


def probe(a) -> int:
    """An entailment head asked in its own form: the text as the premise and the claim alone as the hypothesis, with no
    question and no options. It gives one number a claim, so it can rank claims but not choose among three answers."""
    import torch
    run = Path(a.runs) / a.name
    meta = json.loads((run / "meta.json").read_text())
    reader = Reader(run, meta["max_len"], half=meta.get("half", False))
    if reader.entail is None:
        print(f"{a.name} has no entailment head to ask")
        return 2
    items = [i for i in bd_ask.load_items() if i["source"] in PROBED]
    rows = []
    reader.model.eval()
    with torch.no_grad():
        for k in range(0, len(items), 16):
            batch = items[k: k + 16]
            enc = reader.tok([i["state"] for i in batch], [CLAIM.match(i["instructions"]).group(1) for i in batch], truncation="longest_first",
                             max_length=reader.max_len, padding=True, return_tensors="pt").to(reader.device)
            with torch.autocast(device_type=reader.device, dtype=torch.float16, enabled=reader.half):
                raw = reader.model(**enc).logits
            rows += [{"item": i["id"], "source": i["source"], "answer": i["names"][i["label"]], "entailed": round(x, 4)}
                     for i, x in zip(batch, reader.entailed(raw.float()).tolist())]
    out = ROWS / f"probe-{a.name}.json"
    out.write_text("[\n" + ",\n".join(json.dumps(r) for r in rows) + "\n]\n")
    for s in PROBED:
        got = [r for r in rows if r["source"] == s]
        print(f"{s}: {len(got)} claims; a supported one above another {auroc([(r['entailed'], r['answer'] == 'supports') for r in got]):.2f}, "
              f"a contradicted one above another {auroc([(r['entailed'], r['answer'] == 'contradicts') for r in got]):.2f}")
    print(f"-> {out}")
    return 0


# ---- report: no model needed -------------------------------------------------------------------------------------------

HOSTED = ["liquid-d1-ultra", "google-gemini-decision-1", "baseten-mammoth-1", "perplexity-pplx-decider-v1.3-free"]


def auroc(pairs: list[tuple[float, bool]]) -> float | None:
    """How often a yes is scored above a no; it does not move with how many of each a test holds."""
    pos, neg = [s for s, y in pairs if y], [s for s, y in pairs if not y]
    if not pos or not neg:
        return None
    return sum((p > q) + 0.5 * (p == q) for p in pos for q in neg) / (len(pos) * len(neg))


def stats(rows: dict, ids: list[str]) -> dict:
    got = [rows[(i, "base")] for i in ids if (i, "base") in rows]
    if not got:
        return {}
    pairs = [(r["confidence"], r["pick"] == r["label"]) for r in got]
    yes = [(r["probs"]["true"], r["label"] == "true") for r in got if "true" in r["probs"]]
    return {"n": len(got), "acc": sum(r for _, r in pairs) / len(got), "ece": bd_ask.ece(pairs), "auroc": auroc(yes) if len(yes) == len(got) else None}


def held_out(runs: dict, name: str) -> dict:
    """source -> the rows of the run trained without it: `no-<source>` beside `all`, `nli-no-<source>` beside `nli-all`."""
    prefix = name[: -len("all")] + "no-" if name.endswith("all") else name + "-no-"
    return {n[len(prefix):]: rows for n, rows in runs.items() if n.startswith(prefix)}


def answer_auroc(rows: dict, items: list[dict], name: str) -> float | None:
    """How often a question whose answer is `name` gives that answer more probability than a question whose answer is another."""
    pairs = []
    for i in items:
        r = rows.get((i["id"], "base"))
        key = next((k for k, v in (i.get("names") or {}).items() if v == name), None)
        if r and key:
            pairs.append((r["probs"][key], i["label"] == key))
    return auroc(pairs) if len(pairs) == len(items) and items else None


RANKED = [("scifact", "supports"), ("scifact", "contradicts"), ("healthver", "supports"), ("healthver", "contradicts"), ("pubmedqa", "yes"), ("pubmedqa", "no")]
EVIDENCE = ("healthver", "pubmedqa", "scifact")


def sign_test(only_first: int, only_second: int) -> float:
    """Exact two-sided sign test on the questions one answered rightly and the other did not."""
    n, k = only_first + only_second, min(only_first, only_second)
    return 1.0 if not n else min(1.0, 2 * sum(math.comb(n, j) for j in range(k + 1)) / 2 ** n)


def paired(first: dict, second: dict, ids: list[str]) -> dict:
    """Two sets of rows on the questions both answered: how many each got right, and how many only one of them did."""
    both = [(first[(i, "base")], second[(i, "base")]) for i in ids if (i, "base") in first and (i, "base") in second]
    hit = [(x["pick"] == x["label"], y["pick"] == y["label"]) for x, y in both]
    only1, only2 = sum(p and not q for p, q in hit), sum(q and not p for p, q in hit)
    return {"n": len(hit), "first": sum(p for p, _ in hit), "second": sum(q for _, q in hit), "only_first": only1, "only_second": only2,
            "p": sign_test(only1, only2)}


def averaged(first: dict, second: dict) -> dict:
    """item -> a row whose probabilities are the plain mean of two rows' probabilities, each summing to one. No number is fitted."""
    out = {}
    for key in first.keys() & second.keys():
        x, y = first[key], second[key]
        if not x.get("probs") or not y.get("probs"):
            continue
        sx, sy = sum(x["probs"].values()), sum(y["probs"].values())
        probs = {k: (x["probs"][k] / sx + y["probs"].get(k, 0.0) / sy) / 2 for k in sorted(x["probs"])}
        pick = max(sorted(probs), key=probs.get)
        out[key] = {"label": x["label"], "probs": probs, "pick": pick, "confidence": probs[pick]}
    return out


def compare(a) -> int:
    """The reader from a plain biomedical encoder beside the one from an encoder already trained on entailment."""
    items = [i for i in bd_ask.load_items(text=False) if i["source"] not in NOT_READ]
    hosted = {m: bd_ask.load_rows(bd_ask.RESULTS / f"{m}.jsonl") for m in HOSTED}
    runs = {p.stem: bd_ask.load_rows(p) for p in sorted(ROWS.glob("*.jsonl"))}
    first, second, raw = runs.get(a.first) or {}, runs.get(a.second) or {}, runs.get(a.untrained) or {}
    held1, held2 = held_out(runs, a.first), held_out(runs, a.second)
    sources = sorted({i["source"] for i in items}, key=lambda s: (bd_ask.FAMILIES.index(next(i["family"] for i in items if i["source"] == s)), s))
    groups = [(s, [i["id"] for i in items if i["source"] == s]) for s in sources]
    fams = [(f"**{f}**", [i["id"] for i in items if i["family"] == f]) for f in bd_ask.FAMILIES if any(i["family"] == f for i in items)]
    fams.append(("**all the reader is asked**", [i["id"] for i in items]))

    def cell(s: dict, key: str = "acc") -> str:
        return "-" if not s or s.get(key) is None else (f"{100 * s[key]:.0f}" if key == "acc" else f"{s[key]:.2f}")

    def num(x) -> str:
        return "-" if x is None else f"{x:.2f}"

    hosted_head = " | ".join(f"`{m}`" for m in HOSTED)
    L = ["Correct, percent. `plain` is the reader trained from a biomedical encoder with no entailment training; `entailment` starts from the same "
         "kind of encoder already trained on entailment. `held out` is that reader trained without the source at all. `untrained` is the "
         "entailment encoder as it comes, with only a temperature fitted.", "",
         "| source | asked | plain | plain, held out | untrained | entailment | entailment, held out | " + hosted_head + " |", "|---|---|---|---|---|---|---|" + "---|" * len(HOSTED)]
    for name, ids in groups + fams:
        L.append(f"| {name} | {len(ids)} | {cell(stats(first, ids))} | {cell(stats(held1[name], ids)) if name in held1 else '-'} | {cell(stats(raw, ids))} | "
                 f"{cell(stats(second, ids))} | {cell(stats(held2[name], ids)) if name in held2 else '-'} | " + " | ".join(cell(stats(hosted[m], ids)) for m in HOSTED) + " |")
    L += ["", "Calibration error of the top answer (0 is perfect).", "", "| family | plain | untrained | entailment | " + hosted_head + " |", "|---|---|---|---|" + "---|" * len(HOSTED)]
    for name, ids in fams:
        L.append(f"| {name} | {cell(stats(first, ids), 'ece')} | {cell(stats(raw, ids), 'ece')} | {cell(stats(second, ids), 'ece')} | "
                 + " | ".join(cell(stats(hosted[m], ids), 'ece') for m in HOSTED) + " |")
    probe_file = ROWS / f"probe-{a.untrained}.json"
    probed = json.loads(probe_file.read_text()) if probe_file.exists() else []
    L += ["", "Ranking, which does not move with how many of each answer a test holds: how often a question with this answer gives it more probability "
          "than a question with another answer (0.50 is a coin). `claim alone` asks the untrained entailment encoder in its own form, the text as "
          "premise and the claim as hypothesis, and counts how often a claim with this answer is scored as more entailed than another; for "
          "`contradicts` a good reader is far below 0.50 there.", "",
          "| source, answer | plain | plain, held out | untrained | untrained, claim alone | entailment | entailment, held out | " + hosted_head + " |",
          "|---|---|---|---|---|---|---|" + "---|" * len(HOSTED)]
    for s, name in RANKED:
        its = [i for i in items if i["source"] == s]
        alone = [(r["entailed"], r["answer"] == name) for r in probed if r["source"] == s]
        L.append(f"| {s}, {name} | {num(answer_auroc(first, its, name))} | {num(answer_auroc(held1[s], its, name)) if s in held1 else '-'} | {num(answer_auroc(raw, its, name))} | "
                 f"{num(auroc(alone)) if alone else '-'} | {num(answer_auroc(second, its, name))} | {num(answer_auroc(held2[s], its, name)) if s in held2 else '-'} | "
                 + " | ".join(num(answer_auroc(hosted[m], its, name)) for m in HOSTED) + " |")
    wrong = [i for i in items if all((i["id"], "base") in hosted[m] and hosted[m][(i["id"], "base")]["pick"] != i["label"] for m in HOSTED)]

    def right(rows: dict, ids: list[str]) -> int:
        return sum((i, "base") in rows and rows[(i, "base")]["pick"] == rows[(i, "base")]["label"] for i in ids)

    L += ["", f"The {len(wrong)} of these questions that all four hosted models get wrong: how many each reader gets right.", "",
          "| source | all four wrong | plain | entailment | entailment, held out |", "|---|---|---|---|---|"]
    for s in sources:
        w = [i["id"] for i in wrong if i["source"] == s]
        if w:
            L.append(f"| {s} | {len(w)} | {right(first, w)} | {right(second, w)} | {right(held2[s], w) if s in held2 else '-'} |")
    ids = [i["id"] for i in wrong]
    L.append(f"| **all** | {len(ids)} | {right(first, ids)} | {right(second, ids)} | - |")

    everything = [i["id"] for i in items]
    of = {s: ids for s, ids in groups}
    evidence = [i for s in EVIDENCE for i in of.get(s, [])]
    rest = [i for i in everything if i not in set(evidence)]
    best = HOSTED[0]
    pairs = [("plain, then entailment: all asked", first, second, everything), ("evidence", first, second, evidence), ("everything else", first, second, rest)]
    pairs += [(s, first, second, of[s]) for s in sources if s not in EVIDENCE]
    pairs += [(f"held out, plain then entailment: {s}", held1[s], held2[s], of[s]) for s in EVIDENCE if s in held1 and s in held2]
    pairs += [(f"untrained, then entailment held out: {s}", raw, held2[s], of[s]) for s in EVIDENCE if s in held2]
    pairs += [(f"entailment held out, then trained on the source: {s}", held2[s], second, of[s]) for s in EVIDENCE if s in held2]
    pairs += [(f"entailment, then `{best}`: all asked", second, hosted[best], everything), (f"entailment, then `{best}`: evidence", second, hosted[best], evidence)]
    pairs += [(f"entailment, then `{best}`: {s}", second, hosted[best], of[s]) for s in EVIDENCE if s in of]
    L += ["", "Question by question. Each row sets two readers on the same questions: how many each got right, how many only one of them did, and an "
          "exact two-sided sign test on those. The tests are many and not corrected for their number.", "",
          "| the first, then the second | asked | first right | second right | only the first | only the second | p |", "|---|---|---|---|---|---|---|"]
    for name, x, y, ids in pairs:
        d = paired(x, y, ids)
        if d["n"]:
            p = "<0.001" if d["p"] < 0.001 else f"{d['p']:.3f}"
            L.append(f"| {name} | {d['n']} | {d['first']} | {d['second']} | {d['only_first']} | {d['only_second']} | {p} |")

    L += ["", "A hosted model alone → the plain mean of its probabilities and the entailment reader's, with no number fitted. Correct, percent; the "
          "calibration error of the mean is in brackets.", "", "| hosted model | " + " | ".join(EVIDENCE) + " | evidence | all the reader is asked |", "|---|" + "---|" * (len(EVIDENCE) + 2)]
    for m in HOSTED:
        mean = averaged(hosted[m], second)
        cells = []
        for ids in [of.get(s, []) for s in EVIDENCE] + [evidence, everything]:
            ids = [i for i in ids if (i, "base") in mean]
            alone, both = stats(hosted[m], ids), stats(mean, ids)
            cells.append(f"{100 * alone['acc']:.1f} → {100 * both['acc']:.1f} ({both['ece']:.2f})" if alone and both else "-")
        L.append(f"| `{m}` | " + " | ".join(cells) + " |")
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text)
    return 0


def report(a) -> int:
    items = [i for i in bd_ask.load_items(text=False) if i["source"] not in NOT_READ]
    hosted = {m: bd_ask.load_rows(bd_ask.RESULTS / f"{m}.jsonl") for m in HOSTED}
    runs = {p.stem: bd_ask.load_rows(p) for p in sorted(ROWS.glob("*.jsonl"))}
    if not runs:
        print("no reader rows yet")
        return 0
    main = runs.get(a.run) or {}
    held = held_out(runs, a.run)
    sources = sorted({i["source"] for i in items}, key=lambda s: (bd_ask.FAMILIES.index(next(i["family"] for i in items if i["source"] == s)), s))
    groups = [(s, [i["id"] for i in items if i["source"] == s]) for s in sources]
    groups += [(f"**{f}**", [i["id"] for i in items if i["family"] == f]) for f in bd_ask.FAMILIES if any(i["family"] == f for i in items)]
    groups.append(("**all the reader is asked**", [i["id"] for i in items]))

    def cell(s: dict, key: str = "acc") -> str:
        return "-" if not s or s.get(key) is None else (f"{100 * s[key]:.0f}" if key == "acc" else f"{s[key]:.2f}")

    L = ["Correct, percent. `held out` is a reader trained without that source at all; `reader` has seen other items of every source.", "",
         "| source | asked | reader | held out | " + " | ".join(f"`{m}`" for m in HOSTED) + " |", "|---|---|---|---|" + "---|" * len(HOSTED)]
    for name, ids in groups:
        src = name if name in held else None
        L.append(f"| {name} | {len(ids)} | {cell(stats(main, ids))} | {cell(stats(held[src], ids)) if src else '-'} | "
                 + " | ".join(cell(stats(hosted[m], ids)) for m in HOSTED) + " |")
    L += ["", "Calibration error of the top answer (0 is perfect).", "", "| family | reader | " + " | ".join(f"`{m}`" for m in HOSTED) + " |", "|---|---|" + "---|" * len(HOSTED)]
    for name, ids in groups[len(sources):]:
        L.append(f"| {name} | {cell(stats(main, ids), 'ece')} | " + " | ".join(cell(stats(hosted[m], ids), 'ece') for m in HOSTED) + " |")
    yn = [(s, ids) for s, ids in groups[: len(sources)] if next(i for i in items if i["id"] == ids[0])["type"] == "noul"]
    L += ["", "Yes/no sources: how often a yes is scored above a no (0.50 is a coin; this does not move with how many of each the test holds).", "",
          "| source | reader | held out | " + " | ".join(f"`{m}`" for m in HOSTED) + " |", "|---|---|---|" + "---|" * len(HOSTED)]
    for s, ids in yn:
        L.append(f"| {s} | {cell(stats(main, ids), 'auroc')} | {cell(stats(held[s], ids), 'auroc') if s in held else '-'} | "
                 + " | ".join(cell(stats(hosted[m], ids), 'auroc') for m in HOSTED) + " |")
    wrong = [i for i in items if all((i["id"], "base") in hosted[m] and hosted[m][(i["id"], "base")]["pick"] != i["label"] for m in HOSTED)]
    L += ["", f"The {len(wrong)} of these questions that all four hosted models get wrong: how many the reader gets right.", "",
          "| source | all four wrong | reader right | held-out reader right |", "|---|---|---|---|"]
    for s in sources:
        w = [i["id"] for i in wrong if i["source"] == s]
        if w:
            right = lambda rows: sum((i, "base") in rows and rows[(i, "base")]["pick"] == rows[(i, "base")]["label"] for i in w)   # noqa: E731
            L.append(f"| {s} | {len(w)} | {right(main)} | {right(held[s]) if s in held else '-'} |")
    ids = [i["id"] for i in wrong]
    L.append(f"| **all** | {len(ids)} | {sum((i, 'base') in main and main[(i, 'base')]['pick'] == main[(i, 'base')]['label'] for i in ids)} | - |")
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--without", nargs="*", help="sources left out of training altogether")
    t.add_argument("--base", default=str(BASE))
    t.add_argument("--epochs", type=int, default=4, help="0 trains nothing and keeps the base as it comes, with a fitted temperature")
    t.add_argument("--lr", type=float, default=5e-5)
    t.add_argument("--max-len", type=int, default=512)
    t.add_argument("--budget", type=int, default=6000, help="sequences times tokens in a training batch")
    t.add_argument("--full-precision", action="store_true", help="32-bit activations; half precision is a third faster on this machine")
    t.add_argument("--only", nargs="*", help="train on these families or sources only")
    t.add_argument("--pooling", choices=["cls", "mean"], help="what the score is read from: the first token (the default for a base with no "
                   "entailment head), or the mean of all; a base with an entailment head keeps the one it was trained with")
    t.add_argument("--seed", type=int, default=SEED)
    t.add_argument("--limit", type=int, help="only this many questions (a smoke run)")
    t.add_argument("--log", type=int, default=50)
    n = sub.add_parser("answer")
    n.add_argument("--name", required=True)
    n.add_argument("--budget", type=int, default=6000)
    b = sub.add_parser("probe", help="ask an entailment head in its own form: the claim alone as the hypothesis")
    b.add_argument("--name", required=True)
    for p in (t, n, b):
        p.add_argument("--runs", default=str(HOME / "runs"))
    c = sub.add_parser("compare", help="the plain start and the entailment start side by side; no model needed")
    c.add_argument("--first", default="all")
    c.add_argument("--second", default="nli-all")
    c.add_argument("--untrained", default="nli-zero")
    c.add_argument("--out")
    r = sub.add_parser("report")
    r.add_argument("--run", default="all", help="the reader trained on every source")
    r.add_argument("--out")
    a = ap.parse_args(argv)
    return {"train": train, "answer": answer, "probe": probe, "report": report, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
