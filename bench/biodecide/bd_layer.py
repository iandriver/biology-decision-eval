"""A layer around a decision model: a check where a computation or a table answers, a fitted offset where one is known.

    python3 bench/biodecide/bd_layer.py evaluate     # the layer over each recorded model, on the eval
    python3 bench/biodecide/bd_layer.py pilot        # the same on the 2026-11-17 pilot, another builder's cases
    python3 bench/biodecide/bd_layer.py grade        # offsets on the bench's own grading job
    python3 bench/biodecide/bd_layer.py fit --model liquid-d1-ultra     # write a calibration for later use
    python3 bench/biodecide/bd_layer.py combine      # do several models together beat the best one?
    python3 bench/biodecide/bd_layer.py offsets      # what does an offset per answer, fitted per source, add?

`Layer.decide` takes a question (its kind, state, wording and named answers) and answers in one of three ways, and
says which: a check (`bd_checks.py`) when it can compute or look the answer up; the model with the offsets fitted for
that kind of question; or the model as it is. Every command here reads recorded rows and asks no model. Everything
fitted is fitted on one half of the questions and scored on the other. Standard library only.

`offsets` gives each source a number per answer and one temperature: p'(answer) is proportional to
exp(log p(answer) / T + b[answer]). It is fitted on half of a source's questions (5 random halvings, both ways), so
it has seen labelled questions of that kind, as a trained model has. It says nothing about a kind of question with
no labelled examples.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import random
import string
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bd_ask  # noqa: E402
import bd_checks  # noqa: E402

DECIDERS = ["liquid-d1-ultra", "google-gemini-decision-1", "baseten-mammoth-1", "perplexity-pplx-decider-v1.3-free", "typesafe-jev-1.14", "typesafe-jev-1.13",
            "perplexity-pplx-decider-flash-v1.2"]
LARGE = DECIDERS[:4]
#: sources whose answers have the same names in every question, so an offset per answer means something
NAMED = ["healthver", "pubmedqa", "scifact", "pubmed_mesh", "retract", "trial", "essential", "drugdir", "tfdir"]
SPLITS = 5
PILOT = HERE / "pilot_v1"
CHECKED = ("design", "aggregation", "perturbation")                        # the pilot's families a check answers
GRADED = bd_ask.RESULTS / "bench-tasks"
CALIBRATIONS = bd_ask.RESULTS / "calibration"
#: what a check's answer is given: it can still have misread a layout
SURE = 0.99


def answers(model: str) -> dict:
    """item -> (probability of each key, the right key), for the questions as first asked."""
    out = {}
    path = bd_ask.RESULTS / f"{model}.jsonl"
    for (iid, var), r in bd_ask.load_rows(path).items():
        if var == "base" and r.get("probs"):
            s = sum(r["probs"].values())
            out[iid] = ({k: v / s for k, v in r["probs"].items()}, r["label"])
    return out


def measure(preds: list[tuple[dict, str]]) -> tuple[float, float]:
    """(share right, calibration error) of (probabilities, right answer) pairs."""
    pairs = [(max(p.values()), max(sorted(p), key=p.get) == y) for p, y in preds]
    return sum(r for _, r in pairs) / len(pairs), bd_ask.ece(pairs)


# ---- combine -----------------------------------------------------------------------------------------------------------

def pool(group: list[dict], t: float = 1.0) -> dict:
    keys = sorted(group[0])
    p = [max(sum(g.get(k, 0.0) for g in group) / len(group), 1e-9) ** (1 / t) for k in keys]
    return dict(zip(keys, (x / sum(p) for x in p)))


def combine(a) -> int:
    items = {i["id"]: i for i in bd_ask.load_items(text=False)}
    P = {m: answers(m) for m in DECIDERS}
    ids = [i for i in items if all(i in P[m] for m in DECIDERS)]
    label = {i: P[DECIDERS[0]][i][1] for i in ids}
    fam = {i: items[i]["family"] for i in ids}
    fold, seen = {}, collections.Counter()
    for i in ids:
        fold[i] = seen[items[i]["source"]] % 2
        seen[items[i]["source"]] += 1
    families = bd_ask.FAMILIES

    def nll(pred: dict, which: list) -> float:
        return -sum(math.log(max(pred[i][label[i]], 1e-9)) for i in which) / max(1, len(which))

    def crossfit(choose) -> dict:
        pred = {}
        for held in (0, 1):
            for f in families:
                rule = choose([i for i in ids if fold[i] != held and fam[i] == f])
                pred.update({i: rule(i) for i in ids if fold[i] == held and fam[i] == f})
        return pred

    def best_single(fit):
        m = min(DECIDERS, key=lambda m: nll({i: P[m][i][0] for i in fit}, fit))
        return lambda i: P[m][i][0]

    def best_group(fit):
        ranked = sorted(DECIDERS, key=lambda m: nll({i: P[m][i][0] for i in fit}, fit))
        k, t = min(((k, t) for k in range(1, len(DECIDERS) + 1) for t in (0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0)),
                   key=lambda kt: nll({i: pool([P[m][i][0] for m in ranked[:kt[0]]], kt[1]) for i in fit}, fit))
        return lambda i: pool([P[m][i][0] for m in ranked[:k]], t)

    rows = [(f"`{DECIDERS[0]}` alone", {i: P[DECIDERS[0]][i][0] for i in ids}),
            ("the mean of the four large models", {i: pool([P[m][i][0] for m in LARGE]) for i in ids}),
            ("the mean of all seven", {i: pool([P[m][i][0] for m in DECIDERS]) for i in ids}),
            ("per family, the best model, chosen on the other half", crossfit(best_single)),
            ("per family, the best group and temperature, chosen on the other half", crossfit(best_group))]
    L = [f"Correct, percent, on the {len(ids)} questions all seven decision models answered.", "",
         "| predictor | " + " | ".join(families) + " | all | calibration error |", "|---|" + "---|" * (len(families) + 2)]
    for name, pred in rows:
        by = [measure([(pred[i], label[i]) for i in ids if fam[i] == f])[0] for f in families]
        acc, e = measure([(pred[i], label[i]) for i in ids])
        L.append(f"| {name} | " + " | ".join(f"{100 * x:.0f}" for x in by) + f" | {100 * acc:.1f} | {e:.3f} |")
    right = {m: {i for i in ids if max(sorted(P[m][i][0]), key=P[m][i][0].get) == label[i]} for m in DECIDERS}
    some = set().union(*right.values())
    L.append("| some model of the seven is right (no router can beat this) | "
             + " | ".join(f"{100 * sum(i in some for i in ids if fam[i] == f) / sum(fam[i] == f for i in ids):.0f}" for f in families)
             + f" | {100 * len(some) / len(ids):.1f} | - |")
    none = [i for i in ids if not any(i in right[m] for m in LARGE)]
    same = sum(len({max(sorted(P[m][i][0]), key=P[m][i][0].get) for m in LARGE}) == 1 for i in none)
    conf = [max(pool([P[m][i][0] for m in LARGE]).values()) for i in none]
    by_source = collections.Counter(items[i]["source"] for i in none)
    L += ["", f"The four large models are all wrong on {len(none)} questions; on {same} of them all four give the same wrong answer "
          f"(mean pooled confidence {sum(conf) / len(conf):.2f}). By source: " + ", ".join(f"{s} {n}" for s, n in by_source.most_common()) + "."]
    print("\n".join(L) + "\n")
    return 0


# ---- offsets -----------------------------------------------------------------------------------------------------------

def shift(p: dict, b: dict, t: float) -> dict:
    z = {c: math.log(max(v, 1e-6)) / t + b.get(c, 0.0) for c, v in p.items()}
    m = max(z.values())
    e = {c: math.exp(v - m) for c, v in z.items()}
    return {c: v / sum(e.values()) for c, v in e.items()}


def fit(rows: list[tuple[dict, str]]) -> tuple[dict, float]:
    """The offsets and temperature that make the right answers of `rows` most likely; a search along one at a time."""
    classes = sorted({c for p, _ in rows for c in p})
    b, t = {c: 0.0 for c in classes}, 1.0

    def loss(b: dict, t: float) -> float:
        return -sum(math.log(max(shift(p, b, t)[y], 1e-9)) for p, y in rows) / len(rows)
    best = loss(b, t)
    for _ in range(4):
        for step in (1.0, 0.3, 0.1):
            for c in classes[1:]:                              # the first answer's offset stays at zero
                for d in (-step, step):
                    while True:
                        trial = {**b, c: b[c] + d}
                        got = loss(trial, t)
                        if got >= best - 1e-6:
                            break
                        b, best = trial, got
            for f in (0.8, 1.25):
                while 0.2 < t * f < 8:
                    got = loss(b, t * f)
                    if got >= best - 1e-6:
                        break
                    t, best = t * f, got
    return b, t


def by_name(items: dict, model: str) -> dict:
    """item -> (probability of each answer by its name, the right answer's name), for the sources in NAMED."""
    out = {}
    for iid, (p, y) in answers(model).items():
        i = items[iid]
        if i["source"] in NAMED:
            name = (lambda k: i["names"][k]) if i["type"] == "choice" else (lambda k: k)
            out[iid] = ({name(k): v for k, v in p.items()}, name(y))
    return out


def crossfitted(data: dict, ids: list[str], source: str, splits: int = SPLITS) -> list[tuple[dict, str]]:
    out = []
    for seed in range(splits):
        order = list(ids)
        random.Random(f"{source}:{seed}").shuffle(order)       # never by position: retract's ids alternate yes and no
        halves = [order[0::2], order[1::2]]
        for held in (0, 1):
            b, t = fit([data[i] for i in halves[1 - held]])
            out += [(shift(data[i][0], b, t), data[i][1]) for i in halves[held]]
    return out


def offsets(a) -> int:
    items = {i["id"]: i for i in bd_ask.load_items(text=False)}
    models = LARGE + [m for m in a.also or []]
    L = ["Correct, percent: as recorded → with an offset per answer and a temperature, fitted per source on the other half of its questions.", "",
         "| model | " + " | ".join(NAMED) + " | these nine, as recorded | with offsets | calibration error, before and after |", "|---|" + "---|" * (len(NAMED) + 3)]
    for m in models:
        data = by_name(items, m)
        cells, before, after = [], [], []
        for s in NAMED:
            ids = sorted(i for i in data if items[i]["source"] == s)
            if not ids:
                cells.append("-")
                continue
            raw, fitted = [data[i] for i in ids], crossfitted(data, ids, s)
            cells.append(f"{100 * measure(raw)[0]:.0f} → {100 * measure(fitted)[0]:.0f}")
            before += raw * SPLITS
            after += fitted
        (a0, e0), (a1, e1) = measure(before), measure(after)
        L.append(f"| `{m}` | " + " | ".join(cells) + f" | {100 * a0:.1f} | {100 * a1:.1f} | {e0:.3f}, {e1:.3f} |")
    print("\n".join(L) + "\n")
    return 0


# ---- the layer ---------------------------------------------------------------------------------------------------------

def question(item: dict, kind: str | None = None) -> dict:
    """An eval or pilot item as the layer takes a question: its answers by name, not by shuffled key."""
    answers_ = {"true": item["criteria"]["true"], "false": item["criteria"]["false"]} if item["type"] == "noul" \
        else {item["names"][k]: d for k, d in item["options"]}
    return {"id": item["id"], "kind": kind or item["source"], "state": item["state"], "instructions": item["instructions"], "answers": answers_}


def right_name(item: dict) -> str:
    return item["label"] if item["type"] == "noul" else item["names"][item["label"]]


def named(item: dict, probs: dict) -> dict:
    return dict(probs) if item["type"] == "noul" else {item["names"][k]: v for k, v in probs.items()}


def holds_as(holds: bool, names: list[str]) -> str | None:
    """A check says whether the claim holds; this is that answer in the question's own names, where it has such."""
    for yes, no in (("true", "false"), ("supports", "contradicts")):
        if yes in names and no in names:
            return yes if holds else no
    return None


class Calibration:
    """kind of question -> the offsets and temperature fitted for it. A kind it has not seen is left alone."""

    def __init__(self, kinds: dict | None = None):
        self.kinds = kinds or {}

    @classmethod
    def fitted(cls, rows: dict, least: int = 20) -> "Calibration":
        """`rows`: kind -> [(probability of each named answer, the right answer)]. A kind with fewer than `least`
        labelled questions is not fitted."""
        kinds = {}
        for kind, got in rows.items():
            if len(got) >= least:
                b, t = fit(got)
                kinds[kind] = {"offsets": b, "temperature": t, "fitted_on": len(got)}
        return cls(kinds)

    def apply(self, kind: str | None, probs: dict) -> dict:
        k = self.kinds.get(kind)
        return shift(probs, k["offsets"], k["temperature"]) if k else probs

    def save(self, path: Path, **about) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({**about, "kinds": self.kinds}, indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> "Calibration":
        return cls(json.loads(path.read_text())["kinds"])


class Layer:
    """`model` is any function from a question to a probability for each of its named answers."""

    def __init__(self, model, calibration: Calibration | None = None, tables: dict | None = None, checks: bool = True):
        self.model, self.calibration, self.tables, self.checks = model, calibration or Calibration(), tables or {}, checks

    def decide(self, q: dict) -> dict:
        names = list(q["answers"])
        got = bd_checks.check(q["state"], q["instructions"], self.tables) if self.checks else None
        name = holds_as(got[1], names) if got else None
        if name:
            rest = (1 - SURE) / (len(names) - 1)
            probs, by = {n: SURE if n == name else rest for n in names}, "check:" + got[0]
        else:
            probs, by = self.model(q), "model"
            if q.get("kind") in self.calibration.kinds:
                probs, by = self.calibration.apply(q["kind"], probs), "model+offsets"
        pick = max(sorted(probs), key=probs.get)
        return {"probs": probs, "pick": pick, "confidence": probs[pick], "by": by}


def hosted(model: str, backend: str, key: str):
    """A live model for a `Layer`: one decisions request a question (`bd_ask.decide`). It spends what the model costs."""
    def ask(q: dict) -> dict:
        names = list(q["answers"])
        if set(names) == {"true", "false"}:
            v = {"type": "noul", "instructions": q["instructions"], "criteria": {"true": q["answers"]["true"], "false": q["answers"]["false"]}}
            keys = {"true": "true", "false": "false"}
        else:
            keys = dict(zip(string.ascii_lowercase, names))
            v = {"type": "choice", "instructions": q["instructions"], "criteria": {k: q["answers"][n] for k, n in keys.items()}}
        d = bd_ask.decide(backend, model, q["state"], {"q": v}, key)
        r = bd_ask.read_answer(d, v) if "error" not in d else d
        if "error" in r:
            raise RuntimeError(str(r["error"])[:300])
        return {keys[k]: p for k, p in r["probs"].items()}
    return ask


def halves(ids: list[str], name: str, seed: int, unit=lambda i: i) -> list[list[str]]:
    """Two random halves of `ids`; ids sharing a `unit` (a case with several versions) stay together."""
    units = sorted({unit(i) for i in ids})
    random.Random(f"{name}:{seed}").shuffle(units)
    first = set(units[0::2])
    return [[i for i in ids if unit(i) in first], [i for i in ids if unit(i) not in first]]


def crossfit_layer(items: dict, rows: dict, kinds: list[str], kind_of, tables: dict, unit=lambda i: i, checks: bool = True) -> list[dict]:
    """The layer's answer to every item, `SPLITS` times over: each time the offsets for a kind are fitted on one random
    half of its questions and used on the other. -> [{id, probs, right, by}]"""
    out = []
    raw = lambda q: rows[q["id"]]                                          # noqa: E731
    for seed in range(SPLITS):
        for kind in sorted({kind_of(i) for i in items.values()}):
            ids = sorted(i for i in items if kind_of(items[i]) == kind and i in rows)
            parts = halves(ids, kind, seed, unit) if kind in kinds else [ids, []]
            for held in (0, 1):
                fit_on = [(rows[i], right_name(items[i])) for i in parts[1 - held]] if kind in kinds else []
                layer = Layer(raw, Calibration.fitted({kind: fit_on}), tables, checks)
                for i in parts[held]:
                    got = layer.decide(question(items[i], kind))
                    out.append({"id": i, "probs": got["probs"], "right": right_name(items[i]), "by": got["by"]})
    return out


def evaluate(a) -> int:
    items = {i["id"]: i for i in bd_ask.load_items()}
    tables = bd_checks.tables(bd_ask.WORK / "raw")
    fam = lambda i: items[i]["family"]                                       # noqa: E731
    L = ["Correct, percent: the model as recorded → the layer around it. The layer answers the computed and looked-up questions with a check, fits an offset per answer "
         "for each named source on the other half of that source's questions, and leaves the rest to the model.", "",
         "| model | " + " | ".join(bd_ask.FAMILIES) + " | all | calibration error | answered by |", "|---|" + "---|" * (len(bd_ask.FAMILIES) + 3)]
    for m in a.models or LARGE:
        rows = {i: named(items[i], p) for i, (p, _) in answers(m).items() if i in items}
        got = crossfit_layer(items, rows, NAMED, lambda i: i["source"], tables)
        base = [(rows[i], right_name(items[i])) for i in rows]
        cells = []
        for f in bd_ask.FAMILIES:
            b = measure([x for x, i in zip(base, rows) if fam(i) == f])[0]
            l = measure([(g["probs"], g["right"]) for g in got if fam(g["id"]) == f])[0]
            cells.append(f"{100 * b:.0f} → {100 * l:.0f}")
        (b, be), (l, le) = measure(base), measure([(g["probs"], g["right"]) for g in got])
        by = collections.Counter(g["by"].split(":")[0] for g in got)
        L.append(f"| `{m}` | " + " | ".join(cells) + f" | {100 * b:.1f} → {100 * l:.1f} | {be:.3f} → {le:.3f} | "
                 + ", ".join(f"{k} {v // SPLITS}" for k, v in sorted(by.items())) + " |")
    print("\n".join(L) + "\n")
    return 0


def pilot(a) -> int:
    """The 960-question pilot, which another builder wrote and labelled: the checks have not been fitted to it, and the
    offsets are fitted per family on half its cases (a case's eight versions stay together) and used on the other half."""
    if not (PILOT / "frozen_v2" / "items.jsonl").exists():
        raise SystemExit(f"{PILOT} is not in this checkout: the pilot is another builder's work and is kept apart")
    items = {i["id"]: i for i in map(json.loads, (PILOT / "frozen_v2" / "items.jsonl").read_text().splitlines())}
    case = lambda i: items[i]["meta"]["case"]                                # noqa: E731
    families = sorted({i["family"] for i in items.values()})
    size = collections.Counter(i["family"] for i in items.values())
    L = ["Correct, percent, on the pilot: as recorded → with the checks → with the checks and an offset per family.", "",
         "| model | " + " | ".join(f"{x} ({size[x]})" for x in CHECKED) + f" | all {len(items)} | calibration error | "
         + " | ".join(f"{x} pairs both right" for x in CHECKED) + " |", "|---|" + "---|" * (2 * len(CHECKED) + 2)]
    alone = []
    for f in sorted((PILOT / "results_v2").glob("*.jsonl")):
        rows = {}
        for r in map(json.loads, f.read_text().splitlines()):
            if r.get("probs") and r["item"] in items:
                rows[r["item"]] = named(items[r["item"]], r["probs"])
        base = {i: (rows[i], right_name(items[i])) for i in rows}
        only = Layer(lambda q: rows[q["id"]])
        checked = {i: (only.decide(question(items[i], items[i]["family"]))["probs"], right_name(items[i])) for i in rows}
        full = crossfit_layer(items, rows, families, lambda i: i["family"], {}, unit=case)

        def acc(got: dict, family: str | None = None) -> float:
            return measure([v for i, v in got.items() if family is None or items[i]["family"] == family])[0]

        def acc_full(family: str | None = None) -> float:
            return measure([(g["probs"], g["right"]) for g in full if family is None or items[g["id"]]["family"] == family])[0]

        def pairs(got: dict, family: str) -> str:
            ok = lambda i: max(sorted(got[i][0]), key=got[i][0].get) == got[i][1]                  # noqa: E731
            cases = sorted({case(i) for i in got if items[i]["family"] == family})
            return f"{sum(ok(c + '-explicit') and ok(c + '-decisive_change') for c in cases)} of {len(cases)}"
        right = collections.Counter(items[i]["probe"] for i, (p, t) in base.items() if items[i]["family"] == "perturbation" and max(sorted(p), key=p.get) == t)
        alone.append(f"`{f.stem}` " + ", ".join(f"{v} {right[v]}" for v in sorted({i["probe"] for i in items.values()})))
        cell = lambda fam_: f"{100 * acc(base, fam_):.0f} → {100 * acc(checked, fam_):.0f} → {100 * acc_full(fam_):.0f}"   # noqa: E731
        L.append(f"| `{f.stem}` | " + " | ".join(cell(x) for x in CHECKED) + f" | {100 * acc(base):.1f} → {100 * acc(checked):.1f} → {100 * acc_full():.1f} | "
                 f"{measure(list(base.values()))[1]:.3f} → {measure(list(checked.values()))[1]:.3f} → {measure([(g['probs'], g['right']) for g in full])[1]:.3f} | "
                 + " | ".join(f"{pairs(base, x)} → {pairs(checked, x)}" for x in CHECKED) + " |")
    said, half = collections.Counter(), collections.Counter()
    for i in items.values():
        got = bd_checks.check(i["state"], i["instructions"])
        truth = right_name(i)
        what = "left to the model" if got is None else "right" if holds_as(got[1], ["supports", "contradicts"]) == truth else "wrong"
        said[(i["family"], what, truth)] += 1
        if i["family"] == "perturbation":
            half[(i["meta"]["split"], what, truth)] += 1
    L += ["", "What the checks did on the pilot's questions: " + "; ".join(f"{f}: {n} {what} (label {t})" for (f, what, t), n in sorted(said.items())
                                                                         if what != "left to the model" or f in CHECKED) + ". Every other family was left to the model.",
          "", "The direction check was written from the pilot's discovery cases; its confirmation cases were not read until it was fixed. By half: "
          + "; ".join(f"{s}: {n} {what} (label {t})" for (s, what, t), n in sorted(half.items())) + ".",
          "", "The models' own answers to the direction questions, right of 10 by version: " + "; ".join(alone) + "."]
    print("\n".join(L) + "\n")
    return 0


def grade(a) -> int:
    """The bench's second-grader job: does an offset fitted on half the recorded answers bring a decision model's
    verdicts closer to the substring grader's on the other half?"""
    L = ["Grading 352 recorded answers (1,122 yes/no decisions): agreement with the substring grader, as recorded → with an offset fitted on the other half of the answers.", "",
         "| grader | facts judged as the substring grader judged them | whole answers passed or failed as it did | answers passed (substring: 271) |", "|---|---|---|---|"]
    files = sorted(GRADED.glob("grade-*.jsonl"))
    graders = [("hosted Jev 1.13", files[0], "hosted")] + [(f"`{f.stem[6:]}`", f, "local") for f in files] if files else []
    for label, f, field in graders:
        rows = {tuple(r["key"]): r for r in map(json.loads, f.read_text().splitlines())}
        ids = sorted(rows)

        def decisions(k, kind):
            r = rows[k]
            truth = r["truth"][kind] or [None] * len(r[field][kind])
            return [({"true": min(max(p, 1e-6), 1 - 1e-6), "false": 1 - min(max(p, 1e-6), 1 - 1e-6)}, None if t is None else "true" if t else "false")
                    for p, t in zip(r[field][kind], truth)]

        def score(cal: Calibration, which: list) -> tuple[int, int, int, int, int]:
            fact_ok = fact_n = ans_ok = passed = 0
            for k in which:
                c = [(cal.apply("checks", p), t) for p, t in decisions(k, "checks")]
                fb = [(cal.apply("forbid", p), t) for p, t in decisions(k, "forbid")]
                for p, t in c + fb:
                    if t is not None:
                        fact_n += 1
                        fact_ok += (p["true"] >= 0.5) == (t == "true")
                ok = all(p["true"] >= 0.5 for p, _ in c) and not any(p["true"] >= 0.5 for p, _ in fb)
                passed += ok
                ans_ok += ok == rows[k]["truth"]["pass"]
            return fact_ok, fact_n, ans_ok, passed, len(which)
        raw = score(Calibration(), ids)
        tot = [0, 0, 0, 0, 0]
        for seed in range(SPLITS):
            parts = halves(ids, "grade", seed)
            for held in (0, 1):
                cal = Calibration.fitted({kind: [d for k in parts[1 - held] for d in decisions(k, kind) if d[1] is not None] for kind in ("checks", "forbid")})
                tot = [x + y for x, y in zip(tot, score(cal, parts[held]))]
        L.append(f"| {label} | {100 * raw[0] / raw[1]:.1f}% → {100 * tot[0] / tot[1]:.1f}% | {100 * raw[2] / raw[4]:.1f}% → {100 * tot[2] / tot[4]:.1f}% | "
                 f"{raw[3]} → {tot[3] / SPLITS:.0f} |")
    print("\n".join(L) + "\n")
    return 0


def fit_cmd(a) -> int:
    """A calibration fitted on every recorded answer of one model to the named sources: for use on new questions of
    those kinds, not for scoring these."""
    items = {i["id"]: i for i in bd_ask.load_items(text=False)}
    rows: dict = collections.defaultdict(list)
    for i, (p, _) in answers(a.model).items():
        if i in items and items[i]["source"] in NAMED:
            rows[items[i]["source"]].append((named(items[i], p), right_name(items[i])))
    cal = Calibration.fitted(rows)
    out = Path(a.out) if a.out else CALIBRATIONS / f"{a.model}.json"
    cal.save(out, model=a.model, fitted_from="bench/results/biodecide rows, every question of each kind")
    for kind, k in cal.kinds.items():
        print(f"  {kind:12} {k['fitted_on']:4} questions  temperature {k['temperature']:.2f}  offsets {json.dumps({n: round(b, 2) for n, b in k['offsets'].items()})}")
    print(f"-> {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("combine")
    o = sub.add_parser("offsets")
    o.add_argument("--also", nargs="*", help="more row files under the results folder, e.g. reader/all")
    e = sub.add_parser("evaluate")
    e.add_argument("--models", nargs="*", help="row files under the results folder; the four large models unless given")
    sub.add_parser("pilot")
    sub.add_parser("grade")
    f = sub.add_parser("fit")
    f.add_argument("--model", required=True)
    f.add_argument("--out")
    a = ap.parse_args(argv)
    return {"combine": combine, "offsets": offsets, "evaluate": evaluate, "pilot": pilot, "grade": grade, "fit": fit_cmd}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
