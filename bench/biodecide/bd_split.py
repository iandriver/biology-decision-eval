#!/usr/bin/env python3
"""What a decision model can take off a frontier model: the answers it keeps when it is sure of them, and what a frontier
model gets on the same questions.

    python bench/biodecide/bd_split.py keep                                      # answers kept at a confidence, per model and family
    python bench/biodecide/bd_split.py sample --out bench/.work/biodecide/half   # the half a frontier model is asked
    python bench/biodecide/bd_ask.py run --model anthropic/claude-sonnet-5.5 --backend chat --reasoning '{"effort":"low"}' --max-tokens 1500 \\
        --work bench/.work/biodecide/half --out bench/results/biodecide/frontier/anthropic-claude-sonnet-5.5.jsonl --budget-usd 0.75
    python bench/biodecide/bd_split.py swap --frontier bench/results/biodecide/frontier/anthropic-claude-sonnet-5.5.jsonl
    python bench/biodecide/bd_split.py pair --a <rows> --b <rows>                # two models, or one at two settings, on the same questions

The `run` line is the one the recorded Sonnet answers came from. OpenRouter lists reasoning as mandatory for Claude Sonnet 5.5
and Claude Opus 5.5 and refused Sonnet when asked with `{"enabled":false}`, so `low` is the least effort either takes.
`--max-tokens` has to cover the reasoning as well as the answer: the longest recorded reply is 654 tokens.

`keep`, `swap` and `pair` read recorded answers and cost nothing. `sample` writes questions with their text, so it needs the built
set. The half is fixed by the ids alone, before any frontier model is asked: in each source, the questions whose id has the
lowest SHA-256. They are written in hash order, so a run that a spending cap stops early has asked a random part of the half.

A split keeps the decision model's answer where its confidence reaches a threshold and sends every other question to the
frontier model. Its cost counts the decision model on every question, since it has to be asked to learn its confidence.

The reading, fixed before the first frontier run, at the thresholds 0.9 and 0.95: the swap costs accuracy when the frontier
model is right on more of the kept answers than the decision model and the questions only one of them got right are too
uneven for chance (exact two-sided sign test, p under 0.05). Otherwise this many questions do not tell the two apart.
A higher reasoning setting is read the same way against the lower one, on the first questions of the same half
(`sample --first N`): 100 questions show a gain of about ten points and no smaller one.
A larger model is read the same way against the smaller one and against the decision model, on those same questions.
Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bd_ask  # noqa: E402

FAMILIES = ["evidence", "context", "prior", "validity", "numeric", "same", "holdup"]
THRESHOLDS = (0.8, 0.9, 0.95, 0.99)


def digest(item_id: str) -> str:
    return hashlib.sha256(item_id.encode()).hexdigest()


def draw(items: list[dict], share: float = 0.5) -> list[dict]:
    """`share` of each source's questions, the ones whose id hashes lowest, in hash order."""
    by: dict = defaultdict(list)
    for i in items:
        by[i["source"]].append(i)
    chosen = []
    for group in by.values():
        group.sort(key=lambda i: digest(i["id"]))
        chosen += group[: round(len(group) * share)]
    return sorted(chosen, key=lambda i: digest(i["id"]))


def base(path: Path) -> dict:
    """item -> a model's answer to the question as first written."""
    return {iid: r for (iid, name), r in bd_ask.load_rows(Path(path)).items() if name == "base"}


def right(r: dict) -> bool:
    return r.get("pick") == r["label"]


def kept(rows: dict, at: float) -> dict:
    """The answers given with a confidence of `at` or more. A chat model's answers carry none and are never kept."""
    return {i: r for i, r in rows.items() if r.get("confidence") is not None and r["confidence"] >= at}


def sign_p(a: int, b: int) -> float:
    """Exact two-sided p for `a` and `b` questions that only one of two models got right, were either as likely."""
    n = a + b
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(a, b) + 1)) / 2 ** n)


def cost(rows: dict, ids) -> float:
    return sum(rows[i].get("cost_usd") or 0.0 for i in ids)


def split(keeper: dict, frontier: dict, at: float, ids=None) -> dict:
    """On the questions both answered: what the keeper keeps at `at`, what each model gets there and on the rest, and the
    split's score and cost beside the frontier model asked everything."""
    ids = sorted((set(keeper) & set(frontier)) if ids is None else (set(ids) & set(keeper) & set(frontier)))
    sure = kept(keeper, at)
    keep = [i for i in ids if i in sure]
    rest = [i for i in ids if i not in sure]
    k_only = sum(right(keeper[i]) and not right(frontier[i]) for i in keep)
    f_only = sum(right(frontier[i]) and not right(keeper[i]) for i in keep)
    out = {"n": len(ids), "kept": len(keep), "rest": len(rest),
           "keeper_right_kept": sum(right(keeper[i]) for i in keep), "frontier_right_kept": sum(right(frontier[i]) for i in keep),
           "keeper_only": k_only, "frontier_only": f_only, "p": sign_p(k_only, f_only),
           "keeper_right_rest": sum(right(keeper[i]) for i in rest), "frontier_right_rest": sum(right(frontier[i]) for i in rest),
           "keeper_right": sum(right(keeper[i]) for i in ids), "frontier_right": sum(right(frontier[i]) for i in ids),
           "cost_keeper": cost(keeper, ids), "cost_frontier": cost(frontier, ids), "cost_frontier_rest": cost(frontier, rest),
           "tokens_frontier": sum((frontier[i].get("input_tokens") or 0) + (frontier[i].get("output_tokens") or 0) for i in ids),
           "tokens_frontier_rest": sum((frontier[i].get("input_tokens") or 0) + (frontier[i].get("output_tokens") or 0) for i in rest)}
    out["split_right"] = out["keeper_right_kept"] + out["frontier_right_rest"]
    out["cost_split"] = out["cost_keeper"] + out["cost_frontier_rest"]
    return out


def pair(a: dict, b: dict) -> dict:
    """Two sets of answers on the questions both hold: what each gets right, the questions only one got right, and the 95%
    interval on b's share right minus a's."""
    ids = sorted(set(a) & set(b))
    n = len(ids)
    a_only = sum(right(a[i]) and not right(b[i]) for i in ids)
    b_only = sum(right(b[i]) and not right(a[i]) for i in ids)
    diff = (b_only - a_only) / n if n else 0.0
    half = 1.96 * math.sqrt(a_only + b_only - (b_only - a_only) ** 2 / n) / n if n else 0.0
    return {"n": n, "a_right": sum(right(a[i]) for i in ids), "b_right": sum(right(b[i]) for i in ids), "a_only": a_only, "b_only": b_only,
            "p": sign_p(a_only, b_only), "diff": diff, "low": diff - half, "high": diff + half, "ids": ids}


def spent(rows: dict, ids: list) -> str:
    """What a set of answers cost: dollars and tokens a question, the share that wrote more than a short answer, the time."""
    n = len(ids)
    out = [rows[i].get("output_tokens") or 0 for i in ids]
    seconds = sorted(rows[i].get("seconds") or 0.0 for i in ids)
    return (f"${cost(rows, ids):.4f} (${cost(rows, ids) / n:.5f} a question; {sum(rows[i].get('input_tokens') or 0 for i in ids) / n:.0f} input and "
            f"{sum(out) / n:.0f} output tokens a question; more than ten output tokens on {sum(o > 10 for o in out)}; median {seconds[n // 2]:.2f} s, "
            f"slowest {seconds[-1]:.1f} s; {sum(rows[i].get('pick') is None for i in ids)} unread)")


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f}%" if b else "-"


def with_probabilities(results: Path, items: dict) -> dict:
    """name -> answers, for each recorded model that gave every question a probability."""
    out = {}
    for f in sorted(results.glob("*.jsonl")) + sorted((results / "local").glob("*.jsonl")):
        rows = {i: r for i, r in base(f).items() if i in items and r.get("probs")}
        if len(rows) == len(items):
            out[f.stem] = rows
    return out


def cmd_keep(a) -> int:
    items = {i["id"]: i for i in bd_ask.load_items(Path(a.work), text=False)}
    models = with_probabilities(Path(a.results), items)
    print(f"answers kept at a confidence, of {len(items):,} questions: share kept / right among those kept\n")
    print("| model | all | " + " | ".join(f"{t} or more" for t in THRESHOLDS) + " |")
    print("|---|---|" + "---|" * len(THRESHOLDS))
    for name, rows in sorted(models.items(), key=lambda kv: -sum(right(r) for r in kv[1].values())):
        cells = []
        for t in THRESHOLDS:
            k = kept(rows, t)
            cells.append(f"{pct(len(k), len(rows))} / {pct(sum(right(r) for r in k.values()), len(k))}")
        print(f"| {name} | {pct(sum(right(r) for r in rows.values()), len(rows))} | " + " | ".join(cells) + " |")
    for name in a.model:
        rows = models.get(name)
        if rows is None:
            print(f"\n{name}: no probability for every question in {a.results}")
            continue
        print(f"\n{name} at {a.at} or more, by family\n\n| family | questions | kept | right among kept | right on all |\n|---|---|---|---|---|")
        for fam in FAMILIES:
            of = {i: r for i, r in rows.items() if items[i]["family"] == fam}
            k = kept(of, a.at)
            print(f"| {fam} | {len(of)} | {pct(len(k), len(of))} | {pct(sum(right(r) for r in k.values()), len(k))} | "
                  f"{pct(sum(right(r) for r in of.values()), len(of))} |")
    return 0


def cmd_sample(a) -> int:
    items = bd_ask.load_items(Path(a.work))
    chosen = draw(items)[: a.first] if a.first else draw(items)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in chosen))
    by: dict = defaultdict(int)
    for i in chosen:
        by[i["source"]] += 1
    print(f"{len(chosen):,} of {len(items):,} questions in {out / 'items.jsonl'}: " + ", ".join(f"{s} {n}" for s, n in sorted(by.items())))
    return 0


def cmd_swap(a) -> int:
    items = {i["id"]: i for i in bd_ask.load_items(Path(a.work), text=False)}
    drawn = {i["id"] for i in draw(list(items.values()))}
    keeper = {i: r for i, r in base(Path(a.keeper)).items() if i in items}
    frontier = {i: r for i, r in base(Path(a.frontier)).items() if i in items}
    if not frontier:
        print(f"no answers in {a.frontier}")
        return 1
    one = next(iter(frontier.values()))
    ids = sorted(set(keeper) & set(frontier))
    unread = sum(frontier[i].get("pick") is None for i in ids)
    print(f"frontier model {one.get('served') or one.get('model')}: {len(ids):,} questions answered, {len(set(ids) & drawn):,} of them "
          f"in the half of {len(drawn):,} drawn by id; {unread} answers could not be read and count as wrong")
    print(f"keeper {next(iter(keeper.values())).get('model')}\n")
    for at in a.at:
        s = split(keeper, frontier, at)
        if at == a.at[0]:
            print(f"on these {s['n']:,} questions: frontier right {pct(s['frontier_right'], s['n'])} for ${s['cost_frontier']:.4f} "
                  f"({s['tokens_frontier'] / s['n']:.0f} tokens a question); keeper right {pct(s['keeper_right'], s['n'])} for ${s['cost_keeper']:.4f}\n")
        print(f"keeper's answers kept at {at} or more: {s['kept']:,} ({pct(s['kept'], s['n'])})")
        print(f"  on the kept: keeper right {s['keeper_right_kept']} ({pct(s['keeper_right_kept'], s['kept'])}), frontier right "
              f"{s['frontier_right_kept']} ({pct(s['frontier_right_kept'], s['kept'])}); only the keeper right on {s['keeper_only']}, "
              f"only the frontier model on {s['frontier_only']} (sign test p = {s['p']:.3f})")
        print(f"  on the {s['rest']:,} sent on: frontier right {pct(s['frontier_right_rest'], s['rest'])}, keeper right {pct(s['keeper_right_rest'], s['rest'])}")
        print(f"  split: right {s['split_right']} ({pct(s['split_right'], s['n'])}) for ${s['cost_split']:.4f}, against the frontier model on everything "
              f"{s['frontier_right']} ({pct(s['frontier_right'], s['n'])}) for ${s['cost_frontier']:.4f}: "
              f"{100 * (1 - s['cost_split'] / s['cost_frontier']):.0f}% less spent, "
              f"{100 * (1 - s['tokens_frontier_rest'] / s['tokens_frontier']):.0f}% fewer frontier tokens\n")
    at = a.at[0]
    print(f"by family at {at} or more\n\n| family | questions | kept | keeper right on kept | frontier right on kept | frontier right on the rest | frontier right on all |\n|---|---|---|---|---|---|---|")
    for fam in FAMILIES:
        s = split(keeper, frontier, at, [i for i in ids if items[i]["family"] == fam])
        if s["n"]:
            print(f"| {fam} | {s['n']} | {s['kept']} | {pct(s['keeper_right_kept'], s['kept'])} | {pct(s['frontier_right_kept'], s['kept'])} | "
                  f"{pct(s['frontier_right_rest'], s['rest'])} | {pct(s['frontier_right'], s['n'])} |")
    return 0


def cmd_pair(a) -> int:
    ra, rb = base(Path(a.a)), base(Path(a.b))
    s = pair(ra, rb)
    if not s["n"]:
        print("no question answered in both files")
        return 1
    name = lambda rows, path: f"{next(iter(rows.values())).get('model')} ({Path(path).stem})"      # noqa: E731
    print(f"{s['n']} questions answered in both")
    print(f"  a  {name(ra, a.a)}: right {s['a_right']} ({pct(s['a_right'], s['n'])}); {spent(ra, s['ids'])}")
    print(f"  b  {name(rb, a.b)}: right {s['b_right']} ({pct(s['b_right'], s['n'])}); {spent(rb, s['ids'])}")
    print(f"  only a right on {s['a_only']}, only b on {s['b_only']} (sign test p = {s['p']:.3f}); b minus a {100 * s['diff']:+.1f} points "
          f"(95% interval {100 * s['low']:+.1f} to {100 * s['high']:+.1f})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keep")
    k.add_argument("--model", nargs="*", default=["liquid-d1-ultra"], help="file names (without .jsonl) to break down by family")
    k.add_argument("--at", type=float, default=0.9)
    s = sub.add_parser("sample")
    s.add_argument("--out", required=True)
    s.add_argument("--first", type=int, help="only the first N of the half, in hash order")
    q = sub.add_parser("pair")
    q.add_argument("--a", required=True)
    q.add_argument("--b", required=True)
    w = sub.add_parser("swap")
    w.add_argument("--frontier", required=True, help="a chat model's rows from bd_ask.py run")
    w.add_argument("--keeper", default=str(bd_ask.RESULTS / "liquid-d1-ultra.jsonl"))
    w.add_argument("--at", type=float, nargs="*", default=[0.9, 0.95])
    for p in (k, s, w):
        p.add_argument("--work", default=str(bd_ask.WORK))
        p.add_argument("--results", default=str(bd_ask.RESULTS))
    a = ap.parse_args(argv)
    return {"keep": cmd_keep, "sample": cmd_sample, "swap": cmd_swap, "pair": cmd_pair}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
