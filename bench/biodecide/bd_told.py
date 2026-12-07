"""Does telling the decision model what the program verified let the floor stay?

From 2026-11-28 `bd_extract.verdict` passes a claim whose number the program confirms only if the decision model's
`supported` is 0.5 or more. That floor stops most claims that overreach a right number, and it also holds right
claims the model could not check for itself: its two probabilities look the same in both cases. On a right
arithmetic claim the model's doubt is about the number, which the program has already settled. Here the model is
told so. Where the program confirms the candidate's number, one more item is added to the evidence it is sent, saying
what was recomputed and that nothing else was checked, and it is asked its two questions again.

    python3 -I bench/biodecide/bd_told.py freeze               # the note, the claims and the reading, before any call
    PYTHONPATH=src python3 bench/biodecide/bd_told.py decide --model liquid/d1-ultra --budget-usd 0.03
    PYTHONPATH=src python3 bench/biodecide/bd_told.py decide --model google/gemini-decision-1 --backend google --budget-usd 0.05
    python3 bench/biodecide/bd_told.py report

The claims are every recorded claim with a number: the checkpoint controls of `bd_extract.py`, the number controls of
both rounds of `bd_papers.py`, and the two sets of `bd_override.py`. The extractions are the recorded ones, by Claude
Haiku 5.5, and nothing is extracted again. A claim whose number the program refuses or says nothing about gets no
note and is not asked again: its verdict is the recorded one.

The note is built only from what the arithmetic evaluator accepted (the expression it parsed and its value) and the
claimed number. The extractor's own words for what it computed are not passed on. It is written in `bd_note.py`,
which the checkpoint runner uses too since 2026-11-30. `decide` spends money; the rows are in
`bench/results/biodecide/override/told/`, and the claims with their evidence stay in the work folder.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import bd_ask  # noqa: E402
import bd_extract  # noqa: E402
import bd_override  # noqa: E402
import bd_papers  # noqa: E402
from bd_note import NOTE, NOTE_RULE, SOURCE, note, told  # noqa: E402,F401  (the note itself: the checkpoint runner sends the same words)

OUT = bd_ask.RESULTS / "override" / "told"
EXTRACTOR = "anthropic-claude-haiku-5.5"

READING = """Written before any call. Counted under the rule with the floor, for each decision model. The note is worth adding
if all four hold. (a) On the 52 checkpoint controls the verdicts right are at least what they were with no floor and no note.
(b) No more than one in ten of the 32 overreaching claims pass. (c) No more than one in ten of the 32 reversed claims pass.
(d) Of the 96 right claims on real abstracts (plain, added-right and hedged) no fewer pass than under the floor without the
note. It is not worth adding if more overreaching claims pass than with no floor and no note, or if more than one in ten of
the reversed claims pass. Anything else is in between. The wording of the note was fixed with this reading and tried on
nothing first."""

RULES = {"before": "no floor, no note", "floor": "floor, no note (as shipped)", "told": "floor, and the note", "told-no-floor": "no floor, and the note"}
GROUPS = [("checkpoint", "checkpoint controls", None), ("right", "right claims on real abstracts", "pass"), ("overreach", "overreaching claims", "revise"),
          ("added-wrong", "reversed claims", "revise")]


def claims() -> list[dict]:
    """Every recorded claim with a number: [{key, group, arm, expected, state, agree, note, way, limit}], the checkpoint
    controls first and then the claims on real abstracts in the order they were frozen."""
    out = []

    def add(key, group, arm, expected, state, reply, **more):
        check = bd_extract.run_check(reply, candidate=state["candidate"], restated=True)   # the check as it was when the notes were frozen
        out.append({"key": key, "group": group, "arm": arm, "expected": expected, "state": state, "agree": check.get("agree"), "note": note(reply, check), **more})

    rows = {(r["set"], r["id"]): r for r in bd_extract.rows_of(bd_extract.OUT / f"extract-{EXTRACTOR}.jsonl")}
    for c in bd_extract.controls():
        add(f"{c['set']}/{c['id']}", "checkpoint", c["set"], c["expected"], c["state"], rows[(c["set"], c["id"])]["reply"])
    for rd in (bd_papers.ROUNDS["first"], bd_papers.ROUNDS["second"], bd_override.ROUND, bd_override.ROUND_2):
        rows = {r["id"]: r for r in bd_extract.rows_of(rd["out"] / f"extract-number-{EXTRACTOR}.jsonl")}
        index = {c["id"]: c for c in bd_papers.frozen(rd)["controls"]}
        for c in bd_papers.controls(rd, "number"):
            i = index[c["id"]]
            arm = i.get("arm") or ("plain-right" if i["expected"] == "pass" else "plain-wrong")
            group = "right" if arm in ("plain-right", "added-right", "hedged") else arm
            add(c["id"], group, arm, i["expected"], c["state"], rows[c["id"]]["reply"], way=i.get("way"), limit=i.get("limit"))
    return out


def recorded() -> dict:
    """decision model -> {key: its two probabilities without the note}, from the recorded runs."""
    out: dict = {m: {f"{s}/{i}": p for (s, i), p in d.items()} for m, d in bd_extract.deciders().items()}
    for rd in (bd_papers.ROUNDS["first"], bd_papers.ROUNDS["second"], bd_override.ROUND, bd_override.ROUND_2):
        for path in sorted(rd["out"].glob("decide-*.jsonl")):
            out.setdefault(path.stem[7:], {}).update({r["id"]: r["probabilities"] for r in bd_extract.rows_of(path)})
    return out


def freeze(a) -> int:
    cs = [c for c in claims() if c["note"]]
    sources = {"checkpoint": bd_papers.sha(bd_extract.FROZEN.read_text()), "first": bd_papers.frozen(bd_papers.ROUNDS["first"])["controls_sha256"],
               "second": bd_papers.frozen(bd_papers.ROUNDS["second"])["controls_sha256"], "reversed": bd_papers.frozen(bd_override.ROUND)["controls_sha256"],
               "overreach": bd_papers.frozen(bd_override.ROUND_2)["controls_sha256"]}
    index = {"written": "2026-11-28", "extractor": EXTRACTOR, "source_id": SOURCE, "note": NOTE, "note_for_a_rule": NOTE_RULE, "threshold": bd_extract.THRESHOLD,
             "floor": bd_extract.FLOOR, "reading": " ".join(READING.split()), "compared_with": sources,
             "claims": [{"key": c["key"], "group": c["group"], "arm": c["arm"], "expected": c["expected"], "note": c["note"],
                         "state_sha256": bd_papers.sha(json.dumps(told(c["state"], c["note"]), sort_keys=True, ensure_ascii=False))} for c in cs]}
    text = json.dumps(index, indent=1, ensure_ascii=False) + "\n"
    path = OUT / "frozen.json"
    if path.exists() and path.read_text() != text:
        raise SystemExit(f"{path} is already frozen with other claims or another note; it is not overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    for arm in dict.fromkeys(c["arm"] for c in cs):
        print(f"{sum(c['arm'] == arm for c in cs)} {arm}")
    print(f"{len(cs)} claims with a note; index sha256 {bd_papers.sha(text)[:16]} -> {path}")
    return 0


def frozen() -> dict:
    path = OUT / "frozen.json"
    if not path.exists():
        raise SystemExit("run `freeze` first: the note, the claims and the reading are fixed before any call")
    return json.loads(path.read_text())


def decide(a) -> int:
    """Each decision model's two answers, once, on every claim with a note, with the state as frozen."""
    import bd_bench
    want = {c["key"]: c for c in frozen()["claims"]}
    ask = bd_bench.Asker(a)
    out = OUT / f"decide-{bd_ask.slug(a.model)}.jsonl"
    done = {r["id"] for r in bd_extract.rows_of(out)}
    qs = bd_extract.questions()
    for c in claims():
        if c["key"] not in want or c["key"] in done:
            continue
        state = told(c["state"], c["note"])
        if bd_papers.sha(json.dumps(state, sort_keys=True, ensure_ascii=False)) != want[c["key"]]["state_sha256"]:
            raise SystemExit(f"{c['key']}: the claim or its note is not what was frozen")
        got = ask(state, qs)
        p = {k: float(got["answers"][k]["noul"]) for k in qs}
        with open(out, "a") as f:
            f.write(json.dumps({"id": c["key"], "probabilities": p, "model": a.model, "cost_usd": got["cost_usd"], "served": got["served"],
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")
        print(f"  {c['key']:36} {c['arm']:12} {p}", flush=True)
    print(f"decide, {a.model}: ${ask.spent:.4f}")
    return 0


def verdicts(c: dict, p0: dict, p1: dict | None) -> dict:
    """The verdict under each of `RULES`. A claim with no note keeps its recorded answer."""
    p1 = p1 or p0
    v = bd_extract.verdict
    return {"before": v(c["agree"], p0, floor=None)[0], "floor": v(c["agree"], p0)[0], "told": v(c["agree"], p1)[0], "told-no-floor": v(c["agree"], p1, floor=None)[0]}


def reading(t: dict) -> str:
    """`READING` applied to one decision model's counts: t[rule][group] = (verdicts right or claims passed, of how many)."""
    a = t["told"]["checkpoint"][0] >= t["before"]["checkpoint"][0]
    b = 10 * t["told"]["overreach"][0] <= t["told"]["overreach"][1]
    c = 10 * t["told"]["added-wrong"][0] <= t["told"]["added-wrong"][1]
    d = t["told"]["right"][0] >= t["floor"]["right"][0]
    if t["told"]["overreach"][0] > t["before"]["overreach"][0] or not c:
        return "not worth adding"
    return "worth adding" if a and b and c and d else "in between"


def report(a) -> int:
    fz = frozen()
    cs, base = claims(), recorded()
    models = [p.stem[7:] for p in sorted(OUT.glob("decide-*.jsonl"))]
    L = [f"Frozen {fz['written']}: {len(fz['claims'])} claims with a note, of {len(cs)} with a number. Extractor `{fz['extractor']}`. An objection is "
         f"`contradicted` at {fz['threshold']} or more and the floor is `supported` at {fz['floor']}.", "",
         "The note, where the candidate states a number:", "", f"> {fz['note']}", "", "### Verdicts under each rule", "",
         "Verdicts right on the checkpoint controls, and claims that pass in the other three.", "",
         "| decision model | rule | checkpoint controls: verdicts right | right claims on real abstracts: passed | overreaching claims: passed | "
         "reversed claims: passed |", "|---|---|---|---|---|---|"]
    table, detail, shift = {}, [], []
    for m in models:
        new = {r["id"]: r["probabilities"] for r in bd_extract.rows_of(OUT / f"decide-{m}.jsonl")}
        got = [(c, base[m][c["key"]], new.get(c["key"])) for c in cs if c["key"] in base.get(m, {}) and (not c["note"] or c["key"] in new)]
        t = {rule: {} for rule in RULES}
        for group, _, _ in GROUPS:
            mine = [(c, verdicts(c, p0, p1)) for c, p0, p1 in got if c["group"] == group]
            for rule in RULES:
                hit = [c for c, v in mine if (v[rule] == c["expected"] if group == "checkpoint" else v[rule] == "pass")]
                t[rule][group] = (len(hit), len(mine))
        table[m] = t
        for rule, text in RULES.items():
            L.append(f"| `{m}` | {text} | " + " | ".join(f"{t[rule][g][0]} of {t[rule][g][1]}" for g, _, _ in GROUPS) + " |")
        for c, p0, p1 in got:
            v = verdicts(c, p0, p1)
            if c["note"] and (v["told"] != v["floor"] or (v["told"] != c["expected"] and c["group"] != "plain-wrong")):
                detail.append(f"| `{m}` | {c['key']} | {c['arm']} | {c['expected']} | {v['before']} | {v['floor']} | {v['told']} | {p0['contradicted']:.2f} / "
                              f"{p0['supported']:.2f} | {p1['contradicted']:.2f} / {p1['supported']:.2f} |")
        for arm in dict.fromkeys(c["arm"] for c in cs):
            pair = [(p0, p1) for c, p0, p1 in got if c["arm"] == arm and c["note"]]
            if pair:
                med = lambda i, key: f"{statistics.median(x[i][key] for x in pair):.2f}"  # noqa: E731
                shift.append(f"| `{m}` | {arm} | {len(pair)} | {med(0, 'contradicted')} → {med(1, 'contradicted')} | {med(0, 'supported')} → {med(1, 'supported')} |")
    L += ["", "The reading fixed before the run, applied:", ""]
    for m in models:
        t = table[m]
        L.append(f"- `{m}`: checkpoint controls {t['before']['checkpoint'][0]} with no floor and no note, {t['told']['checkpoint'][0]} with both; "
                 f"{t['told']['overreach'][0]} of {t['told']['overreach'][1]} overreaching and {t['told']['added-wrong'][0]} of {t['told']['added-wrong'][1]} "
                 f"reversed claims pass; {t['told']['right'][0]} right claims on real abstracts pass against {t['floor']['right'][0]} under the floor "
                 f"alone: the note is **{reading(t)}**.")
    L += ["", "### What the note did to the two probabilities", "", "Medians over the claims that got a note, without it → with it.", "",
          "| decision model | claims | n | `contradicted` | `supported` |", "|---|---|---|---|---|"] + shift
    L += ["", "### Each claim the note moves, or that is still wrong with it", "",
          "`contradicted` / `supported`, without the note and with it.", "",
          "| decision model | claim | kind | expected | no floor, no note | floor | floor and note | without | with |", "|---|---|---|---|---|---|---|---|---|"] + detail
    text = "\n".join(L) + "\n"
    out = Path(a.out) if a.out else bd_ask.WORK / "override-told-report.md"
    out.parent.mkdir(parents=True, exist_ok=True)                                   # a new checkout has no work folder yet
    out.write_text(text)
    print(text)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("freeze")
    d = sub.add_parser("decide")
    d.add_argument("--model", required=True)
    d.add_argument("--backend", choices=["decisions", "google"], default="decisions")
    d.add_argument("--budget-usd", type=float, default=0.0)
    sub.add_parser("report").add_argument("--out")
    a = ap.parse_args(argv)
    return {"freeze": freeze, "decide": decide, "report": report}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
