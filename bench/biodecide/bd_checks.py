"""Questions a computation or a table answers, read from a state laid out in a way the check knows.

A check is given the state and the question. If it recognises the layout and everything it needs is there, it says
whether the claim holds (True or False). Otherwise it says nothing (None) and the question goes to a model. A check
does not guess: a sample sheet it cannot read, a donor with no value, a name the table does not hold, or a number that
is only a rounding of the right one all return None.

    design   can this comparison be estimated in a model with a term for condition and a term for batch?
    number   is this stated mean, median, fold change, percent change, count or donor-weighted mean right?
    gene     are these two names one human gene, by NCBI Gene's synonyms?
    direction  does an intervention raise or lower this node, through the signed links the state gives?

Two layouts are read for each of the first two: this eval's (`bd_build.py`) and the 2026-11-17 pilot's
(`pilot_v1/`), which another builder wrote and labelled independently. The last reads the pilot's only: the eval
has no such questions. Standard library only.
"""
from __future__ import annotations

import re
import statistics
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bd_build import estimable, gene_table  # noqa: E402

NUM = r"-?\d+(?:\.\d+)?"


def stated(text: str, value: Fraction, within: str | None = None) -> bool | None:
    """Is the stated number the computed one? With no tolerance given, a stated number that is neither the value nor
    at least half a last digit away from it is a rounding, which this does not judge."""
    s = Fraction(text)
    if within:
        return abs(s - value) <= Fraction(within)
    if s == value:
        return True
    digits = len(text.split(".")[1]) if "." in text else 0
    return False if abs(s - value) >= Fraction(1, 2 * 10 ** digits) else None


# ---- design ------------------------------------------------------------------------------------------------------------

ADDITIVE = re.compile(r"a term for condition and a term for|Additive condition-plus-batch linear model; no interactions", re.I)
CONTRAST = [re.compile(r"difference between (.+?) and (.+?) be estimated"), re.compile(r"contrast (\S+) minus (\S+) is estimable")]
PAIR = re.compile(r"batch=([^;\s|]+);\s*condition=([^\s|;]+)")


def sample_sheet(state: str) -> list[tuple[str, str]]:
    """(batch, condition) for every sample, from a tab-separated sheet headed sample, <batch>, condition, or from
    `batch=...; condition=...` pairs wherever they sit."""
    lines = [l.split("\t") for l in state.splitlines()]
    for n, head in enumerate(lines):
        if len(head) == 3 and head[0].strip().lower() == "sample" and head[2].strip().lower() == "condition":
            rows = []
            for r in lines[n + 1:]:
                if len(r) != 3:
                    break
                rows.append((r[1].strip(), r[2].strip()))
            return rows
    return [(b, c) for b, c in PAIR.findall(state)]


def check_design(state: str, instructions: str, tables: dict | None = None) -> bool | None:
    if not ADDITIVE.search(state + "\n" + instructions):
        return None
    pair = next((m.groups() for p in CONTRAST if (m := p.search(instructions))), None)
    samples = sample_sheet(state)
    if not pair or not samples:
        return None
    conditions = {c for _, c in samples}
    if pair[0] not in conditions or pair[1] not in conditions:
        return None                                          # a condition the sheet does not show: misread, or not this check's question
    return estimable(samples, pair[0], pair[1])


# ---- number ------------------------------------------------------------------------------------------------------------

DONOR = re.compile(rf"Donor (\w+)\s*(?::|was recorded as follows:|\|)\s*(\d+) (?:samples|wells), mean ({NUM})")
DONOR_NAMED = re.compile(r"Donor (\w+)\s*(?::|was recorded as follows:|\|)")


def field(state: str, name: str) -> Fraction | None:
    m = re.search(rf"^{name}: ({NUM})\s*$", state, re.M)
    return Fraction(m.group(1)) if m else None


def values(state: str) -> list[Fraction] | None:
    m = re.search(rf"^Values: ((?:{NUM})(?:, (?:{NUM}))*)\s*$", state, re.M)
    return [Fraction(x) for x in m.group(1).split(", ")] if m else None


def donors(state: str) -> list[tuple[int, Fraction]] | None:
    """(samples, mean) per donor, or None when a donor is named without both."""
    got = {name: (int(n), Fraction(mean)) for name, n, mean in DONOR.findall(state)}
    if not got or set(DONOR_NAMED.findall(state)) != set(got):
        return None
    return list(got.values())


def check_number(state: str, instructions: str, tables: dict | None = None) -> bool | None:
    text = state + "\n" + instructions
    vals, ds = values(state), donors(state)
    if (m := re.search(rf"The (mean|median) of these values is ({NUM})\.", text)) and vals:
        value = sum(vals) / len(vals) if m.group(1) == "mean" else Fraction(statistics.median(vals))
        return stated(m.group(2), value)
    if (m := re.search(rf"Treated is ({NUM})-fold of control \(treated divided by control\)", text)):
        control, treated = field(state, "Control mean"), field(state, "Treated mean")
        return stated(m.group(1), treated / control) if control and treated is not None else None
    if (m := re.search(rf"change from before to after is ({NUM}) percent", text)):
        before, after = field(state, "Before"), field(state, "After")
        return stated(m.group(1), 100 * (after - before) / before) if before and after is not None else None
    if (m := re.search(r"(\d+) of these values are above the threshold", text)) and vals:
        limit = field(state, "Threshold")
        return stated(m.group(1), Fraction(sum(v > limit for v in vals))) if limit is not None else None
    if (m := re.search(rf"The mean over all (\d+) samples is ({NUM})\.", text)) and ds:
        n = sum(k for k, _ in ds)
        return stated(m.group(2), sum(k * mean for k, mean in ds) / n) if n == int(m.group(1)) else None
    if (m := re.search(rf"equally donor-weighted mean equals ({NUM})(?: \(within ([0-9.e-]+)\))?", text, re.I)) and ds:
        return stated(m.group(1), sum(mean for _, mean in ds) / len(ds), m.group(2))
    return None


# ---- gene --------------------------------------------------------------------------------------------------------------

def names_index(genes: dict) -> dict:
    """name -> the official symbols it is a name for (its own, and any gene listing it as a synonym)."""
    index: dict = {}
    for symbol, g in genes.items():
        for name in [symbol] + list(g.get("synonyms") or []):
            index.setdefault(name, set()).add(symbol)
    return index


def check_gene(state: str, instructions: str, tables: dict | None = None) -> bool | None:
    index = (tables or {}).get("gene_names")
    m = re.search(r"^Name A: (.+)\nName B: (.+)$", state, re.M)
    if not index or not m or "same human gene" not in instructions:
        return None
    a, b = index.get(m.group(1).strip()), index.get(m.group(2).strip())
    return bool(a & b) if a and b else None


# ---- direction ---------------------------------------------------------------------------------------------------------

# What makes a sign calculation valid, all of which the state has to say: a link has one direction of effect, nothing
# else moves, and no effect returns to where it began.
MODEL = [re.compile(p, re.I) for p in (r"strictly monotone", r"other inputs (?:are |held )?fixed", r"no feedback")]
WAY = {"increases": 1, "decreases": -1, "increasing": 1, "decreasing": -1}
SAID = r"\s*(?::|was recorded as follows:|\|)\s*"
NAME = r"(?:node \w+|[A-Za-z][\w-]*)"
LINK = re.compile(rf"\b(Increasing|Decreasing) ({NAME}) (increases|decreases) ({NAME})\b", re.I)
LINK_NAMED = re.compile(rf"\bLink \w+{SAID}")
LINK_READ = re.compile(rf"\bLink \w+{SAID}(?:Increasing|Decreasing) {NAME} (?:increases|decreases) {NAME}\b", re.I)
MOVED = re.compile(rf"\bIntervention{SAID}({NAME}) (increases|decreases)\b", re.I)
CLAIMED = re.compile(rf"Claim: The intervention (increases|decreases) ({NAME})\.", re.I)


def response(links: list[tuple[str, str, int]], source: str, target: str) -> int | None:
    """The sign of `target`'s response to an increase in `source`, through signed links (parent, child, +1 or -1): the
    product of the signs along a path, when every path from one to the other gives the same product. None when no
    path joins them, when two paths disagree, when one pair is given both signs, or when the links form a loop."""
    sign: dict = {}
    for a, b, s in links:
        if sign.setdefault((a, b), s) != s:
            return None
    below: dict = {}
    for (a, b), s in sign.items():
        below.setdefault(a, []).append((b, s))
    waiting = {n: 0 for pair in sign for n in pair}                    # a loop anywhere in what is stated: say nothing
    for _, b in sign:
        waiting[b] += 1
    free = [n for n, k in waiting.items() if not k]
    while free:
        for b, _ in below.get(free.pop(), []):
            waiting[b] -= 1
            if not waiting[b]:
                free.append(b)
    if any(waiting.values()):
        return None
    known: dict = {target: {1}}

    def paths(node: str) -> set:
        if node not in known:
            known[node] = {s * p for child, s in below.get(node, []) for p in paths(child)}
        return known[node]
    got = paths(source)
    return next(iter(got)) if len(got) == 1 else None


def node(name: str) -> str:
    return re.sub(r"^node\s+", "node ", name, flags=re.I)


def check_direction(state: str, instructions: str, tables: dict | None = None) -> bool | None:
    if not all(p.search(state) for p in MODEL):
        return None
    claims = {(way.lower(), node(n)) for way, n in CLAIMED.findall(instructions)}
    moves = {(node(n), way.lower()) for n, way in MOVED.findall(state)}
    if len(claims) != 1 or len(moves) != 1 or len(LINK_NAMED.findall(state)) != len(LINK_READ.findall(state)):
        return None                                          # no one claim, no one intervention, or a link named and not read
    links = [(node(a), node(b), WAY[x.lower()] * WAY[y.lower()]) for x, a, y, b in LINK.findall(state)]
    (wanted, target), (source, way) = claims.pop(), moves.pop()
    got = response(links, source, target)
    return None if got is None else got * WAY[way] == WAY[wanted]


CHECKS = [("design", check_design), ("number", check_number), ("gene", check_gene), ("direction", check_direction)]


def tables(raw: Path) -> dict:
    """The tables the checks may use, from files already fetched for the eval; a missing file is a check that abstains."""
    out = {}
    genes = raw / "geneinfo" / "Homo_sapiens.gene_info.gz"
    if genes.exists():
        out["gene_names"] = names_index(gene_table(genes))
    return out


def check(state: str, instructions: str, tables: dict | None = None) -> tuple[str, bool] | None:
    """(which check, whether the claim holds) from the first check that answers, or None."""
    for name, fn in CHECKS:
        got = fn(state, instructions, tables)
        if got is not None:
            return name, got
    return None
