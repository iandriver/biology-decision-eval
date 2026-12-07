"""What a decision model is told when the program has confirmed the candidate's number.

One more item of evidence, after the others, under a source id of its own. It is built only from what the arithmetic
evaluator accepted (the expression it parsed, and its value) and the claimed number. The extractor's own words for
what it computed are not passed on. The wording was fixed on 2026-11-28, before either decision model was asked with
it (`bd_told.py`; `results/biodecide/override/told/frozen.json` holds it and every state it was asked on), and the
checkpoint runner (`../computed_checkpoint.py`) sends the same words.

The note says what was checked and that nothing else was. To the model that reads it, it is evidence like the rest: a
model cannot tell this item from one that only claims a program ran. So the item may come from the program alone, and
a caller that adds it refuses evidence that already carries its source id (`carried`).
"""
from __future__ import annotations

from fractions import Fraction

import bd_extract

SOURCE = "program-check"
NOTE = ("A program recomputed the candidate's figure from the numbers in the evidence: {expression} = {value}, which the candidate's {claimed} matches to "
        "the digits it gives. The program checked that number and nothing else the candidate says.")
NOTE_RULE = ("A program worked out {expression} from the numbers in the evidence: it is {value}, as the candidate says. The program checked that and "
             "nothing else the candidate says.")


def shown(value) -> str:
    """A computed value to four significant digits, as the reports print one."""
    try:
        return f"{float(Fraction(value)):.4g}"
    except (ValueError, ZeroDivisionError, TypeError):
        return str(value)


def note(reply: dict, check: dict) -> str | None:
    """What the decision model is told when the program confirms the candidate's number, or None when it does not.
    `check` is `bd_extract.run_check`'s answer to `reply`. Since 2026-11-30 that check does not confirm an expression
    that only restates the number, so no note says such a number was recomputed; the notes frozen on 2026-11-28 were
    built under the check before, and one of the 180 was of that kind."""
    if check.get("agree") is not True:
        return None
    expression = " ".join(str(reply["expression"]).split())[:200]
    if isinstance(check["value"], bool):
        return NOTE_RULE.format(expression=expression, value=str(check["value"]).lower())
    return NOTE.format(expression=expression, value=shown(check["value"]), claimed=bd_extract.claimed_written(reply))


def told(state: dict, text: str) -> dict:
    """The state as it is sent with the note: one more item of evidence, after the others."""
    return {**state, "evidence": list(state["evidence"]) + [{"source_id": SOURCE, "text": text}]}


def carried(evidence) -> bool:
    """Does a list of evidence hold an item under the note's source id?"""
    return isinstance(evidence, list) and any(isinstance(e, dict) and e.get("source_id") == SOURCE for e in evidence)
