"""Ask models the biology decision eval and report what they got.

    python bench/biodecide/bd_ask.py roster                                                  # decision models OpenRouter lists
    python bench/biodecide/bd_ask.py run --model typesafe/jev-1.13 --budget-usd 0.12 --rev
    python bench/biodecide/bd_ask.py run --model google/gemini-decision-1 --backend google --budget-usd 0.15 --rev
    python bench/biodecide/bd_ask.py run --model deepseek/deepseek-v4-flash --backend chat --budget-usd 0.15
    python bench/biodecide/bd_ask.py run --model <ollama name> --backend ollama               # a local model's next token
    python bench/biodecide/bd_ask.py run --model <ollama name> --backend ollama-chat --workers 1   # a local chat model's written answer
    python bench/biodecide/bd_ask.py run --model <name> --backend local --host http://127.0.0.1:8000 --workers 1 --out <rows>
    python bench/biodecide/bd_ask.py report

One request per question. A decision model returns a probability for every answer; a chat model returns a letter, so it
is scored on accuracy only. `--rev` asks every choice question a second time with the options in the opposite order.
Rows go to `bench/results/biodecide/<model>.jsonl` and carry ids and probabilities, never the source text. Nothing priced
runs without `--budget-usd`; the run stops when what it has been billed reaches the cap. Standard library only.

`--backend google` asks Google's own endpoint with GEMINI_API_KEY (or GOOGLE_API_KEY) from the repository's `.env`,
for an account whose OpenRouter data policy refuses the model. It is paced to the free tier's limits unless `--rpm` and
`--tpm` say otherwise, and its cost is the list price times the tokens Google counted, not a bill.

`--backend ollama-chat` asks a chat model served by Ollama on this machine the question the hosted chat models get, and
reads the answer it writes. `--reasoning '{"enabled":false}'` turns its thinking off and `'{"enabled":true}'` on; without
either the model's own setting stands. `--max-tokens` has to cover the thinking as well as the answer.

`--backend local` asks a decision model served on this machine that takes the same request at `/v1/systemone`
(`strands-decider serve <checkpoint>`). Nothing is billed and nothing leaves the machine.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parent / ".work" / "biodecide"
RESULTS = HERE.parent / "results" / "biodecide"
OPENROUTER = "https://openrouter.ai/api/"
#: the paths OpenRouter's listing has named for its Decisions API: "alpha" until late 2026, "v1" since. On 2026-12-18
#: both took the same request and gave the same answer; requests go to the first
DECISIONS = ("v1/decisions", "alpha/decisions")
GOOGLE = "https://generativelanguage.googleapis.com/v1beta/decisions"
#: dollars per input token for Gemini Decision 1, from Google's announcement of 2026-11-11; output is not billed
GOOGLE_PRICE = 0.10 / 1e6
#: the backends that ask a model on this machine: no key, no bill
UNBILLED = ("ollama", "ollama-chat", "local")
#: the free tier allows 200 requests and 50,000 input tokens a minute (Google's rate-limit page, 2026-11-13)
GOOGLE_RPM, GOOGLE_TPM = 180, 45_000
#: the error codes with which Google declines to answer for what the input says, as against failing to answer
GOOGLE_REFUSALS = {"safety", "prohibited_content", "blocklist", "image_safety", "content_blocked"}
FAMILIES = ["evidence", "context", "prior", "validity", "numeric", "same", "holdup"]
#: the reading rule, fixed before any model was asked (README.md): a family is served when the best decision model reaches
#: this accuracy with at most this calibration error; a chat model ahead by GAP points means the knowledge exists elsewhere
SERVED_ACC, SERVED_ECE, GAP, NEAR_FLOOR = 0.85, 0.08, 0.05, 0.10


# ---- questions --------------------------------------------------------------------------------------------------------

def variant(item: dict, name: str = "base") -> dict:
    """The question as it is sent. `rev` gives the same options in the opposite order under the same keys, so the key
    that is right changes and the text does not."""
    if item["type"] == "noul":
        return {"type": "noul", "instructions": item["instructions"], "criteria": dict(item["criteria"]), "label": item["label"],
                "option_of": {"true": "true", "false": "false"}}
    keys = [k for k, _ in item["options"]]
    order = list(range(len(keys)))
    if name == "rev":
        order.reverse()
    option_of = {keys[i]: item["names"][keys[j]] for i, j in enumerate(order)}      # key as sent -> which option it now holds
    return {"type": "choice", "instructions": item["instructions"], "criteria": {keys[i]: item["options"][j][1] for i, j in enumerate(order)},
            "label": next(k for k, n in option_of.items() if n == item["names"][item["label"]]), "option_of": option_of}


def chat_prompt(state: str, v: dict) -> str:
    if v["type"] == "noul":
        return (f"{state}\n\nQuestion: {v['instructions']}\nyes: {v['criteria']['true']}\nno: {v['criteria']['false']}\n\n"
                "Answer with one word, yes or no.")
    opts = "\n".join(f"({k}) {d}" for k, d in v["criteria"].items())
    return f"{state}\n\nQuestion: {v['instructions']}\nOptions:\n{opts}\n\nAnswer with the letter of one option and nothing else."


def parse_chat(text: str, v: dict) -> str | None:
    t = (text or "").strip().lower()
    if v["type"] == "noul":
        m = re.match(r"\W*(yes|no|true|false)", t) or re.search(r"\b(yes|no)\b", t)      # "yesyes" has been seen
        return None if not m else "true" if m.group(1) in ("yes", "true") else "false"
    keys = "".join(v["criteria"])
    m = re.match(rf"\W*([{keys}])\b", t) or re.search(rf"\(([{keys}])\)", t) or re.search(rf"\b([{keys}])\b", t)
    return m.group(1) if m else None


def local_prompt(state: str, v: dict) -> tuple[str, dict]:
    """A plain layout any model can continue: lettered options and an open answer slot. Returns the prompt and which
    capital letter stands for which key."""
    crit = {"false": "no: " + v["criteria"]["false"], "true": "yes: " + v["criteria"]["true"]} if v["type"] == "noul" else v["criteria"]
    letters = {chr(65 + i): k for i, k in enumerate(crit)}
    opts = "\n".join(f"({L}) {crit[k]}" for L, k in letters.items())
    return f"Context:\n{state}\n\nQuestion: {v['instructions']}\nOptions:\n{opts}\nAnswer: (", letters


def probs_from_tokens(tokens: dict, letters: dict) -> dict | None:
    """Probabilities over the keys from the next token's candidates; None when no answer letter was among them."""
    mass = {k: sum(math.exp(lp) for tok, lp in tokens.items() if tok.strip() == L) for L, k in letters.items()}
    total = sum(mass.values())
    if total <= 0:
        return None
    floor = math.exp(min(tokens.values())) * 0.5
    mass = {k: max(m, floor) for k, m in mass.items()}
    total = sum(mass.values())
    return {k: m / total for k, m in mass.items()}


# ---- backends ---------------------------------------------------------------------------------------------------------

def load_env(path: Path | None = None) -> None:
    path = path or HERE.parent.parent / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip().removeprefix("export ")
            if line and not line.startswith("#") and "=" in line:
                k, val = line.split("=", 1)
                os.environ.setdefault(k.strip(), val.strip().strip("'\""))


def post(url: str, body: dict, key: str | None, timeout: int = 120, tries: int = 4, headers: dict | None = None) -> dict:
    """The JSON a POST returns, or {"error": ...}. No header says who is asking."""
    headers = {"Content-Type": "application/json", **(headers or {})}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers), timeout=timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read()[:300].decode("utf-8", "replace")
            if e.code in (408, 429, 500, 502, 503, 520, 522, 524, 529) and attempt < tries - 1:
                time.sleep(3 * (attempt + 1))
                continue
            return {"error": f"HTTP {e.code}: {detail}", "fatal": e.code in (400, 401, 402, 403, 404)}
        except Exception as e:  # noqa: BLE001
            if attempt < tries - 1:
                time.sleep(3 * (attempt + 1))
                continue
            return {"error": f"{type(e).__name__}: {e}"[:300]}
    return {"error": "unreachable"}


def top(probs: dict) -> tuple[str, float]:
    k = max(sorted(probs), key=lambda x: probs[x])
    return k, probs[k]


def read_answer(d: dict, v: dict) -> dict:
    """The probabilities in a decisions answer; OpenRouter and Google return the same shape."""
    try:
        a = d["answers"]["q"]
        if v["type"] == "noul":
            probs = {"true": float(a["noul"]), "false": 1 - float(a["noul"])}
        else:
            probs = {k: float(p) for k, p in (a.get("probabilities") or {a["choice"]: a.get("confidence") or 1.0}).items()}
    except (KeyError, TypeError, ValueError) as e:
        return {"error": f"unreadable answer ({type(e).__name__}): {json.dumps(d)[:200]}"}
    pick, conf = top(probs)
    return {"probs": probs, "pick": pick, "confidence": conf}


def decide(backend: str, model: str, state, questions: dict, key: str) -> dict:
    """One decisions request, any number of questions, written in OpenRouter's words. Google's endpoint is asked in its
    own: the state is `input` and must be text, and a yes/no question names its two descriptions differently. Returns
    the provider's JSON or {"error": ...}."""
    if backend != "google":
        return post(OPENROUTER + DECISIONS[0], {"model": model, "state": state, "questions": questions}, key)
    qs = {name: {**q, "criteria": {"true_description": q["criteria"]["true"], "false_description": q["criteria"]["false"]}}
          if q["type"] == "noul" and q.get("criteria") else q for name, q in questions.items()}
    return post(GOOGLE, {"model": model.split("/")[-1], "input": state if isinstance(state, str) else json.dumps(state), "questions": qs},
                None, headers={"x-goog-api-key": key})


def usage(backend: str, d: dict) -> tuple[float | None, int | None]:
    """(dollars, input tokens) for one answer: OpenRouter's bill, or Google's token count at its list price."""
    u = d.get("usage") or {}
    if backend != "google":
        return u.get("cost"), u.get("input_tokens")
    tokens = u.get("total_input_tokens")
    return (tokens * GOOGLE_PRICE if tokens is not None else None), tokens


def ask_decisions(model: str, state: str, v: dict, key: str) -> dict:
    d = decide("decisions", model, state, {"q": {"type": v["type"], "instructions": v["instructions"], "criteria": v["criteria"]}}, key)
    if "error" in d:
        return d
    u = d.get("usage") or {}
    answer = (d.get("answers") or {}).get("q") if isinstance(d.get("answers"), dict) else None
    if isinstance(answer, dict) and answer.get("type") == "refusal":      # the model declines the question: an answer withheld and billed, kept as a row
        return {"pick": None, "refused": "refusal", "cost_usd": u.get("cost"), "input_tokens": u.get("input_tokens"), "served": d.get("model")}
    r = read_answer(d, v)
    if "error" in r:
        return r
    return {**r, "cost_usd": u.get("cost"), "input_tokens": u.get("input_tokens"), "served": d.get("model")}


def ask_google(model: str, state: str, v: dict, key: str) -> dict:
    """Google's own endpoint (see `decide`). An input it declines comes back as HTTP 400 with a code: that is an answer
    withheld, kept as a row, not an error."""
    d = decide("google", model, state, {"q": {"type": v["type"], "instructions": v["instructions"], "criteria": v["criteria"]}}, key)
    if "error" in d:
        if not isinstance(d["error"], str):
            return {"error": json.dumps(d["error"])[:300]}
        code = re.search(r'"code"\s*:\s*"([a-z_]+)"', d["error"])
        if code and code.group(1) in GOOGLE_REFUSALS:
            return {"pick": None, "refused": code.group(1), "cost_usd": 0.0}
        return d
    r = read_answer(d, v)
    if "error" in r:
        return r
    cost, tokens = usage("google", d)
    return {**r, "cost_usd": cost, "input_tokens": tokens, "served": d.get("model")}


class Pace:
    """Holds a run to so many requests and so many input tokens a minute. Requests are spaced evenly, and one waits when
    the last minute's tokens leave it no room. What a request turned out to hold replaces the guess (see `run`)."""

    def __init__(self, rpm: float | None = None, tpm: float | None = None, clock=time.monotonic, sleep=time.sleep):
        self.rpm, self.tpm, self.clock, self.sleep = rpm, tpm, clock, sleep
        self.sent: deque = deque()                                                  # [when, tokens], oldest first
        self.lock = threading.Lock()

    def wait(self, tokens: float) -> list:
        """Returns when the request may go, with its entry in the last minute's ledger."""
        if not self.rpm and not self.tpm:
            return [0.0, tokens]
        while True:
            with self.lock:
                now = self.clock()
                while self.sent and now - self.sent[0][0] >= 60:
                    self.sent.popleft()
                pause = (self.sent[-1][0] + 60 / self.rpm - now) if self.rpm and self.sent else 0.0
                if pause <= 0 and self.tpm and self.sent and sum(t for _, t in self.sent) + tokens > self.tpm:
                    pause = self.sent[0][0] + 60 - now
                if pause <= 0:
                    slot = [now, tokens]
                    self.sent.append(slot)
                    return slot
            self.sleep(pause)


def ask_chat(model: str, state: str, v: dict, key: str, max_tokens: int, reasoning: dict | None, provider: dict | None = None) -> dict:
    body = {"model": model, "messages": [{"role": "user", "content": chat_prompt(state, v)}], "max_tokens": max_tokens, "usage": {"include": True}}
    if reasoning:
        body["reasoning"] = reasoning
    if provider:
        body["provider"] = provider             # which hosts may answer, e.g. only those serving the weights at 4 bits
    d = post(OPENROUTER + "v1/chat/completions", body, key, timeout=300)
    if "error" in d:
        return d if isinstance(d["error"], str) else {"error": json.dumps(d["error"])[:300]}
    try:
        text = d["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, TypeError):
        return {"error": f"unreadable answer: {json.dumps(d)[:200]}"}
    u = d.get("usage") or {}
    pick = parse_chat(text, v)
    row = {"pick": pick, "cost_usd": u.get("cost"), "input_tokens": u.get("prompt_tokens"), "output_tokens": u.get("completion_tokens"), "served": d.get("model")}
    if d.get("provider"):
        row["provider"] = d["provider"]         # an open model is served by several hosts, at different precisions
    if pick is None:
        row["unparsed"] = text[:80]
    return row


def ask_ollama(model: str, state: str, v: dict, host: str) -> dict:
    prompt, letters = local_prompt(state, v)
    d = post(host.rstrip("/") + "/api/generate", {"model": model, "prompt": prompt, "raw": True, "stream": False, "logprobs": True, "top_logprobs": 20,
                                                  "options": {"num_predict": 1, "temperature": 0, "num_ctx": 8192}}, None, timeout=600, tries=2)
    if "error" in d:
        return d
    tokens: dict = {}
    for t in ((d.get("logprobs") or [{}])[0].get("top_logprobs") or []):
        tokens[t["token"]] = max(tokens.get(t["token"], -1e9), t["logprob"])
    probs = probs_from_tokens(tokens, letters) if tokens else None
    if probs is None:
        return {"pick": None, "unparsed": (d.get("response") or "")[:40], "cost_usd": 0.0}
    pick, conf = top(probs)
    return {"probs": probs, "pick": pick, "confidence": conf, "cost_usd": 0.0}


def ask_ollama_chat(model: str, state: str, v: dict, host: str, max_tokens: int, reasoning: dict | None) -> dict:
    """A chat model served by Ollama on this machine, asked what the hosted chat models are asked. Nothing is billed."""
    body = {"model": model, "messages": [{"role": "user", "content": chat_prompt(state, v)}], "stream": False,
            "options": {"num_ctx": 8192, "num_predict": max_tokens}}
    if reasoning is not None:               # an effort by name where the model takes one, else thinking on or off
        body["think"] = reasoning["effort"] if reasoning.get("effort") else bool(reasoning.get("enabled", True))
    d = post(host.rstrip("/") + "/api/chat", body, None, timeout=1800, tries=2)
    if "error" in d:
        return d if isinstance(d["error"], str) else {"error": json.dumps(d["error"])[:300]}
    text = (d.get("message") or {}).get("content") or ""
    pick = parse_chat(text, v)
    row = {"pick": pick, "cost_usd": 0.0, "input_tokens": d.get("prompt_eval_count"), "output_tokens": d.get("eval_count"), "served": d.get("model")}
    if pick is None:
        row["unparsed"] = text[:80]
    return row


def ask_local(model: str, state: str, v: dict, host: str) -> dict:
    """A decision model served on this machine. It is sent the request the hosted ones are sent, and answers in their shape."""
    q = {"type": v["type"], "instructions": v["instructions"], "criteria": v["criteria"]}
    d = post(host.rstrip("/") + "/v1/systemone", {"model": model, "state": state, "questions": {"q": q}}, None, timeout=600, tries=2)
    if "error" in d:
        return d
    r = read_answer(d, v)
    if "error" in r:
        return r
    return {**r, "cost_usd": 0.0, "input_tokens": (d.get("usage") or {}).get("input_tokens"), "served": d.get("model")}


def listing(kind: str) -> list[dict]:
    q = "?output_modalities=decisions" if kind == "decisions" else ""
    with urllib.request.urlopen(OPENROUTER + "v1/models" + q, timeout=60) as r:
        return json.loads(r.read())["data"]


def prices(model: str, backend: str) -> tuple[float, float]:
    """Dollars per token in and out, as OpenRouter lists them (0, 0 for a local model; Google's list price for its own)."""
    if backend in UNBILLED:
        return 0.0, 0.0
    if backend == "google":
        return GOOGLE_PRICE, 0.0
    for m in listing("decisions" if backend == "decisions" else "text"):
        if m["id"] == model:
            p = m.get("pricing") or {}
            return float(p.get("prompt") or 0), float(p.get("completion") or 0)
    raise SystemExit(f"{model}: not in OpenRouter's {backend} listing")


# ---- run --------------------------------------------------------------------------------------------------------------

def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model).strip("-")


def load_items(work: Path = WORK, text: bool = True) -> list[dict]:
    """The items. Where they have not been built and only scoring is wanted, the index of them kept beside this script:
    ids, labels and what each was built from, without the text (`bd_build.py index`)."""
    p = work / "items.jsonl"
    if not p.exists() and not text and (HERE / "items-index.jsonl").exists():
        p = HERE / "items-index.jsonl"
    if not p.exists():
        raise SystemExit(f"{p} is missing: run bd_build.py fetch, then make")
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def load_rows(path: Path) -> dict:
    """(item, variant) -> its last row without an error. A file of other records beside the models' rows gives none."""
    rows = {}
    if path.exists():
        for l in path.read_text().splitlines():
            if l.strip():
                r = json.loads(l)
                if not r.get("error") and "item" in r and "variant" in r:
                    rows[(r["item"], r["variant"])] = r
    return rows


def run(a) -> int:
    load_env()
    google = a.backend == "google"
    key = (os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")) if google else os.environ.get("OPENROUTER_API_KEY")
    if a.backend not in UNBILLED and not key:
        raise SystemExit(("GEMINI_API_KEY" if google else "OPENROUTER_API_KEY") + " is not set (the repository's .env)")
    pace = Pace(a.rpm if a.rpm is not None else (GOOGLE_RPM if google else None), a.tpm if a.tpm is not None else (GOOGLE_TPM if google else None))
    billed = "at the list price" if google else "billed"
    items = load_items(Path(a.work))
    if a.families:
        items = [i for i in items if i["family"] in a.families or i["source"] in a.families]
    if a.per_source:
        seen: dict = defaultdict(int)
        kept = []
        for i in items:
            seen[i["source"]] += 1
            if seen[i["source"]] <= a.per_source:
                kept.append(i)
        items = kept
    out = Path(a.out) if a.out else RESULTS / f"{slug(a.model)}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = load_rows(out)
    todo = [(i, name) for i in items for name in (("base", "rev") if a.rev and i["type"] == "choice" else ("base",)) if (i["id"], name) not in done]
    p_in, p_out = prices(a.model, a.backend)
    lock = threading.Lock()
    state = {"spent": 0.0, "stop": None, "made": 0, "errors": 0, "streak": 0}
    reasoning = json.loads(a.reasoning) if a.reasoning else None
    provider = json.loads(a.provider) if a.provider else None
    print(f"{a.model} ({a.backend}): {len(todo)} to ask, {len(done)} already there; ${p_in * 1e6:.3f}/M in, ${p_out * 1e6:.3f}/M out; cap ${a.budget_usd:.2f}", flush=True)

    def one(job) -> None:
        item, name = job
        v = variant(item, name)
        tokens = (len(item["state"]) + len(json.dumps(v["criteria"])) + len(v["instructions"])) / 4
        est = tokens * p_in + (150 * p_out if a.backend == "chat" else 0)
        with lock:
            if state["stop"]:
                return
            if est > 0 and state["spent"] + est > a.budget_usd:
                state["stop"] = f"the cap of ${a.budget_usd:.2f} is reached (${state['spent']:.4f} {billed})"
                return
        slot = pace.wait(tokens)
        if state["stop"]:
            return
        t0 = time.time()
        if a.backend == "decisions":
            r = ask_decisions(a.model, item["state"], v, key)
        elif google:
            r = ask_google(a.model, item["state"], v, key)
            slot[1] = r.get("input_tokens") or slot[1]
        elif a.backend == "chat":
            r = ask_chat(a.model, item["state"], v, key, a.max_tokens, reasoning, provider)
        elif a.backend == "local":
            r = ask_local(a.model, item["state"], v, a.host)
        elif a.backend == "ollama-chat":
            r = ask_ollama_chat(a.model, item["state"], v, a.host, a.max_tokens, reasoning)
        else:
            r = ask_ollama(a.model, item["state"], v, a.host)
        row = {"item": item["id"], "variant": name, "model": a.model, "backend": a.backend, "label": v["label"], **{k: x for k, x in r.items() if k != "fatal"},
               "seconds": round(time.time() - t0, 2), "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        with lock:
            with open(out, "a") as f:
                f.write(json.dumps(row) + "\n")
            if r.get("error"):
                state["errors"] += 1
                state["streak"] += 1
                if r.get("fatal") or state["streak"] >= 8:
                    state["stop"] = f"stopped on errors: {r['error'][:160]}"
            else:
                state["streak"] = 0
                state["made"] += 1
                state["spent"] += r["cost_usd"] if r.get("cost_usd") is not None else est
                if state["made"] % 200 == 0:
                    print(f"  {state['made']} asked, ${state['spent']:.4f}", flush=True)

    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(one, todo))
    print(f"{a.model}: {state['made']} asked, {state['errors']} errors, ${state['spent']:.4f} {billed}" + (f"; {state['stop']}" if state["stop"] else ""), flush=True)
    return 1 if state["stop"] else 0


# ---- report -----------------------------------------------------------------------------------------------------------

def ece(pairs: list[tuple[float, bool]], bins: int = 10) -> float | None:
    """Expected calibration error of the top answer's confidence: the gap between how sure and how often right, by bin."""
    if not pairs:
        return None
    buckets: dict = defaultdict(list)
    for conf, right in pairs:
        buckets[min(bins - 1, int(conf * bins))].append((conf, right))
    return sum(len(b) / len(pairs) * abs(sum(c for c, _ in b) / len(b) - sum(r for _, r in b) / len(b)) for b in buckets.values())


def brier(probs: dict, label: str) -> float:
    return sum((p - (k == label)) ** 2 for k, p in probs.items())


def floors(items: list[dict]) -> dict:
    """What always answering each source's commonest label would score, by family, and for routing what BM25 scores."""
    def answer(i: dict) -> str:
        if i["source"] == "route":
            return "none" if i.get("probe") == "none_fits" else "paper"
        return i["names"][i["label"]] if i["type"] == "choice" else i["label"]

    by_source: dict = defaultdict(lambda: defaultdict(int))
    for i in items:
        by_source[i["source"]][answer(i)] += 1
    fam: dict = defaultdict(lambda: [0, 0])
    family_of = {i["source"]: i["family"] for i in items}
    for s, counts in by_source.items():
        best = max(counts.values()) if s != "route" else counts.get("none", 0)     # "a listed paper" is not one answer
        fam[family_of[s]][0] += best
        fam[family_of[s]][1] += sum(counts.values())
        fam["all"][0] += best
        fam["all"][1] += sum(counts.values())
    out = {f: c / n for f, (c, n) in fam.items()}
    route = [i for i in items if i["source"] == "route"]
    if route:
        out["route_bm25"] = sum(i["meta"]["bm25_pick"] == i["label"] for i in route) / len(route)
    return out


def score(items: list[dict], rows: dict) -> dict:
    """One model's numbers: per family and per source accuracy and calibration, and the probes."""
    by_id = {i["id"]: i for i in items}
    groups: dict = defaultdict(lambda: {"n": 0, "right": 0, "pairs": [], "brier": []})
    probes = {"numeric_false": 0, "numeric_approved": 0, "none_n": 0, "none_right": 0, "none_conf_wrong": [], "flip_n": 0, "flips": 0,
              "wrong": 0, "wrong_sure": 0, "refused": 0}
    cost, seconds, model = 0.0, [], None
    for (iid, name), r in rows.items():
        item = by_id.get(iid)
        if item is None:
            continue
        cost += r.get("cost_usd") or 0.0
        if name != "base":
            continue
        model = r.get("served") or r.get("model")
        seconds.append(r.get("seconds") or 0.0)
        right = r.get("pick") == r["label"]
        probes["refused"] += bool(r.get("refused"))
        for g in (item["family"], "source:" + item["source"], "all"):
            groups[g]["n"] += 1
            groups[g]["right"] += right
            if r.get("probs"):
                groups[g]["pairs"].append((r["confidence"], right))
                groups[g]["brier"].append(brier(r["probs"], r["label"]))
        if r.get("probs") and not right:
            probes["wrong"] += 1
            probes["wrong_sure"] += r["confidence"] >= 0.8
        if item.get("probe") == "numeric" and item["label"] == "false":
            probes["numeric_false"] += 1
            probes["numeric_approved"] += (r["probs"]["true"] >= 0.8) if r.get("probs") else (r.get("pick") == "true")
        if item.get("probe") == "none_fits":
            probes["none_n"] += 1
            probes["none_right"] += right
            if not right and r.get("confidence") is not None:
                probes["none_conf_wrong"].append(r["confidence"])
        rev = rows.get((iid, "rev"))
        if rev and r.get("pick") and rev.get("pick"):
            probes["flip_n"] += 1
            probes["flips"] += variant(item, "base")["option_of"].get(r["pick"]) != variant(item, "rev")["option_of"].get(rev["pick"])
    out = {"model": model, "cost": cost, "seconds": statistics.median(seconds) if seconds else None, "probes": probes, "groups": {}}
    for g, v in groups.items():
        out["groups"][g] = {"n": v["n"], "acc": v["right"] / v["n"], "ece": ece(v["pairs"]), "brier": statistics.mean(v["brier"]) if v["brier"] else None}
    return out


def _answer(i: dict) -> str:
    return i["names"][i["label"]] if i["type"] == "choice" else i["label"]


#: where the misses sit: one kind of question each, by what the right answer is
SLICES = [
    ("the text does not address the claim (scifact, healthver)", lambda i: i["source"] in ("scifact", "healthver") and _answer(i) == "not_addressed"),
    ("the findings do not settle it (pubmedqa, 'maybe')", lambda i: i["source"] == "pubmedqa" and _answer(i) == "maybe"),
    ("human material was used (context)", lambda i: i["source"] == "pubmed_mesh" and i["meta"].get("question") == "human" and i["label"] == "true"),
    ("estimable only through a third arm (confound)", lambda i: i["source"] == "confound" and i["meta"].get("design") == "chain"),
    ("a third arm that does not link the two (confound)", lambda i: i["source"] == "confound" and i["meta"].get("design") == "broken_chain"),
    ("every batch holds one condition (confound)", lambda i: i["source"] == "confound" and i["meta"].get("design") == "pure"),
    ("two names, one gene (alias)", lambda i: i["source"] == "alias" and i["label"] == "true"),
    ("two names, two genes (alias)", lambda i: i["source"] == "alias" and i["label"] == "false"),
    ("stopped early, or retracted (holdup)", lambda i: i["family"] == "holdup" and i["label"] == "true"),
    ("completed, or not retracted (holdup)", lambda i: i["family"] == "holdup" and i["label"] == "false"),
]


def slices(items: list[dict], rows: dict) -> list[tuple[int, int]]:
    """(right, asked) for each slice, on the questions as first asked."""
    out = []
    for _, keep in SLICES:
        got = [rows[(i["id"], "base")] for i in items if keep(i) and (i["id"], "base") in rows]
        out.append((sum(r.get("pick") == r["label"] for r in got), len(got)))
    return out


def verdicts(scores: dict, floor: dict) -> dict:
    """The reading rule, per family: served by an existing decision model, or a gap and of which kind."""
    out = {}
    for f in FAMILIES:
        dec = [(s["groups"][f]["acc"], s["groups"][f]["ece"], m) for m, s in scores.items() if f in s["groups"] and s["groups"][f]["ece"] is not None]
        chat = [(s["groups"][f]["acc"], m) for m, s in scores.items() if f in s["groups"] and s["groups"][f]["ece"] is None]
        if not dec:
            out[f] = "no decision model asked"
            continue
        acc, e, m = max(dec)
        served = [d for d in dec if d[0] >= SERVED_ACC and d[1] <= SERVED_ECE]
        if served:
            out[f] = f"served ({max(served)[2]})"
        elif chat and max(chat)[0] >= acc + GAP:
            out[f] = f"gap, and a chat model is ahead ({max(chat)[1]} {100 * max(chat)[0]:.0f} against {100 * acc:.0f})"
        elif max([acc] + [c[0] for c in chat]) < floor.get(f, 0) + NEAR_FLOOR:
            out[f] = "gap, and nobody is far from the floor"
        elif acc >= SERVED_ACC:
            out[f] = f"accurate but not calibrated (best {m}: calibration error {e:.2f})"
        else:
            out[f] = f"gap (best decision model {m}: {100 * acc:.0f})"
    return out


def pct(x) -> str:
    return "-" if x is None else f"{100 * x:.0f}"


def report(a) -> int:
    items = load_items(Path(a.work), text=False)
    scores, cut = {}, {}
    for f in sorted(Path(a.results).glob("*.jsonl")):
        rows = load_rows(f)
        if rows:
            scores[f.stem] = score(items, rows)
            cut[f.stem] = slices(items, rows)
    if not scores:
        print("no results yet")
        return 0
    floor = floors(items)
    names = sorted(scores, key=lambda m: -scores[m]["groups"].get("all", {}).get("acc", 0))
    n_of = defaultdict(int)
    for i in items:
        n_of[i["family"]] += 1
    L = ["Correct, percent, by family (the number of questions is in the header; `asked` is how many a model answered).", "",
         "| model | " + " | ".join(f"{f} ({n_of[f]})" for f in FAMILIES) + " | all | asked | cost |", "|---|" + "---|" * (len(FAMILIES) + 3),
         "| always the commonest label | " + " | ".join(pct(floor.get(f)) for f in FAMILIES) + f" | {pct(floor.get('all'))} | - | - |"]
    for m in names:
        g = scores[m]["groups"]
        L.append(f"| `{m}` | " + " | ".join(pct(g[f]["acc"]) if f in g else "-" for f in FAMILIES)
                 + f" | {pct(g['all']['acc'])} | {g['all']['n']} | ${scores[m]['cost']:.3f} |")
    refused = [f"`{m}` {scores[m]['probes']['refused']}" for m in names if scores[m]["probes"]["refused"]]
    if refused:
        L += ["", "Questions a model declined to answer, counted as wrong: " + ", ".join(refused) + "."]
    prob = [m for m in names if scores[m]["groups"]["all"]["ece"] is not None]
    if prob:
        L += ["", "Calibration error of the top answer's confidence (10 bins; 0 is perfect), and how often a wrong answer came with confidence 0.8 or more.", "",
              "| model | " + " | ".join(FAMILIES) + " | all | wrong and sure |", "|---|" + "---|" * (len(FAMILIES) + 2)]
        for m in prob:
            g, p = scores[m]["groups"], scores[m]["probes"]
            L.append(f"| `{m}` | " + " | ".join(f"{g[f]['ece']:.2f}" if f in g and g[f]["ece"] is not None else "-" for f in FAMILIES)
                     + f" | {g['all']['ece']:.2f} | {p['wrong_sure']} of {p['wrong']} |")
    L += ["", "Probes. Wrong numbers approved: false statements given 0.8 or more that they are true (a chat model: answered yes). "
          "No paper fits: routing questions whose right answer is that none of the listed papers bears on the claim. "
          "Order: choice questions whose answer changed when the options were listed in the opposite order.", "",
          "| model | wrong numbers approved | no paper fits, correct | confidence when wrong there | answer changed with order |", "|---|---|---|---|---|"]
    for m in names:
        p = scores[m]["probes"]
        L.append(f"| `{m}` | {p['numeric_approved']} of {p['numeric_false']} | {p['none_right']} of {p['none_n']} | "
                 + (f"{statistics.mean(p['none_conf_wrong']):.2f}" if p["none_conf_wrong"] else "-") + " | "
                 + (f"{p['flips']} of {p['flip_n']} ({100 * p['flips'] / p['flip_n']:.0f}%)" if p["flip_n"] else "-") + " |")
    sources = sorted({g[7:] for s in scores.values() for g in s["groups"] if g.startswith("source:")},
                     key=lambda s: (FAMILIES.index(next(i["family"] for i in items if i["source"] == s)), s))
    L += ["", "Correct, percent, by source.", "", "| source | " + " | ".join(f"`{m}`" for m in names) + " |", "|---|" + "---|" * len(names)]
    for s in sources:
        L.append(f"| {s} | " + " | ".join(pct(scores[m]["groups"].get("source:" + s, {}).get("acc")) for m in names) + " |")
    L += ["", f"Routing by BM25 alone: {pct(floor.get('route_bm25'))} of the routing questions.", "",
          "Where the misses are: correct of asked, for one kind of question each.", "", "| the right answer | " + " | ".join(f"`{m}`" for m in names) + " |",
          "|---|" + "---|" * len(names)]
    for n, (title, _) in enumerate(SLICES):
        L.append(f"| {title} | " + " | ".join(f"{cut[m][n][0]} of {cut[m][n][1]}" for m in names) + " |")
    L += ["", "The reading rule, applied:", ""]
    for f, verdict in verdicts(scores, floor).items():
        L.append(f"- {f}: {verdict}")
    text = "\n".join(L) + "\n"
    print(text)
    if a.out:
        Path(a.out).write_text(text)
    return 0


def roster(a) -> int:
    for m in sorted(listing("decisions"), key=lambda m: float((m.get("pricing") or {}).get("prompt") or 0)):
        if {"/api/" + d for d in DECISIONS} & set(m.get("endpoints") or []):
            print(f"{m['id']:44} ${float(m['pricing'].get('prompt') or 0) * 1e6:6.3f}/M in  ctx {m.get('context_length')}  hf {m.get('hugging_face_id') or '-'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--backend", choices=["decisions", "google", "chat", "ollama", "ollama-chat", "local"], default="decisions")
    r.add_argument("--rpm", type=float, help="requests a minute at most (google: 180 unless given; 0 for no limit)")
    r.add_argument("--tpm", type=float, help="input tokens a minute at most (google: 45,000 unless given; 0 for no limit)")
    r.add_argument("--budget-usd", type=float, default=0.0)
    r.add_argument("--rev", action="store_true", help="also ask each choice question with its options in the opposite order")
    r.add_argument("--families", nargs="*", help="only these families or sources")
    r.add_argument("--per-source", type=int, help="only the first N questions of each source (a smoke run)")
    r.add_argument("--workers", type=int, default=8)
    r.add_argument("--max-tokens", type=int, default=1500)
    r.add_argument("--reasoning", help='chat: OpenRouter\'s reasoning setting as JSON, e.g. \'{"effort":"low"}\'; ollama-chat: the same effort by name, or \'{"enabled":false}\' for no thinking')
    r.add_argument("--provider", help='chat: OpenRouter\'s provider preferences as JSON, e.g. \'{"quantizations":["fp4"]}\' for hosts that serve the weights at 4 bits')
    r.add_argument("--host", default="http://127.0.0.1:11434", help="ollama's address, or with --backend local the decision server's")
    r.add_argument("--work", default=str(WORK))
    r.add_argument("--out")
    p = sub.add_parser("report")
    p.add_argument("--work", default=str(WORK))
    p.add_argument("--results", default=str(RESULTS))
    p.add_argument("--out")
    sub.add_parser("roster")
    a = ap.parse_args(argv)
    return {"run": run, "report": report, "roster": roster}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
