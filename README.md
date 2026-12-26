# A biology decision eval

2,404 questions of the kind a biologist's agent has to decide on, each with an answer that did not come from a
model, and the answers twenty-two models gave to them in November and December 2026. Three larger chat models answered
part of the set in December, and one open chat model answered part of it again from a file on a laptop.

A decision model takes a state and a typed question (yes or no, or one of a list) and returns a probability for
every answer, with no generated text. This eval asks what the existing ones can already decide in biology. It is an
eval only: nothing here is a training set, and no source is split for training.

## The questions

| family | the decision | source | where the label comes from | questions |
|---|---|---|---|---|
| evidence | Does this text support, contradict or not address this claim? | SciFact, PubMedQA, HealthVer | annotators | 502 |
| context | Is this study about humans, mice, rats, knockout mice? | PubMed abstracts, 2014 to 2019 | the MeSH terms NLM's indexers gave the paper | 320 |
| prior | What does perturbing X do? No evidence in the state. | core essential genes, ChEMBL drug mechanisms, TRRUST | screens; curators | 440 |
| validity | Is this analysis valid for this design? | generated: confounded sample sheets, pseudoreplication, leakage | computed, or the generator's rule | 260 |
| numeric | Is this stated number right for these values? | generated | computed | 162 |
| same | Are these two names one gene? Which paper bears on this claim? | NCBI Gene synonyms; SciFact | the synonym table; annotators | 360 |
| holdup | Was this trial stopped early? Was this paper later retracted? | ClinicalTrials.gov; PubMed | what happened afterwards | 360 |

`questions/items.jsonl` holds 1,564 of them whole. One line is one question:

    {"id": "numeric-0000", "family": "numeric", "source": "numeric", "type": "noul",
     "state": "Values: 2, 20, 11, 35\nStatement: The mean of these values is 17.",
     "instructions": "Is the number in the statement correct for the values given?",
     "criteria": {"true": "The stated number is correct", "false": "The stated number is wrong"},
     "label": "true", "label_source": "computed", "probe": "numeric", "meta": {"kind": "mean", "true": "17", "said": "17"}}

`type` is `noul` for a yes-or-no question, with a `criteria` for each answer, or `choice`, with `options` keyed
a, b, c and `names` saying what each key stands for. `label` is the right answer. `label_source` says where it came
from: `human` annotation, `derived` by a fixed rule, `computed`, or a later `outcome`. `meta` holds the record the
question was built from: a PMID, a trial number, a claim, a gene.

### The 840 that come without their text

`questions/items-withheld.jsonl` holds the other 840. Of these, 640 ask about a PubMed abstract (PubMedQA 160, the
context family 320, retraction 160), and an abstract belongs to its publisher or its authors. The other 200 ask
about a ClinicalTrials.gov record, and ClinicalTrials.gov asks anyone who passes its records on to keep them
current, which a dated file cannot do. So neither is copied here. Each of these lines has the question's id, its
label, its PMID or trial number, an empty `state` (and for PubMedQA an empty `instructions`, which is the paper's own
question), and under `withheld` the sha256 of each piece left out.

    python3 -I rebuild.py

fetches PubMedQA's own file from its repository, 428 records from PubMed (some papers are asked about twice) and
200 from ClinicalTrials.gov, puts each piece back, and compares it with its hash. It writes the full set to
`bench/.work/biodecide/items.jsonl`, where the scripts look for it. When every hash matches, that file is byte for
byte the set the recorded answers were given on, and the script says so.

On 2026-12-04 every one of the 840 matched. Records get revised: an erratum or a retraction notice on a paper, an
edited summary on a trial. A question whose text no longer matches is named and left out, or kept as it now reads
with `--keep-changed`. `rebuild.py --help` says how to use files you already have. It sends no key and names nobody.

## The answers

`bench/results/biodecide/<model>.jsonl` holds one line for each question a model was asked: the question's id, the
probability it gave every answer, its pick, the cost and the time. No line holds any of a question's text. Eight
models answered on 2026-11-13: Liquid d1-ultra, Gemini Decision 1, Baseten Mammoth-1, Perplexity's pplx-decider v1.3
and flash v1.2, Typesafe Jev 1.13 and 1.14, and a chat model (DeepSeek V4 Flash) for comparison. Seven newer decision
models answered on 2026-12-18: Gemini Decision 2, Liquid d1.3-ultra, Baseten Bison-1, Typesafe Jev 1.16, Nace AI Drex
Max v2, OpenAI GPT-6 Luna Decisions and NVIDIA Nemotron 3.5 Decision 8B. Four more answered on 2026-12-22 and 12-23
(UTC): the decision model Levanto Sage 2 and three chat models, DeepSeek V4.1 Flash and Thinking Machines' Inkling 2
Small and Inkling 2 Mini. Meta's open-weight chat model Muse Glimmer 1.5 answered on 2026-12-24. `local/` holds the
two open-weight Strands Decider models (12B and E4B) and, on part of the set, Muse Glimmer 1.5 from a file on one
laptop. `frontier/` holds three larger chat models on part of the set. A section below describes each.

A chat model writes its pick, so its lines hold no probabilities. The two DeepSeek models and Inkling 2 Mini ran with
reasoning off. Inkling 2 Small refuses that setting and ran at low effort. OpenRouter lists reasoning as mandatory
for Muse Glimmer 1.5, which also ran at low effort. Several hosts serve the open-weight chat models, at different
precisions, and each hosted chat line from 2026-12-22 on names its host under `provider`. Sage 2 declined 152 of the
982 choice questions. A declined question is a line with `refused`, was billed, and counts as wrong.

Correct, percent, by family, with the number of questions in the header:

| model | evidence (502) | context (320) | prior (440) | validity (260) | numeric (162) | same (360) | holdup (360) | all | asked | cost |
|---|---|---|---|---|---|---|---|---|---|---|
| always the commonest label | 35 | 50 | 50 | 50 | 52 | 39 | 50 | 45 | - | - |
| `google-gemini-decision-2` | 72 | 89 | 95 | 95 | 99 | 78 | 64 | 83 | 2404 | $0.100 |
| `thinkingmachines-inkling-2-small` | 71 | 88 | 93 | 98 | 99 | 74 | 62 | 81 | 2404 | $0.531 |
| `liquid-d1.3-ultra` | 77 | 85 | 92 | 92 | 98 | 71 | 58 | 80 | 2404 | $0.037 |
| `liquid-d1-ultra` | 77 | 86 | 91 | 90 | 99 | 69 | 59 | 80 | 2404 | $0.037 |
| `google-gemini-decision-1` | 77 | 87 | 92 | 89 | 93 | 72 | 54 | 79 | 2404 | $0.109 |
| `meta-muse-glimmer-1.5` | 70 | 89 | 90 | 96 | 99 | 67 | 61 | 79 | 2404 | $0.658 |
| `baseten-mammoth-1` | 79 | 89 | 86 | 91 | 97 | 71 | 52 | 79 | 2404 | $0.076 |
| `baseten-bison-1` | 78 | 88 | 87 | 91 | 98 | 66 | 54 | 78 | 2404 | $0.107 |
| `perplexity-pplx-decider-v1.3-free` | 77 | 88 | 86 | 92 | 98 | 68 | 51 | 78 | 2404 | $0.000 |
| `typesafe-jev-1.16` | 74 | 88 | 87 | 93 | 98 | 68 | 50 | 77 | 2404 | $0.039 |
| `deepseek-deepseek-v4.1-flash-1214` | 72 | 88 | 91 | 81 | 65 | 71 | 67 | 77 | 2404 | $0.030 |
| `nace-ai-drex-max-v2` | 75 | 89 | 85 | 91 | 97 | 63 | 51 | 76 | 2404 | $0.064 |
| `typesafe-jev-1.14` | 74 | 87 | 90 | 75 | 94 | 66 | 51 | 75 | 2404 | $0.054 |
| `typesafe-jev-1.13` | 74 | 86 | 88 | 78 | 93 | 66 | 50 | 75 | 2404 | $0.079 |
| `levanto-sage2` | 71 | 88 | 82 | 90 | 86 | 64 | 50 | 74 | 2404 | $0.116 |
| `openai-gpt-6-luna-decisions` | 71 | 87 | 86 | 83 | 75 | 68 | 50 | 74 | 2404 | $0.122 |
| `nvidia-nemotron-3.5-decision-8b` | 72 | 82 | 82 | 77 | 95 | 64 | 53 | 73 | 2404 | $0.051 |
| `deepseek-deepseek-v4-flash` | 72 | 88 | 86 | 63 | 69 | 59 | 59 | 72 | 2404 | $0.057 |
| `perplexity-pplx-decider-flash-v1.2` | 77 | 83 | 74 | 75 | 82 | 60 | 50 | 71 | 2404 | $0.011 |
| `thinkingmachines-inkling-2-mini` | 71 | 88 | 71 | 78 | 69 | 62 | 49 | 69 | 2404 | $0.098 |
| `StrandsAgents-strands-decider-12B-gemma4-v2-2611` | 77 | 86 | 83 | 85 | 98 | 64 | 49 | 76 | 2404 | $0.000 |
| `StrandsAgents-strands-decider-E4B-gemma4-v2-2611` | 72 | 85 | 73 | 81 | 81 | 64 | 50 | 71 | 2404 | $0.000 |

    python3 bench/biodecide/bd_ask.py report

prints that table for the twenty hosted models, with calibration, the probes and a breakdown by source. It needs
nothing fetched: it reads `bench/biodecide/items-index.jsonl`, which lists every question without its text. Add
`--results bench/results/biodecide/local` for the two open ones. That report also has a row for each of Muse Glimmer
1.5's two local files, which hold 491 and 100 questions. `asked` gives the number, and a row's percentages are of the
questions it was asked.

### Three larger chat models, on part of the set

`bench/results/biodecide/frontier/` holds the answers of Claude Sonnet 5.5 and Claude Opus 5.5, asked on 2026-12-18,
and of Claude Sonnet 5.6, asked on 2026-12-23 (UTC). All three ran through OpenRouter with the prompt the other chat
models were given. The questions are a random part of the set: half of each source, ordered by the SHA-256 of each
id. Each run answered the first questions of that order until a spending cap or the account's credit stopped it, so
the 100 and the 91 below are the first of the 491. Sonnet 5.6 got the 491 that Sonnet 5.5 had answered.

| model | reasoning | questions | right | d1-ultra right on the same | cost a question |
|---|---|---|---|---|---|
| Claude Sonnet 5.5 | low | 491 | 383 (78.0%) | 386 (78.6%) | $0.0015 |
| Claude Sonnet 5.5 | high | 100 | 74 | 81 | $0.0019 |
| Claude Opus 5.5 | high | 91 | 73 | 73 | $0.0044 |
| Claude Sonnet 5.6 | low | 491 | 415 (84.5%) | 386 (78.6%) | $0.0014 |

d1-ultra cost $0.00001 a question. Gemini Decision 2, the most accurate decision model here, was right on 402 of the
491 (81.9%), on 80 of the 100 and on 72 of the 91, at $0.00003 a question. OpenRouter lists reasoning as mandatory
for all three chat models, so `low` is the least that could be asked. On 91 questions a difference of eight points
either way stays open. A line with an `error` is a request the provider refused; it is kept and not counted.

Sonnet 5.6 is 5.9 points ahead of d1-ultra on the 491 (95% interval 2.5 to 9.3) and 2.6 ahead of Gemini Decision 2
(0.2 behind to 5.5 ahead). The 46 questions that ask whether two names are one gene carry most of that lead. On them
Sonnet 5.6 was right on 45, Sonnet 5.5 on 28, d1-ultra on 22 and Gemini Decision 2 on 33. On the other 445 the four
were right on 370, 355, 364 and 369. I split the questions that way after seeing the lead, so it needs a second
sample. No command here prints the split; those questions are the ones whose id starts with `alias-`.

`frontier/thinkingmachines-inkling-2-mini-low.jsonl` holds Inkling 2 Mini again, with reasoning at low effort, on the
first 500 questions of the same order. It was right on 380 of them, against 352 with reasoning off.

    python3 bench/biodecide/bd_split.py keep
    python3 bench/biodecide/bd_split.py swap --frontier bench/results/biodecide/frontier/anthropic-claude-sonnet-5.5.jsonl
    python3 bench/biodecide/bd_split.py swap --frontier bench/results/biodecide/frontier/anthropic-claude-sonnet-5.6.jsonl
    python3 bench/biodecide/bd_split.py pair --a bench/results/biodecide/liquid-d1-ultra.jsonl --b bench/results/biodecide/frontier/anthropic-claude-opus-5.5.jsonl

`keep` prints how many answers each decision model gives at a confidence or above and how many of those are right:
d1-ultra gives 47.5% of its answers at 0.9 or more and is right on 95.0% of them. It lists the models that gave
every question a probability, so Sage 2 is not in it. `swap` sets a chat model beside a decision model on the
questions both answered, split at that confidence. On d1-ultra's 243 answers at 0.9 or more Sonnet 5.5 was right on
221 and d1-ultra on 224, and on the other 248 each was right on 162. `--keeper` names another decision model's file:
on Gemini Decision 2's 312 answers at 0.9 or more Sonnet 5.5 was right on 273 and Gemini Decision 2 on 287. With
Sonnet 5.6 the same split reads differently. On d1-ultra's 243 answers at 0.9 or more Sonnet 5.6 was
right on 228 and d1-ultra on 224, and on the other 248 Sonnet 5.6 was right on 187 and d1-ultra on 162. Keeping
d1-ultra's 243 answers and sending Sonnet 5.6 the rest gives 411 right for $0.456, against 415 for $0.704 with
Sonnet 5.6 on every question. `pair` compares any two files of answers. None of the three needs anything fetched.
`bd_ask.py report` leaves these files out of its table, because it reads only the files directly in the results
folder.

### An open chat model, hosted and on a laptop

Muse Glimmer 1.5 is Meta's open-weight chat model of 30 billion parameters. Its 4-bit file is 15.7 GB and runs on a
Mac with 48 GB of memory. `bench/results/biodecide/meta-muse-glimmer-1.5.jsonl` holds its answers to the whole set,
given on 2026-12-24 by hosts on OpenRouter that list the weights at 4 bits: PrimeIntellect on 1,259 questions,
DeepInfra on 1,138 and Io Net on 7. They were right on 1,905 of the 2,404 (79.2%), against 1,916 for d1-ultra and
1,986 for Gemini Decision 2. The 2,404 answers cost $0.658, against $0.026 and $0.069 for theirs. The score table
gives $0.037 and $0.100 for those two because it also counts the 982 choice questions they were asked again with the
options in the opposite order.

`bench/results/biodecide/local/muse-glimmer-1.5-30b-q4_K-text.jsonl` holds the answers of the 4-bit file itself,
served by Ollama on one Mac on 2026-12-25, to the 491 questions the Sonnet models answered.
`muse-glimmer-1.5-30b-q4_K-text-again100.jsonl` holds the first 100 of those questions, asked a second time. Both
ran at low effort, one request at a time. Their lines name no `provider` and cost nothing.

| on the 491 questions | where it ran | right | dollars | median seconds a question |
|---|---|---|---|---|
| Gemini Decision 2 | hosted | 402 (81.9%) | 0.014 | 0.3 |
| d1-ultra | hosted | 386 (78.6%) | 0.005 | 0.7 |
| Muse Glimmer 1.5, the 4-bit file | one Mac | 380 (77.4%) | 0 | 8.3 |
| Muse Glimmer 1.5, 4-bit copies | hosted | 377 (76.8%) | 0.137 | 1.2 |
| Strands Decider E4B | the same Mac | 345 (70.3%) | 0 | 0.1 |

The file is 0.6 points ahead of the hosted copies (95% interval 1.9 behind to 3.1 ahead) and 1.2 behind d1-ultra
(5.0 behind to 2.6 ahead). The file and the hosted copies gave the same pick on 451 of the 491. The file's two runs
of the 100 gave the same pick on 95 and were right on 81 and 78. The 491 questions took 73 minutes.

    python3 bench/biodecide/bd_split.py pair --a bench/results/biodecide/meta-muse-glimmer-1.5.jsonl --b bench/results/biodecide/local/muse-glimmer-1.5-30b-q4_K-text.jsonl
    python3 bench/biodecide/bd_split.py pair --a bench/results/biodecide/liquid-d1-ultra.jsonl --b bench/results/biodecide/local/muse-glimmer-1.5-30b-q4_K-text.jsonl
    python3 bench/biodecide/bd_split.py pair --a bench/results/biodecide/local/muse-glimmer-1.5-30b-q4_K-text.jsonl --b bench/results/biodecide/local/muse-glimmer-1.5-30b-q4_K-text-again100.jsonl

`pair` prints the counts, the cost, the time and the interval of the first two comparisons, and the 81 and 78 of
the third. No command here prints how often two files gave the same pick: compare the `pick` of the lines that have
the same `item`. The local run's command was `bd_ask.py run --backend ollama-chat --reasoning '{"effort":"low"}'
--max-tokens 1500 --workers 1`, and `bench/biodecide/README.md` describes that backend.

### Gemini Decision 2 as the gate

A decision model can also sit at the end of a check on a claim. A chat model (Claude Haiku 5.5) writes the arithmetic
or the signed links the claim rests on, and a program works them out. The decision model then says whether the
evidence supports the claim and whether it contradicts it. In November the gate was d1-ultra or Gemini Decision 1.
On 2026-12-19 Gemini Decision 2 answered the same two questions about every recorded set of controls, alone and
behind the program, with what Haiku had already written, so only the decision model differs. Its rows are the
`decide-google-gemini-decision-2.jsonl` files beside the other two models' in `extract/`, `links/`, `papers/`,
`papers/second/`, `override/`, `override/overreach/` and `override/told/`.

The largest set is 192 controls written from 64 PubMed abstracts in two rounds: 64 percentages and 128 claims about
the direction of an effect, half of them right and half wrong.

| on the 192 controls | d1-ultra | Gemini Decision 1 | Gemini Decision 2 |
|---|---|---|---|
| verdicts right, the model alone | 133 | 136 | 154 |
| verdicts right, behind the program | 188 | 186 | 182 |
| wrong claims passed behind the program, of 96 | 0 | 0 | 0 |
| right percentages sent back behind the program, of 32 | 2 | 2 | 0 |
| right direction claims passed behind the program, of 64 | 62 | 61 | 57 |

    python3 bench/biodecide/bd_papers.py report
    python3 bench/biodecide/bd_papers.py report --round second

print each round with a row for each model. The table adds the two direction rows of each round to its percentage
row marked `rounding confirmed` in the first round and `as shipped now` in the second. `bd_links.py report` and
`bd_override.py report` (also with `--set overreach`) print three more sets in the same way, and none of these
reports asks a model. `bd_extract.py report` and `bd_told.py report` stop in this folder, because they also read the
controls of an earlier checker qualification that is not here; the rows they would count are in `extract/` and
`override/told/`. Every set is counted under the rule it was recorded with. The gate in the agent demonstrations
also holds a claim as unknown when its support is under 0.5. Under that rule Gemini Decision 2 passes 41 of the 64
right direction claims, d1-ultra 62 and Gemini Decision 1 57; no report prints those three figures.

`bench/results/biodecide/agent_v1/verdicts-google-gemini-decision-2-20261219/` and the folder of the same name under
`agent_v2/` hold Gemini Decision 2's verdicts on the first proposal of each of the 33 starts of the two agent
demonstrations. One line of `verdicts.jsonl` is one start: whether the proposal was right, the verdict the
demonstration's own gate gave (`run`), and under `alone` and `checked` this model's verdict, its two probabilities,
the cost and the time. Alone and behind the program it sent back all 16 wrong drafts and passed all 17 right
answers. d1-ultra sent back 14 of the 16. No agent ran with Gemini Decision 2 as its gate, so no repair follows these
verdicts. All of these requests together cost $0.045.

`bench/biodecide/README.md` describes every script: the builder, the runner, the checks a program can make in
front of a model, and two small demonstrations of that arrangement inside an agent's loop.

## Asking a model yourself

After `rebuild.py`, with an OpenRouter key in a file named `.env` in this folder (`OPENROUTER_API_KEY=...`):

    python3 bench/biodecide/bd_ask.py roster
    python3 bench/biodecide/bd_ask.py run --model liquid/d1-ultra --budget-usd 0.12 --out my-run.jsonl

One pass is about 580,000 input tokens. `--budget-usd` stops the run before it spends more than you say. Without
`--out` a run adds to the recorded file of that model, so give one.

## What is not in this folder

This is an export from a larger, private repository. Left behind:

- The long write-up of the results (`RESULTS.md`, which `bench/biodecide/README.md` links to) and the reading
  written before each agent run. They are a working log and are not ready to be read by others.
- The checkpoint runner. Commands that put a decision model behind it need it and will not run from here: `decide`
  in `bd_links.py`, `bd_papers.py`, `bd_override.py` and `bd_told.py`, and all of `bd_agent.py`. What they recorded
  is here.
- `bd_local.py` and `bd_cloud.py`, which ran the Strands Decider models on one laptop and on a rented GPU, and
  `bd_bench.py`, which graded the private repository's own jobs. `bench/biodecide/README.md` still mentions them
  and some folders that go with them (`pilot_v1/`, `hard_v1/`, `cloud/`).
- The transcripts of the agent demonstrations, and the requests behind Gemini Decision 2's verdicts on them. Their
  task sets (`agent_v1/`, `agent_v2/`), each run's report and those verdicts are here.
- The raw downloads. `python3 -I bench/biodecide/bd_build.py fetch` gets them again, but the PubMed, ChEMBL and
  ClinicalTrials.gov samples are drawn when fetched, so a fresh fetch builds a different sample of the same kind.
  For the recorded sample, use `rebuild.py`.

## What this does not show

- Labels are not truth. A paper not marked retracted may be unsound. A trial ends early for money as often as for
  futility. MeSH terms record what an indexer saw. TRRUST and ChEMBL record what curators read.
- The essential-gene questions are easy: ribosomal proteins against olfactory receptors. They anchor the scale.
- The validity and numeric families are templates. A model that learns the templates has not learned statistics.
- Prior questions test memory. A hosted model may have seen any of these sources in training, the benchmarks most
  of all, so a high score there is recall as much as reading. Once this folder is public, that holds for all of it.
- Text only: no images, no tables of real data, no sequences. One question a request.
- Every source was read on 2026-11-13. The trial and retraction labels say what had happened by then.

## How it was made

The scripts and most of the prose were written with AI coding assistants under the author's direction; the licences
here grant whatever rights the author holds.

## Terms

The code is under the Apache License 2.0 (`LICENSE`). The questions, the answers and the write-ups are under
CC BY-SA 4.0, and each source keeps its own terms: `LICENSE-DATA.md` lists them, with what was taken from each and
what was changed. `MANIFEST.json` lists every file here with its size and sha256.
