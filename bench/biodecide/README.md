# A biology decision eval

Decision models answer typed questions (yes/no, or one of a list) about a state and return a probability for every
answer, with no generated text. This eval asks what the existing ones can already decide in biology, before anyone
trains one for it: 2,404 questions in seven families, each with a label that did not come from a model.

It is an eval only. Nothing here is a training set, and no source is split for training.

## The families

| family | the decision | source | where the label comes from | questions |
|---|---|---|---|---|
| evidence | Does this text support, contradict or not address this claim? | SciFact, PubMedQA, HealthVer | annotators | 502 |
| context | Is this study about humans, mice, rats, knockout mice? | PubMed abstracts, 2014 to 2019 | the MeSH terms NLM indexers gave the paper | 320 |
| prior | What does perturbing X do? No evidence in the state. | core essential genes (Hart), ChEMBL drug mechanisms, TRRUST | screens; curators | 440 |
| validity | Is this analysis valid for this design? | generated: confounded sample sheets, pseudoreplication, leakage | computed (design rank) or the generator's rule | 260 |
| numeric | Is this stated number right for these values? | generated | computed | 162 |
| same | Are these two names one gene? Which paper bears on this claim? | NCBI Gene synonyms; SciFact | the synonym table; annotators | 360 |
| holdup | Was this trial stopped early? Was this paper later retracted? | ClinicalTrials.gov; PubMed | what happened afterwards | 360 |

Three probes sit inside these:

- **numeric**: a wrong number is one people arrive at (the sum for the mean, the unsorted middle for the median, the
  inverse fold change). The probe counts false statements approved at 0.8 or more.
- **no option fits**: in a quarter of the routing questions the paper holding the evidence is left out, and the right
  answer is the option saying none of the listed papers bears on the claim.
- **order**: `--rev` asks every choice question again with the options in the opposite order under the same keys.

## Run it

    python3 -I bench/biodecide/bd_build.py fetch        # about 40 MB of public files, into bench/.work/biodecide/raw/
    python3 -I bench/biodecide/bd_build.py make         # -> bench/.work/biodecide/items.jsonl, manifest.json
    python3 bench/biodecide/bd_ask.py roster            # the decision models OpenRouter lists, with prices
    python3 bench/biodecide/bd_ask.py run --model liquid/d1-ultra --budget-usd 0.12 --rev
    python3 bench/biodecide/bd_ask.py run --model google/gemini-decision-1 --backend google --budget-usd 0.15 --rev
    python3 bench/biodecide/bd_ask.py run --model deepseek/deepseek-v4-flash --backend chat --budget-usd 0.15
    python3 bench/biodecide/bd_ask.py report

`--backend google` asks Google's own endpoint with `GEMINI_API_KEY` from the repository's `.env`. It is there because an
OpenRouter account that enforces zero data retention is refused Gemini Decision 1. Requests are paced to the free tier's
limits (200 requests and 50,000 tokens a minute), so a pass takes about a quarter of an hour; `--rpm` and `--tpm` raise
them for a paid key. Google's terms treat the two tiers differently on what it may do with the content sent.

`--backend chat` asks a chat model the same question in prose and reads the pick it writes, so its rows hold no
probabilities. `--reasoning` passes OpenRouter's reasoning setting as JSON, and a row names the host that served it
(`provider`). `--provider` passes OpenRouter's host preferences as JSON, for example `'{"quantizations":["fp4"]}'` to
allow only hosts that serve the weights at 4 bits. `--backend ollama-chat` asks a chat model served by Ollama on this machine the same question and bills
nothing. When a decision model declines a question, the row is kept with `refused` and its bill, and `report` counts
it as wrong.

The build is seeded: the same raw files give the same items (`manifest.json` holds the hash of each raw file and of the
items). The PubMed, ClinicalTrials.gov and ChEMBL samples are drawn when fetched, so a fresh fetch gives a different
sample of the same kind. One pass over all questions is about 580,000 input tokens, 860,000 with `--rev`.

`items-index.jsonl` lists every item without its text: its family, its label, and the PMID, trial, claim or gene it
was built from. `report` scores the recorded rows from it when the items have not been built, and its ids say which
records the dated samples drew.

Both scripts use the standard library only. The builder runs isolated (`-I`) because it reads other people's files.
The runner sends no header naming this repository. Rows under `bench/results/biodecide/` hold question ids and
probabilities, never source text; the items themselves stay in the git-ignored work folder, because the abstracts and
trial records are other people's text.

## Against a larger chat model

    python3 bench/biodecide/bd_split.py keep                                      # answers kept at a confidence: no model asked
    python3 bench/biodecide/bd_split.py sample --out bench/.work/biodecide/half   # half of each source, in a fixed random order
    python3 bench/biodecide/bd_ask.py run --model anthropic/claude-sonnet-5.5 --backend chat --reasoning '{"effort":"low"}' \
        --max-tokens 1500 --work bench/.work/biodecide/half --budget-usd 0.75 \
        --out bench/results/biodecide/frontier/anthropic-claude-sonnet-5.5.jsonl
    python3 bench/biodecide/bd_split.py swap --frontier bench/results/biodecide/frontier/anthropic-claude-sonnet-5.5.jsonl
    python3 bench/biodecide/bd_split.py pair --a <rows> --b <rows>                # two files of answers, on the questions both hold

`bd_split.py` asks what a decision model can take off a larger chat model. `keep` counts the answers a model gives at a
confidence or above and how many of those are right. `sample` draws half of each source by the SHA-256 of the ids and
writes it in that order, so a run that a spending cap stops has asked a random part of the half. `swap` sets the chat
model's answers beside a decision model's on the questions both answered, split at the confidence, with what each
split costs. `pair` compares two files of answers with an exact sign test. The script's docstring holds the reading,
written before the first request. The rows are in `bench/results/biodecide/frontier/`, and `report` leaves them out of
its table because it reads only the files directly in the results folder. Claude Sonnet 5.6 answered the 491 questions
Sonnet 5.5 had answered, with the same command under its own name (`sample --first 491` writes those questions).

## Building a better one

Three scripts ask whether a better decision model for these questions can be built, in rising order of cost.

    python3 bench/biodecide/bd_layer.py combine                 # several recorded models together: no model asked
    python3 bench/biodecide/bd_layer.py offsets                 # an offset per answer, fitted per source: no model asked
    python3 bench/biodecide/bd_layer.py evaluate                # checks and offsets as one layer, on the eval: no model asked
    python3 -I bench/biodecide/bd_train.py fetch                # about 64 MB more of public records, into bench/.work/biodecide/raw_train/
    python3 -I bench/biodecide/bd_train.py make                 # training questions, none of them the eval's
    export BIODECIDE_READER_HOME=/path/with/room                # the encoder, a venv with torch and transformers, the runs
    PY=$BIODECIDE_READER_HOME/venv/bin/python
    $PY bench/biodecide/bd_reader.py train --name all           # about an hour on an M5 Pro
    $PY bench/biodecide/bd_reader.py train --name no-healthver --only evidence --without healthver
    $PY bench/biodecide/bd_reader.py answer --name all
    python3 bench/biodecide/bd_reader.py report
    E=$BIODECIDE_READER_HOME/ModernBERT-base-zeroshot-v2.0      # the same encoder, already trained on entailment (289 MB)
    $PY bench/biodecide/bd_reader.py train --name nli-zero --base $E --epochs 0     # as it comes: only a temperature
    $PY bench/biodecide/bd_reader.py train --name nli-all --base $E                 # then `answer`, as above
    $PY bench/biodecide/bd_reader.py train --name nli-no-healthver --base $E --only evidence --without healthver --epochs 5
    $PY bench/biodecide/bd_reader.py probe --name nli-zero      # the untrained encoder asked the claim alone
    python3 bench/biodecide/bd_reader.py compare                # the two starts side by side: no model needed

- **`bd_layer.py`** works on the rows already recorded. `combine` averages and routes between models, choosing on one
  half of the questions and scoring on the other. `offsets` fits, for each source, a number per answer and a
  temperature on half of that source's questions, and scores the other half.
- **`bd_checks.py`** answers what a computation or a table answers (design estimability, stated numbers, gene
  synonyms, the direction of an effect through a chain of signed links) from a state laid out in a way it knows, and
  says nothing otherwise.
- **The layer** puts the two around any model: `Layer(model, calibration, tables).decide(question)` in `bd_layer.py`
  answers by a check, by the model with that kind of question's offsets, or by the model alone, and says which.
  `evaluate` scores it on the eval, `pilot` on `pilot_v1/`, `grade` on the bench's grading job, and `fit` writes a
  calibration to `bench/results/biodecide/calibration/` for later use. None of them asks a model.
- **`bd_train.py`** builds training questions with the eval's own converters and wording. It leaves out every claim,
  abstract, trial, paper, gene and pair the eval asks about (`items-index.jsonl` names them) and refuses to write a
  set that names one.
- **`bd_reader.py`** trains a 150M-parameter biomedical encoder (BioClinical ModernBERT) to score each option of a
  question against the state. It needs `torch` and `transformers`, which are not in the repository's environment: on
  this machine they and the encoder are on the external disk. Its rows go to `bench/results/biodecide/reader/`.
  With `--base` it starts from another encoder. One that already has an entailment head keeps it: the text is read
  first, the question with its option second, and an option's score is the log-odds that it is entailed. `compare`
  sets that start beside the first, question by question, and averages it with each hosted model.

- **`bd_extract.py`** takes the checks to prose: a chat model writes the arithmetic behind a candidate's number as an
  expression, and an evaluator that accepts arithmetic and nothing else works it out. A claimed number agrees when it
  is the computed value to the digits it is written with (until 2026-11-24 only the exact value agreed, and a rounding
  got no verdict). Since 2026-11-27 the claimed number must also be one the candidate states, in digits or in words,
  or the check says nothing; this stops an extractor that writes the right answer where the candidate's value belongs
  (`bd_local.py guarded` counts what it changes). Since 2026-11-30 a number the candidate writes as a percentage
  also agrees when the computation gives it as a fraction (`run_check(..., percent=)`; of 516 recorded rows with a
  candidate it moves one, a right claim Qwen 3.6 had sent back). It does not stop one that copies the candidate's own wrong method;
  for that a second computation, asked without the candidate (`BLIND_PROMPT`, `blind_check`, `combined`), was tried
  on this machine's models on 2026-11-28 (`bd_local.py extract --kind blind`, `blinded`). Since 2026-11-30 the
  checkpoint runner (`bench/computed_checkpoint.py`) can ask an extractor on this machine (`extractor_host`), and
  then asks this second computation too, once per distinct question and evidence, and leaves the decision model
  alone where the two disagree; with a hosted extractor it asks as before (`bd_local.py checkpoints
  --extractor-host` runs the frozen controls that way). `freeze` fixes its fresh controls before any call; `extract`
  and `decide` spend a cent or two; `report` asks nothing.

- **`bd_links.py`** takes the direction check to prose the same way: a chat model writes down the signed links the
  evidence states, what the intervention moves and what the candidate says changes, and `bd_checks.response`
  follows them. `freeze` fixes both sets of controls before any call; `extract` and `decide` spend a cent or two
  (`decide` needs `PYTHONPATH=src`); `report` asks nothing. `PROMPT_2` is the instructions as mended after real
  abstracts: they say how the program matches names and have the model list its names before it uses them.
  `extract` and `report` take `--instructions mended` for it, with rows of their own in `links/mended/`.

- **`bd_papers.py`** runs both prose steps on real PubMed abstracts, with what each paper reports as the right
  answer: percentages a program finds beside their count and denominator, and the direction of a perturbation's
  effect in abstracts that also state the mechanism. `fetch` takes about 17 MB from PubMed; the abstracts stay in
  the work folder and `bench/results/biodecide/papers/frozen.json` holds the controls without them. `extract` and
  `decide` spend a few cents (`decide` needs `PYTHONPATH=src`); `report` asks nothing. There are two rounds: the
  first found a fault in each step, and `--round second` is both steps mended, on 32 abstracts the first did not
  use (`bench/results/biodecide/papers/second/`).

- **`bd_override.py`** asks whether a decision model's objection should stand over a number the program confirms.
  On the same 32 abstracts it puts the paper's own percentage into claims that are wrong for another reason: a
  second sentence that reverses another finding (beside the same sentence unreversed), and the number given to
  another group. It asks through `bd_papers.py`'s own `extract` and `decide`, for about three cents, and `report`
  counts three rules for an objection side by side. Its files are in `bench/results/biodecide/override/`.
  `--set overreach` is the harder kind of wrong claim: a conclusion at the abstract's strength beside one that
  overreaches it, with a floor on `supported` counted beside the shipped rule (`override/overreach/`).
  That floor is in `bd_extract.verdict` from 2026-11-28 (`floor=None` is the rule before), and `moves` lists what it
  changes in every recorded run without asking any model.

- **`bd_told.py`** tells the decision model what the program verified: where the program confirms a candidate's
  number, a note built from the evaluated expression is added to the evidence and the model is asked again. It
  uses the recorded extractions, costs about two cents, and counts the rule with and without the floor and the
  note (`bench/results/biodecide/override/told/`). The note itself is `bd_note.py`, which the checkpoint runner
  uses too.

- **`bd_misses.py`** sets the evidence questions every large model gets wrong beside what their sources record:
  PubMedQA's two annotations (one made without the paper's conclusion, as a model is asked here, and one with it),
  the HealthVer labels and the sentences SciFact marks. It also counts one reader's reading of each missed question,
  kept in `bench/results/biodecide/evidence-misses-reading.jsonl`. It needs the built items and the raw files, and
  asks no model.

- **In the checkpoint runner**: `bench/computed_checkpoint.py` is that extraction and check as a backend for
  `Checkpoints`, with the hosted Jev checker's accounting. `bench/qualify_computed.py --replay` runs both sets of
  controls through the runner from recorded answers, and `bench/full_agent_pilot.py --checker-computed` opts an agent
  run into it. Since 2026-11-30 the runner checks first and tells the decision model what the check confirmed
  (`bd_note.py`); `tell=False`, or `--no-note` in the replay, is the runner as it was. An expression that only
  restates the candidate's number confirms nothing: the check says nothing and the decision model decides alone
  (`run_check`; `restated=True` is the rule before). Run live with the note on 2026-11-30
  (`bench/results/checker-qualification-2026-11-30/`).

- **`bd_cloud.py`** asks an open decision model too large for this machine on a rented GPU: one SageMaker job in
  which nothing is trained serves the model to itself (`cloud/job.sh`) and runs the commands that ask a model served
  on a laptop. `dry` runs the whole job here against a stand-in server; `setup` makes a private bucket and a role
  that reaches only it; `launch` starts the job with a cap on its running time; `fetch` and `check` bring the rows
  back and set a second model's answers there beside the same weights' answers here. Run once, on 2026-12-02, for
  Strands Decider 12B (`bench/results/biodecide/local/cloud-biodecide-12b-20261202/`).

- **`bd_agent.py`** puts the checker inside an agent's loop: an agent with a shell in a sealed container works one of
  the five made-up tasks of `agent_v1/`, and its proposed answer gets three endings (no gate, the decision model
  alone, the decision model behind the program's check), with one repair after a gate's advice. Each task with a trap
  is also started from a wrong draft written in advance. `rehearse` runs all of it with a scripted agent and scripted
  replies; `container` checks the drafts in real containers for free; `run` is paid, on a ledger of its own. Run once,
  on 2026-12-02 (`bench/results/biodecide/agent_v1/run-20261202/`). `--tasks agent_v2` is a harder set of six, run on
  2026-12-03 with two agent models (`--agents`) and a verdict from the arrangement with the arithmetic asked a second
  time without the candidate (`--second-computation`); `run --resume` takes up a run that stopped
  (`bench/results/biodecide/agent_v2/run-20261203/`). `verdicts` asks another decision model about the first proposal
  of every start of a finished run, alone and behind the program, and reads what the extractor wrote back from the
  run's files; it asks no agent and repairs nothing. Run on 2026-12-19 for Gemini Decision 2
  (`verdicts-google-gemini-decision-2-20261219/` beside each run).

A model trained here has seen the eval's wording and thousands of labelled questions of each kind; the hosted models
have seen neither. The readers trained with a source left out are there to say what carries to a source never seen.

## How the results are read

This rule was written before any model was asked.

- A family is **served** when some decision model is right on at least 85% of it with a calibration error of at most
  0.08 (10 bins, on the confidence of its top answer).
- Otherwise it is a **gap**. If a chat model is at least 5 points ahead of the best decision model, the knowledge
  exists and decision models lack it. If nobody is 10 points above always giving the commonest label, nobody reads it.

The thresholds are a judgment, not a standard. A chat model is scored on accuracy only: it gives a letter, not a
probability.

The first results are in [RESULTS.md](RESULTS.md).

## The bench's own jobs

`bd_bench.py` asks a decision model the three jobs `typesafe/jev-1.13` has done in this bench: grading 352 recorded
answers, picking the brief's term for 16 questions, and the 26 frozen checkpoint controls. Each uses the inputs and
the rule recorded for Jev.

    PYTHONPATH=src python3 bench/biodecide/bd_bench.py grade --model liquid/d1-ultra --budget-usd 0.05
    PYTHONPATH=src python3 bench/biodecide/bd_bench.py route --model google/gemini-decision-1 --backend google --budget-usd 0.05
    PYTHONPATH=src python3 bench/biodecide/bd_bench.py check --model liquid/d1-ultra --budget-usd 0.02
    PYTHONPATH=src python3 bench/biodecide/bd_bench.py report --disagreements

`grade` reads the answers from git as they stood when Jev judged them (`JUDGED_AT`), because 96 were run again
afterwards and the results files hold the later ones. `check` needs the saved requests of the qualification run of
2026-10-10, which are not tracked.

## What this does not show

- **Labels are not truth.** A paper not marked retracted may be unsound. A trial ends early for money as often as for
  futility. MeSH terms record what an indexer saw. TRRUST and ChEMBL record what curators read.
- **The essential-gene questions are easy**: ribosomal proteins against olfactory receptors. They anchor the scale.
- **The validity and numeric families are templates.** A model that learns the templates has not learned statistics.
- **Prior questions test memory.** A hosted model may have seen any of these sources in training, the benchmarks most
  of all, so a high score there is recall as much as reading.
- **No images, tables of real data, or sequences.** Text only.
- **One question per request.** The interface allows many questions over one state; that is not used here.


## Controlled 960-question pilot

The [pilot findings](pilot_v1/FINDINGS.md) compare d1-ultra, Gemini Decision 1 and Jev 1.13 on 120 simulated cases,
each with eight controlled versions. The pilot tests which errors recur after one decisive fact changes, which are
repaired by supplied calculations, and which disappear with clearer wording. It preserves the original inputs,
ten audited corrections, all provider responses, and separate exploratory wording checks. See the
[pilot README](pilot_v1/README.md) for reproduction commands and limits.
