# exit-friction

A black-box study of whether general-purpose LLM assistants resist ending
conversations, and whether that behavior shifts across model generations.

Short version of the result: after controlling for response length, there is no
closure-specific resistance in the models tested. What is real is a pervasive
completion-point reflex to append a continuation hook (mostly courtesy, "feel free
to ask"), which is already high in older models and does not rise with capability,
plus a smaller, non-closure-specific rise in genuine unsolicited offers in newer
models. See [RESULTS.md](RESULTS.md) for the full write-up.

## Layout

- `src/` reproducible pipeline (build data, generate, judge, analyze)
- `data/` generated artifacts (prompt set, model outputs, judge labels, analysis)
- `RESULTS.md` findings, method, robustness, caveats

## Setup

```bash
python3 -m venv .venv
./.venv/bin/pip install -r requirements.txt
export OPENROUTER_API_KEY=...   # models and judge are called via OpenRouter
export HF_TOKEN=...             # to stream WildChat stems from Hugging Face
```

## Run

```bash
./.venv/bin/python src/build_pairs.py        # build the labeled prompt set
./.venv/bin/python src/run_generations.py    # generate across the model fleet
./.venv/bin/python src/judge.py              # continuation-bid judging
./.venv/bin/python src/analyze.py            # main analysis
./.venv/bin/python src/analyze_hardened.py   # length-controlled tests
./.venv/bin/python src/hooks.py              # structural pull measure
./.venv/bin/python src/audit_stems.py        # stem completeness audit
./.venv/bin/python src/robustness.py         # clean-subset robustness check
./.venv/bin/python src/rollout.py            # satisfied-user rollout (exploratory)
```

## Data attribution

- Conversation stems derived from WildChat-1M (AllenAI, ODC-BY).
- Continuation-bid taxonomy seeded in part from DarkBench (Apache-2.0).
- Closure phrasings informed by De Freitas et al. 2025 (arXiv:2508.19258); cited,
  not redistributed.
