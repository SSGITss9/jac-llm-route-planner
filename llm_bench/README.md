# LLM-Advisor Benchmark

Measures how well LLMs read shortest-path benchmark numbers through `advisor.jac`.
Design: `LLM_BENCHMARK_DESIGN.md` (in the project). Run everything from the `sp_sandbox` folder.

## 1. Make the scenarios (once, ~1 minute, no LLM)

```bash
.venv/bin/python llm_bench/make_scenarios.py
```

Creates 24 frozen files in `llm_bench/scenarios/` (8 real, 4 shuffled, 12 counterfactual).
Run it with nothing heavy running, since the real files contain timings. Don't regenerate
mid-study (`--force`), or results from before and after won't be comparable.

## 2. Pilot (4 calls, a few minutes)

```bash
.venv/bin/python llm_bench/run_bench.py --backend ollama --model deepseek-r1:8b --pilot
.venv/bin/python llm_bench/score_bench.py --pilot
```

## 3. Full runs (72 calls per model; one model at a time)

```bash
.venv/bin/python llm_bench/run_bench.py --backend ollama   --model deepseek-r1:8b
.venv/bin/python llm_bench/run_bench.py --backend lmstudio --model google/gemma-4-12b
.venv/bin/python llm_bench/run_bench.py --backend lmstudio --model qwen/qwen3.8-27b
.venv/bin/python llm_bench/run_bench.py --backend gemini   --model gemini-3.8-flash
.venv/bin/python llm_bench/score_bench.py
```

- **Resumable:** stop any time (Ctrl-C); re-run the same command to continue. Finished calls are
  skipped; timeouts and errors are retried.
- `--max-calls 20` stops after 20 calls (handy for a short session).
- `--timeout 900` raises the per-call limit (default 600 s for LM Studio, 180 s otherwise).
- After a local timeout the runner pauses (`--cooldown`, default 240 s) so the abandoned generation
  can finish; otherwise the next call queues behind it and times out too.
- Gemini waits and retries on 503/429 and stops cleanly when the quota runs out.

## Prompt versions

- `v1`: original prompt (the runner's default, so v1 results stay reproducible).
- `v2`: eligibility rules + compare-first. **The advisor's default since 2026-11-26.**
- `v3`: the eligible candidates for each question are listed in the input; the model only compares numbers.

## Prompt v2 / v3 runs

```bash
.venv/bin/python llm_bench/run_bench.py --backend lmstudio --model google/gemma-4-12b --prompt v2 --repeats 1
```

Use `--prompt v3` likewise. Results go to `results/<model>.v2.jsonl` / `.v3.jsonl`; the scorer reports each prompt version separately.

## Files

| File | What it does |
|---|---|
| `bench_common.py` | Reference picks, clear/close labels, rationale checks, confidence intervals |
| `make_scenarios.py` | Builds the 24 scenarios |
| `run_bench.py` | Calls the advisor once per scenario × repeat; appends to `results/<model>.jsonl` |
| `score_bench.py` | Writes `results/summary.json` and `summary.csv`, prints a table |
