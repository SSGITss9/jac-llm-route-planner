"""Run the LLM-advisor benchmark for ONE model. Resumable; one call at a time.

Examples (from the sp_sandbox folder):
  .venv/bin/python llm_bench/run_bench.py --backend ollama   --model deepseek-r1:8b --pilot
  .venv/bin/python llm_bench/run_bench.py --backend lmstudio --model google/gemma-4-12b
  .venv/bin/python llm_bench/run_bench.py --backend lmstudio --model qwen/qwen3.8-27b
  .venv/bin/python llm_bench/run_bench.py --backend gemini   --model gemini-3.8-flash

Each call appends one JSON line to llm_bench/results/<model>.jsonl. Re-running the same command
skips calls that already finished (ok or format_fail) and retries timeouts and errors.
Order: repeat 1 of every scenario, then repeat 2, then repeat 3.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SANDBOX = HERE.parent
PILOT = ["real_s42_A", "shuf_s42_A", "cf_st_erdos-renyi_s42", "cf_memory_scale-free_s42"]
TRANSIENT = re.compile(r"\b(503|429)\b|UNAVAILABLE|overloaded|high demand|rate.?limit", re.I)
QUOTA = re.compile(r"RESOURCE_EXHAUSTED|quota", re.I)


def provider_model(backend: str, model: str) -> str:
    if backend == "ollama":
        return model if model.startswith("ollama") else f"ollama_chat/{model}"
    if backend == "lmstudio":
        return model if model.startswith(("openai/", "lm_studio/")) else f"openai/{model}"
    if backend == "gemini":
        return model if model.startswith("gemini/") else f"gemini/{model.split()[0]}"
    raise SystemExit(f"unknown backend {backend}")


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s)


def load_done(path: Path) -> set[tuple[str, int]]:
    done = set()
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("outcome") in ("ok", "format_fail"):
                done.add((r["scenario"], r["repeat"]))
    return done


def call_advisor(env: dict, scenario: Path, timeout: int, jac: str, script: str = "advisor.jac") -> dict:
    with tempfile.TemporaryDirectory() as td:
        out = Path(td) / "result.json"
        env = {**env, "ADVISOR_INPUT": str(scenario), "ADVISOR_RESULT_JSON": str(out)}
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                [jac, "run", script], cwd=str(SANDBOX), env=env,
                capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {"outcome": "timeout", "error": f"no answer within {timeout}s",
                    "wall_s": round(time.monotonic() - t0, 2)}
        wall = round(time.monotonic() - t0, 2)
        if out.exists():
            res = json.loads(out.read_text())
        else:
            tail = (proc.stdout + "\n" + proc.stderr).strip()[-1500:]
            res = {"outcome": "error", "error": f"advisor wrote no result (exit {proc.returncode}): {tail}"}
        res["wall_s"] = wall
        if res.get("outcome") == "error" and re.search(r"timeout|timed out", res.get("error", ""), re.I):
            res["outcome"] = "timeout"
        return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", required=True, choices=["ollama", "lmstudio", "gemini"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--prompt", default="v1", choices=["v1", "v2", "v3"], help="advisor prompt version (v1 = the original benchmark run)")
    ap.add_argument("--pilot", action="store_true", help="4 scenarios x 1 repeat, separate results file")
    ap.add_argument("--only", default="", help="comma-separated scenario ids")
    ap.add_argument("--timeout", type=int, default=0, help="seconds per call (default 600 LM Studio, 180 others)")
    ap.add_argument("--api-base", default="", help="override the backend address")
    ap.add_argument("--cooldown", type=int, default=240, help="pause after a local timeout (seconds)")
    ap.add_argument("--max-calls", type=int, default=0, help="stop after this many calls (0 = no limit)")
    ap.add_argument("--suite", default="graphs", choices=["graphs", "road"],
                    help="graphs = the v1-v3 synthetic set; road = Phase 2.2 road-map questions (probes run once)")
    ap.add_argument("--road-set", default="v1", choices=["v1", "v2", "fresh"], help="road question set (v2: CH build fields only on one-query questions; fresh: new trips, v2 rules)")
    ap.add_argument("--graph-set", default="", choices=["", "fresh"], help="graphs suite: fresh = scenarios_fresh (new seeds)")
    ap.add_argument("--road-format", default="pick_first", choices=["pick_first", "reason_first"],
                    help="road answer format; reason_first writes the reason before the pick (v3 runs)")
    ap.add_argument("--temperature", default="", help="road suite only: temperature sent with every call (v4 runs, e.g. 0)")
    args = ap.parse_args()

    road = args.suite == "road"
    scen_dir = HERE / ({"v1": "scenarios_road", "v2": "scenarios_road_v2", "fresh": "scenarios_road_fresh"}[args.road_set]
                       if road else ("scenarios_fresh" if args.graph_set == "fresh" else "scenarios"))
    files = sorted(scen_dir.glob("*.json"))
    if not files:
        raise SystemExit("No scenarios. Run: .venv/bin/python llm_bench/make_scenarios.py")
    ids = [f.stem for f in files]
    pilot = ["real_manhattan_length_many", "cf_pune_central_length_many", "real_chongqing_core_travel_time_one",
             "probe_manhattan_length_many"] if road else PILOT
    wanted = pilot if args.pilot else ([s for s in args.only.split(",") if s] or ids)
    missing = [s for s in wanted if s not in ids]
    if missing:
        raise SystemExit(f"Unknown scenarios: {missing}")
    repeats = 1 if args.pilot else max(1, args.repeats)

    model = provider_model(args.backend, args.model)
    timeout = args.timeout or (600 if args.backend == "lmstudio" else 180)
    env = dict(os.environ)
    env.update({"ADVISOR_MODE": "auto", "BYLLM_MODEL": model, "BYLLM_TIMEOUT": str(timeout - 20),
                "ADVISOR_PROMPT": args.prompt})
    env.setdefault("LLM_KEEP_ALIVE", "2m")
    env["ROAD_FORMAT"] = args.road_format
    if args.temperature != "":
        env["ROAD_TEMPERATURE"] = args.temperature
    if args.backend == "lmstudio":
        base = args.api_base or "http://localhost:1234/v1"
        env.update({"BYLLM_API_BASE": base, "OPENAI_API_BASE": base,
                    "BYLLM_API_KEY": "lm-studio", "OPENAI_API_KEY": "lm-studio"})
    elif args.backend == "ollama" and args.api_base:
        env.update({"BYLLM_API_BASE": args.api_base, "OLLAMA_API_BASE": args.api_base})

    venv_jac = SANDBOX / ".venv" / "bin" / "jac"
    jac = str(venv_jac) if venv_jac.exists() else "jac"
    results_dir = HERE / "results"
    results_dir.mkdir(exist_ok=True)
    tag = "" if args.prompt == "v1" else f".{args.prompt}"
    if road:
        think = "_think-off" if os.environ.get("THINK", "").strip().lower() == "off" else ""
        out_path = results_dir / f"road_{ {'v1': '', 'v2': 'v2_', 'fresh': 'fresh_'}[args.road_set] }{'rf_' if args.road_format == 'reason_first' else ''}{('t' + args.temperature.replace('.', 'p') + '_') if args.temperature != '' else ''}{safe_name(model)}{think}{'.pilot' if args.pilot else ''}.jsonl"
    else:
        out_path = results_dir / f"{safe_name(model)}{tag}{'.fresh' if args.graph_set == 'fresh' else ''}{'.pilot' if args.pilot else ''}.jsonl"
    done = load_done(out_path)
    todo = [(sid, r) for r in range(1, repeats + 1) for sid in wanted if (sid, r) not in done
            and not (road and sid.startswith("probe_") and r > 1)]          # probes: one run each
    print(f"{model} (prompt {args.prompt}): {len(todo)} calls to run ({len(done)} already done) -> {out_path}", flush=True)

    keep_alive_s = 120
    last_end = None
    calls = 0
    for i, (sid, rep) in enumerate(todo, 1):
        if args.max_calls and calls >= args.max_calls:
            print("Reached --max-calls; stopping. Re-run the same command to continue.")
            break
        cold = last_end is None or (time.monotonic() - last_end) > keep_alive_s
        # Gemini's free tier counts every request, so retry a 503 only once there.
        waits = [0, 60] if args.backend == "gemini" else [0, 30, 60, 120]
        for attempt, wait in enumerate(waits):
            if wait:
                print(f"    transient error, waiting {wait}s ...", flush=True)
                time.sleep(wait)
            res = call_advisor(env, scen_dir / f"{sid}.json", timeout, jac,
                               "llm_bench/road_advisor.jac" if road else "advisor.jac")
            calls += 1
            err = res.get("error", "")
            if res["outcome"] == "error" and args.backend == "gemini" and QUOTA.search(err):
                res["outcome"] = "quota"
                break
            if not (res["outcome"] == "error" and TRANSIENT.search(err)):
                break
        last_end = time.monotonic()
        rec = {"model": model, "prompt": args.prompt, "backend": args.backend, "scenario": sid, "repeat": rep,
               "cold": cold, "ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **res}
        with out_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        note = res.get("problems") or res.get("error", "")
        print(f"[{i}/{len(todo)}] {sid} r{rep}: {res['outcome']} in {res.get('wall_s')}s"
              f"{' (cold)' if cold else ''}{'  ' + str(note)[:120] if note else ''}", flush=True)
        if res["outcome"] == "timeout" and args.backend in ("lmstudio", "ollama"):
            # Killing the advisor doesn't always stop the local server generating; without a pause the
            # next request queues behind the abandoned one and times out too (a cascade).
            print(f"    cooling down {args.cooldown}s so the abandoned generation can finish ...", flush=True)
            time.sleep(args.cooldown)
            last_end = None
        if res["outcome"] == "quota":
            print("Gemini quota exhausted; stopping. Re-run later to continue.")
            break
    print(f"Done. Score with: .venv/bin/python llm_bench/{('score_road.py --set ' + args.road_set + ('rf' if args.road_format == 'reason_first' else '') + (('t' + args.temperature.replace('.', 'p')) if args.temperature != '' else '')) if road else 'score_bench.py'}")


if __name__ == "__main__":
    sys.exit(main())
