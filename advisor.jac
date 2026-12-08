"""Jac + byLLM Benchmark Advisor for Shortest-Path Algorithms.

Uses Object-Spatial Programming (nodes, edges, walkers) to model empirical
NetworkX benchmark results across Grid, Erdos-Renyi, and Scale-Free graphs,
and uses `byllm` to recommend the best algorithm per topology.
"""

import json;
import time;
import litellm;
import from enum { Enum }
import os;
import from pathlib { Path }
import from dotenv { load_dotenv }
import from byllm.lib { Model }

glob _env_loaded = load_dotenv(Path(__file__).resolve().parent / ".env");

glob llm_model_name = os.environ.get("BYLLM_MODEL", "ollama_chat/deepseek-r1:8b");
glob llm_api_base = os.environ.get("BYLLM_API_BASE", "");
glob llm_api_key = os.environ.get("BYLLM_API_KEY", "local" if llm_model_name.startswith("openai/") and llm_api_base else "");
glob llm_config = {"api_base": llm_api_base} if llm_api_base else {};
"""'2m' -> 120, '90s' -> 90, '1h' -> 3600, '0' -> 0. Plain numbers are seconds."""
def keep_alive_seconds(v: str) -> int {
    v = v.strip().lower();
    units = {"s": 1, "m": 60, "h": 3600};
    if v and v[-1] in units {
        return int(float(v[:-1]) * units[v[-1]]);
    }
    return int(float(v)) if v else 0;
}

# Per-call limit; the Workbench raises it for LM Studio.
glob llm_timeout = int(os.environ.get("BYLLM_TIMEOUT", "150"));
glob llm_call_params = {};
# Unload local models after this much idle time so they don't pile up in memory.
# Ollama: keep_alive ("0" = unload right after the answer). LM Studio: ttl in seconds (just-in-time loaded models).
glob llm_keep_alive = os.environ.get("LLM_KEEP_ALIVE", "2m");
glob _is_ollama = llm_model_name.startswith("ollama");
glob _is_local_openai = llm_model_name.startswith("openai/") and bool(llm_api_base);
# byllm only forwards model, key, address, messages, schema, temperature and max_tokens to LiteLLM;
# any other call_params (timeout, keep_alive, ...) are silently dropped. So these extras are added
# by wrapping litellm.completion, which byllm looks up at call time.
# Reasoning models (qwen3.8-27b, deepseek-r1) spend most tokens thinking before the JSON, and thinking
# counts toward this cap. 6000 leaves room for both; 0 means no cap.
glob llm_max_tokens = int(os.environ.get("BYLLM_MAX_TOKENS", "6000"));
glob llm_extra_params = {"timeout": llm_timeout};
glob _x0 = llm_extra_params.update({"max_tokens": llm_max_tokens}) if llm_max_tokens > 0 else None;
glob _x1 = llm_extra_params.update({"keep_alive": llm_keep_alive}) if _is_ollama else None;
glob _x2 = llm_extra_params.update({"extra_body": {"ttl": keep_alive_seconds(llm_keep_alive)}}) if _is_local_openai else None;
glob _orig_completion = litellm.completion;

# Counts model calls (byllm retries included), reported to the benchmark runner.
glob _llm_calls: list = [0];

def _completion_with_extras(*args: any, **kwargs: any) -> any {
    _llm_calls[0] += 1;
    for (k, v) in llm_extra_params.items() {
        if kwargs.get(k) is None {
            kwargs[k] = v;
        }
    }
    return _orig_completion(*args, **kwargs);
}

glob _patched = setattr(litellm, "completion", _completion_with_extras);
glob llm = Model(
    model_name=llm_model_name,
    api_key=llm_api_key,
    config=llm_config,
    call_params=llm_call_params
);

"""Per-run anchor. The graph hangs off this instead of root, because Jac persists
everything reachable from root in .jac/data/advisor.db, and old runs' nodes would pile up."""
node RunHub {}

node TopologyNode {
    has name: str;
}

node AlgorithmMetric {
    has algorithm: str;
    has nodes: int;
    has edges: int;
    has time_ms: float;
    has peak_mem_kb: float;
    has optimal: bool;
}

edge TestedWith {}

"""Algorithm families the advisor may pick. A fixed list lets Ollama / LM Studio constrain generation."""
enum Algo {
    DIJKSTRA = "Dijkstra",
    ASTAR = "A*",
    SMASTAR = "SMA*",
    KSSP = "KSSP_LL_Heap",
    BMSSP = "BMSSP"
}

"""Field of AllRecommendations -> topology name in benchmark_results.json.
When benchmark.py gains a topology, add a field to AllRecommendations and a line here."""
glob TOPOLOGY_FIELDS = {"grid": "Grid", "erdos_renyi": "Erdos-Renyi", "scale_free": "Scale-Free"};

"""Typed recommendation for one topology, checkable against the deterministic advisor."""
obj Recommendation {
    has sssp_pick: Algo;
    has st_pick: Algo;
    has kpaths_pick: Algo;
    has memory_pick: Algo;
    has rationale: str;
}

sem Recommendation = "Algorithm recommendation for one graph topology, based only on the measured benchmark rows given for it.";
sem Recommendation.sssp_pick = "Fastest single-source-to-all-nodes algorithm: the row with the lowest ms among rows whose algo contains 'SSSP' and opt=true.";
sem Recommendation.st_pick = "Fastest way to get one source-to-target path: the row with the lowest ms among rows with opt=true whose algo contains 'SSSP' or '(s-t'. An all-nodes algorithm such as Dijkstra also yields the s-t path, so it counts. Exclude KSSP_LL_Heap.";
sem Recommendation.kpaths_pick = "Algorithm to use when the top-k alternative loopless paths are needed: the row whose algo contains 'KSSP'.";
sem Recommendation.memory_pick = "Row with the lowest kb among rows with opt=true, excluding KSSP_LL_Heap (it computes k=3 paths).";
sem Recommendation.rationale = "One or two sentences quoting the actual ms and kb numbers from the input. Never invent numbers.";

"""One required field per topology, so constrained generation cannot stop early or merge topologies."""
obj AllRecommendations {
    has grid: Recommendation;
    has erdos_renyi: Recommendation;
    has scale_free: Recommendation;
}

sem AllRecommendations = "One Recommendation for each topology in the input. Every field is required.";
sem AllRecommendations.grid = "Recommendation for the input key 'Grid', using only the Grid rows.";
sem AllRecommendations.erdos_renyi = "Recommendation for the input key 'Erdos-Renyi', using only the Erdos-Renyi rows.";
sem AllRecommendations.scale_free = "Recommendation for the input key 'Scale-Free', using only the Scale-Free rows.";

def recommend_per_topology(benchmark_summary_json: str) -> AllRecommendations by llm();

sem recommend_per_topology = """Fill in the Recommendation for every topology, judging each topology only by its own rows.
Answer each field separately: the four picks are different questions and often have different answers.
Each pick must be chosen by comparing the numbers, not from general knowledge about the algorithms.
Rules: lower ms is faster; lower kb uses less memory; never pick a row with opt=false for sssp/st/memory.
KSSP_LL_Heap computes k=3 paths, so its time and memory must NOT be compared against k=1 algorithms
(Dijkstra, A*, SMA*, BMSSP); it is the right choice only when several alternative paths are needed,
never something to avoid.""";
sem recommend_per_topology.benchmark_summary_json = "JSON object: topology name -> list of rows {algo, n, ms (median runtime in milliseconds), kb (peak memory in KB), opt (true if result matched Dijkstra's optimal distances)}, all at the largest graph size n for that topology.";

"""Prompt v2 (benchmark follow-up): same output, plus eligibility rules and a compare-first procedure.
Targets the v1 failures: A* picked for all-nodes, and A* picked for point-to-point regardless of the numbers."""
def recommend_per_topology_v2(benchmark_summary_json: str) -> AllRecommendations by llm();

sem recommend_per_topology_v2 = """Fill in the Recommendation for every topology, judging each topology only by its own rows.
Work through the four fields separately, in this order, using only rows with opt=true:
1. sssp_pick (shortest paths from the source to ALL nodes): ONLY algorithms whose algo label contains 'SSSP'
   can answer this (Dijkstra, BMSSP). A*, SMA* and KSSP_LL_Heap find paths to one target only and are NOT eligible.
   Pick the eligible row with the lowest ms.
2. st_pick (one source-to-target path): eligible are Dijkstra, A*, SMA* and BMSSP (an all-nodes algorithm also
   yields the target's path). Do NOT assume A* is best: compare the ms of all eligible rows and pick the lowest.
   On some graphs Dijkstra or BMSSP is faster than A*.
3. kpaths_pick: KSSP_LL_Heap (the only algorithm that returns k alternative paths).
4. memory_pick: among eligible rows excluding KSSP_LL_Heap, pick the lowest kb.
For each field, first find the smallest value among the eligible rows; the pick must be that row's algorithm.
General knowledge about which algorithm is usually faster must never override the numbers given.""";
sem recommend_per_topology_v2.benchmark_summary_json = "JSON object: topology name -> list of rows {algo, n, ms (median runtime in milliseconds), kb (peak memory in KB), opt (true if result matched Dijkstra's optimal distances)}, all at the largest graph size n for that topology.";

"""Prompt v3 (benchmark follow-up): the eligibility rules are applied in the input itself, so the model
only has to compare numbers. Separates "can't apply the rules" from "can't compare the numbers"."""
def recommend_per_topology_v3(candidates_json: str) -> AllRecommendations by llm();

sem recommend_per_topology_v3 = """For every topology, fill in the Recommendation from its candidate lists.
The rules are already applied: every candidate listed is able to answer that question.
- sssp_pick: the all_nodes_candidates entry with the smallest ms.
- st_pick: the point_to_point_candidates entry with the smallest ms.
- kpaths_pick: the k_paths_candidates entry.
- memory_pick: the memory_candidates entry with the smallest kb.
Compare the numbers carefully, digit by digit if needed. Never choose by general knowledge about the algorithms.""";
sem recommend_per_topology_v3.candidates_json = "JSON object: topology name -> {all_nodes_candidates, point_to_point_candidates, k_paths_candidates, memory_candidates}, each a list of {algo, ms} (median runtime in milliseconds) or {algo, kb} (peak memory in KB), measured at the largest graph size.";

# ADVISOR_PROMPT selects the prompt: v3 (default since 2026-11-26: eligible candidates listed in the input;
# 98% for Gemma and DeepSeek), v2 (eligibility rules + compare-first), v1 (original).
glob prompt_version = os.environ.get("ADVISOR_PROMPT", "v3").strip().lower();

def largest_n_rows(metrics: list) -> list {
    if not metrics {
        return [];
    }
    max_n = max([m["nodes"] for m in metrics]);
    return [m for m in metrics if m["nodes"] == max_n];
}

"""Prompt v3 input: per topology, the eligible rows for each question (same rules as deterministic_picks),
in their original order so the answer is never simply the first row."""
def build_v3_input(collected: dict) -> str {
    out: dict = {};
    for (tname, metrics) in collected.items() {
        rows = largest_n_rows(metrics);
        ok = [m for m in rows if m["optimal"]];
        out[tname] = {
            "all_nodes_candidates": [{"algo": m["algorithm"], "ms": m["time_ms"]} for m in ok if "SSSP" in m["algorithm"]],
            "point_to_point_candidates": [
                {"algo": m["algorithm"], "ms": m["time_ms"]}
                for m in ok if "SSSP" in m["algorithm"] or "(s-t" in m["algorithm"]
            ],
            "k_paths_candidates": [{"algo": m["algorithm"], "ms": m["time_ms"]} for m in rows if "KSSP" in m["algorithm"]],
            "memory_candidates": [{"algo": m["algorithm"], "kb": m["peak_mem_kb"]} for m in ok if "KSSP" not in m["algorithm"]],
        };
    }
    return json.dumps(out, indent=2);
}

"""Reference answer computed from the same largest-n rows the LLM sees."""
def deterministic_picks(metrics: list) -> dict {
    rows = largest_n_rows(metrics);
    ok = [m for m in rows if m["optimal"]];
    sssp = [m for m in ok if "SSSP" in m["algorithm"]];
    st = [m for m in ok if "(s-t" in m["algorithm"] or "SSSP" in m["algorithm"]];
    kssp = [m for m in rows if "KSSP" in m["algorithm"]];
    k1 = [m for m in ok if "KSSP" not in m["algorithm"]];
    return {
        "sssp_pick": min(sssp, key=lambda x: dict : x["time_ms"]) if sssp else None,
        "st_pick": min(st, key=lambda x: dict : x["time_ms"]) if st else None,
        "kpaths_pick": kssp[0] if kssp else None,
        "memory_pick": min(k1, key=lambda x: dict : x["peak_mem_kb"]) if k1 else None,
    };
}

"""Benchmark hook: write a machine-readable result when ADVISOR_RESULT_JSON is set."""
def write_result(payload: dict) -> None {
    target = os.environ.get("ADVISOR_RESULT_JSON", "");
    if target {
        payload["model"] = llm_model_name;
        payload["prompt"] = prompt_version;
        payload["llm_calls"] = _llm_calls[0];
        Path(target).write_text(json.dumps(payload, indent=1));
    }
}

def algo_text(v: any) -> str {
    return v.value if isinstance(v, Enum) else str(v);
}

def deterministic_fallback(topology_name: str, metrics: list) -> str {
    picks = deterministic_picks(metrics);
    rows = largest_n_rows(metrics);
    n = rows[0]["nodes"] if rows else 0;
    labels = {
        "sssp_pick": "Fastest all-nodes SSSP",
        "st_pick": "Fastest point-to-point (any s-t capable)",
        "kpaths_pick": "Top-k alternative paths (k=3)",
        "memory_pick": "Lowest peak memory (optimal only)",
    };
    lines = [f"[{topology_name}] (Local Deterministic Advisor, largest n={n})"];
    for (field, label) in labels.items() {
        m = picks[field];
        if m {
            lines.append(f"  - {label}: {m['algorithm']} ({m['time_ms']} ms, {m['peak_mem_kb']} KB)");
        }
    }
    non_opt = [m["algorithm"] for m in rows if not m["optimal"]];
    if non_opt {
        lines.append(f"  - Not optimal at this size: {', '.join(non_opt)}");
    }
    return "\n".join(lines);
}

"""Normalize 'SMA* (s-t, M=300)' -> 'sma*' so minor label differences don't count as errors."""
def algo_family(name: any) -> str {
    if isinstance(name, Enum) {
        name = name.value;
    }
    return str(name).strip().split(" ")[0].lower() if name else "";
}

"""Turn the LLM result into {topology name: Recommendation} plus a list of format problems."""
def to_topology_map(result: any, collected: dict) -> tuple {
    problems = [];
    by_topo = {};
    if not isinstance(result, AllRecommendations) {
        problems.append(f"expected AllRecommendations, got {type(result).__name__}");
        return (by_topo, problems);
    }
    for (field, tname) in TOPOLOGY_FIELDS.items() {
        rec = getattr(result, field, None);
        if isinstance(rec, Recommendation) {
            by_topo[tname] = rec;
        } elif tname in collected {
            problems.append(f"missing {tname}");
        }
    }
    for t in collected {
        if t not in TOPOLOGY_FIELDS.values() {
            problems.append(f"no field for topology {t} (add it to AllRecommendations)");
        }
    }
    return (by_topo, problems);
}

def score_llm(result: any, collected: dict) -> str {
    fields = ["sssp_pick", "st_pick", "kpaths_pick", "memory_pick"];
    lines = ["=== byLLM vs Deterministic Check ==="];
    (by_topo, problems) = to_topology_map(result, collected);
    hits = 0;
    total = 0;
    for (tname, metrics) in collected.items() {
        ref = deterministic_picks(metrics);
        rec = by_topo.get(tname);
        for f in fields {
            if ref[f] is None {
                continue;
            }
            total += 1;
            expected = ref[f]["algorithm"];
            if rec is None {
                lines.append(f"  ---- {tname:<12} {f:<12} (not answered) | expected={expected}");
                continue;
            }
            got = getattr(rec, f);
            got_txt = got.value if isinstance(got, Enum) else str(got);
            ok = algo_family(got) == algo_family(expected);
            if ok {
                hits += 1;
            }
            mark = "OK  " if ok else "MISS";
            lines.append(f"  {mark} {tname:<12} {f:<12} llm={got_txt} | expected={expected}");
        }
    }
    lines.append(f"  Format: {'OK' if not problems else 'FAIL (' + '; '.join(problems) + ')'}");
    lines.append(f"  Picks: {hits}/{total}");
    return "\n".join(lines);
}

walker BenchmarkAdvisor {
    has collected: dict = {};
    has summaries: list = [];

    can start with RunHub entry {
        visit [-->];
    }

    can analyze_topology with TopologyNode entry {
        if here.name in self.collected {
            return;
        }
        metrics = [
            {
                "algorithm": m.algorithm,
                "nodes": m.nodes,
                "edges": m.edges,
                "time_ms": m.time_ms,
                "peak_mem_kb": m.peak_mem_kb,
                "optimal": m.optimal,
            }
            for m in [here-->]
        ];
        self.collected[here.name] = metrics;
        self.summaries.append(deterministic_fallback(here.name, metrics));
    }
}

with entry {
    # ADVISOR_INPUT lets the benchmark runner feed a scenario file instead.
    results_file = Path(os.environ.get("ADVISOR_INPUT", "benchmark_results.json"));
    if not results_file.exists() {
        raise FileNotFoundError(
            f"{results_file} not found. Run `python benchmark.py` first."
        );
    }

    data = json.loads(results_file.read_text());
    hub = RunHub();
    by_topo: dict = {};
    for rec in data["records"] {
        tname = rec["topology"];
        if tname not in by_topo {
            by_topo[tname] = [];
        }
        by_topo[tname].append(rec);
    }

    for (tname, recs) in by_topo.items() {
        tnode = TopologyNode(name=tname);
        hub ++> tnode;
        for r in recs {
            mnode = AlgorithmMetric(
                algorithm=r["algorithm"],
                nodes=r["nodes"],
                edges=r["edges"],
                time_ms=r["time_ms"],
                peak_mem_kb=r["peak_mem_kb"],
                optimal=r["optimal"],
            );
            tnode +>: TestedWith() :+> mnode;
        }
    }

    advisor = BenchmarkAdvisor();
    hub spawn advisor;
    print("\n=== Jac + byLLM Shortest-Path Advisor ===");
    for rep in advisor.summaries {
        print(rep);
        print("");
    }

    mode = os.environ.get("ADVISOR_MODE", "auto").lower();
    is_local_llm = llm_model_name.startswith("ollama") or bool(llm_api_base);
    has_api_key = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY"));
    if mode != "local" and (is_local_llm or has_api_key) {
        t_start = time.monotonic();
        try {
            # Send a compact per-topology summary (largest-N rows) for fast local & cloud inference.
            compact: dict = {};
            for (tname, recs) in advisor.collected.items() {
                max_n = max([r["nodes"] for r in recs]) if recs else 0;
                compact[tname] = [
                    {
                        "algo": r["algorithm"],
                        "n": r["nodes"],
                        "ms": r["time_ms"],
                        "kb": r["peak_mem_kb"],
                        "opt": r["optimal"],
                    }
                    for r in recs if r["nodes"] == max_n
                ];
            }
            summary_json = json.dumps(compact, indent=2);
            t_start = time.monotonic();
            if prompt_version == "v3" {
                result = recommend_per_topology_v3(build_v3_input(advisor.collected));
            } elif prompt_version == "v1" {
                result = recommend_per_topology(summary_json);
            } else {
                result = recommend_per_topology_v2(summary_json);
            }
            elapsed = round(time.monotonic() - t_start, 2);
            (picked, problems) = to_topology_map(result, advisor.collected);
            write_result({
                "outcome": "ok" if not problems else "format_fail",
                "problems": problems,
                "elapsed_s": elapsed,
                "picks": {
                    t: {f: algo_text(getattr(r, f)) for f in ["sssp_pick", "st_pick", "kpaths_pick", "memory_pick"]}
                    for (t, r) in picked.items()
                },
                "rationales": {t: r.rationale for (t, r) in picked.items()},
            });
            print(f"=== byLLM Cross-Topology Recommendation ({llm_model_name}, prompt {prompt_version}) ===");
            (shown, _) = to_topology_map(result, advisor.collected);
            for (tname, r) in shown.items() {
                print(f"[{tname}]");
                print(f"  - SSSP: {algo_text(r.sssp_pick)} | s-t: {algo_text(r.st_pick)} | k-paths: {algo_text(r.kpaths_pick)} | memory: {algo_text(r.memory_pick)}");
                print(f"  - Why: {r.rationale}");
            }
            print("");
            print(score_llm(result, advisor.collected));
        } except Exception as e {
            print(f"(byLLM live call skipped/unavailable: {e})");
            is_format = "OutputConversion" in type(e).__name__ or "validation" in str(e).lower();
            write_result({
                "outcome": "format_fail" if is_format else "error",
                "error": f"{type(e).__name__}: {e}"[:2000],
                "elapsed_s": round(time.monotonic() - t_start, 2),
            });
            if "OutputConversion" in type(e).__name__ or "validation" in str(e).lower() {
                print("=== byLLM vs Deterministic Check ===");
                print("  Format: FAIL (model output did not match the schema)");
                print("  Picks: 0/12");
            }
        }
    } else {
        print("(Running in deterministic-only mode. Omit ADVISOR_MODE=local to use Ollama/LM Studio/Gemini.)");
        write_result({"outcome": "not_run", "error": "LLM not called (deterministic mode or no backend configured)"});
    }
}
