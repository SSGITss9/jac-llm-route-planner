"""Road-map algorithm advisor (Phase 2.2): one question per frozen scenario.

The model gets a real road map, a condition (many queries / one query / approximate allowed) and
the eligible candidates with their measured numbers, computed in code (the v3 design), and picks
the fastest. Closed-book probes give the candidates without numbers.

    ADVISOR_INPUT=llm_bench/scenarios_road/real_manhattan_length_many.json \
    ADVISOR_RESULT_JSON=/tmp/r.json BYLLM_MODEL=ollama_chat/gemma4:26b THINK=off \
    PYTHONPATH=. .venv/bin/jac run llm_bench/road_advisor.jac

Run many with: .venv/bin/python llm_bench/run_bench.py --suite road --backend ... --model ...
"""

import json;
import os;
import time;
import litellm;
import from enum { Enum }
import from pathlib { Path }
import from byllm.lib { Model, MockLLM, MockRawResponse }

glob model_name = os.environ.get("BYLLM_MODEL", "ollama_chat/gemma4:26b");
glob api_base = os.environ.get("BYLLM_API_BASE", "");
glob llm_timeout = int(os.environ.get("BYLLM_TIMEOUT", "150"));
glob llm_max_tokens = int(os.environ.get("BYLLM_MAX_TOKENS", "4000"));
glob llm_keep_alive = os.environ.get("LLM_KEEP_ALIVE", "2m");
glob llm_think = os.environ.get("THINK", "").strip().lower();
# ROAD_TEMPERATURE (v4 runs, 2026-12-17): sent with every model call, set here rather than in the
# LM Studio app so that Ollama and LM Studio get the same value and it is recorded in the result.
glob llm_temperature = os.environ.get("ROAD_TEMPERATURE", "").strip();
glob _orig_completion = litellm.completion;
glob _call_log: list = [];

def keep_alive_seconds(v: str) -> int {
    v = v.strip().lower();
    units = {"s": 1, "m": 60, "h": 3600};
    if v and v[-1] in units {
        return int(float(v[:-1]) * units[v[-1]]);
    }
    return int(float(v)) if v else 0;
}

def _completion_with_extras(*args: any, **kwargs: any) -> any {
    kwargs.setdefault("timeout", llm_timeout);
    if llm_temperature {
        kwargs["temperature"] = float(llm_temperature);
    }
    if llm_max_tokens > 0 {
        kwargs.setdefault("max_tokens", llm_max_tokens);
    }
    if api_base {
        kwargs["api_base"] = api_base;
        if not kwargs.get("api_key") or kwargs.get("api_key") == "local" {
            kwargs["api_key"] = os.environ.get("BYLLM_API_KEY", "lm-studio");
        }
    }
    if str(kwargs.get("model", "")).startswith("ollama") {
        kwargs.setdefault("keep_alive", llm_keep_alive);
        if llm_think == "off" {
            kwargs.setdefault("reasoning_effort", "none");
        }
    } elif api_base {
        kwargs.setdefault("extra_body", {"ttl": keep_alive_seconds(llm_keep_alive)});
    }
    t0 = time.monotonic();
    resp = _orig_completion(*args, **kwargs);
    usage = getattr(resp, "usage", None);
    _call_log.append({"seconds": round(time.monotonic() - t0, 2), "temperature": kwargs.get("temperature"),
                      "prompt_tokens": getattr(usage, "prompt_tokens", None),
                      "completion_tokens": getattr(usage, "completion_tokens", None)});
    return resp;
}

glob _patched = setattr(litellm, "completion", _completion_with_extras);

def make_model() -> any {
    mock = os.environ.get("ROAD_MOCK_FILE", "");
    if mock {
        replies = json.loads(Path(mock).read_text());
        return MockLLM(model_name="mockllm", config={"outputs": [MockRawResponse(content=r) for r in replies]});
    }
    key = os.environ.get("BYLLM_API_KEY", "local" if model_name.startswith("openai/") and api_base else "");
    return Model(model_name=model_name, api_key=key, config=({"api_base": api_base} if api_base else {}));
}

glob llm = make_model();

"""The algorithms a road question can offer. A fixed list lets local models constrain their output."""
enum RoadAlgo {
    DIJKSTRA = "Dijkstra",
    BIDIRECTIONAL_DIJKSTRA = "Bidirectional Dijkstra",
    A_STAR = "A*",
    CONTRACTION_HIERARCHIES = "Contraction hierarchies",
    WEIGHTED_A_STAR = "Weighted A* (w=2)",
    BEAM_SEARCH = "Beam search (width 50)"
}

obj RoadPick {
    has pick: RoadAlgo;
    has reason: str;
}

sem RoadPick = "The algorithm to use for this road map and condition, and why.";
sem RoadPick.pick = "One of the candidates in the question; never an algorithm that is not listed.";
sem RoadPick.reason = "One to three plain sentences. Quote only numbers that appear in the question.";

"""Same answer with the reason written first (ROAD_FORMAT=reason_first, 2026-12-16): the model works
through the numbers before it commits to a pick."""
obj RoadPickReasonFirst {
    has reason: str;
    has pick: RoadAlgo;
}

sem RoadPickReasonFirst = "Why one algorithm is fastest for this road map and condition, then that algorithm.";
sem RoadPickReasonFirst.reason = "One to three plain sentences comparing the candidates. Quote only numbers that appear in the question.";
sem RoadPickReasonFirst.pick = "The candidate your reason shows to be fastest; one of the candidates in the question.";

def pick_road_algorithm(question_json: str) -> RoadPick by llm();

def pick_road_algorithm_reason_first(question_json: str) -> RoadPickReasonFirst by llm();

sem pick_road_algorithm = """Choose the algorithm that will answer the route queries on this road map
fastest under the stated condition. Only the listed candidates are allowed; they already satisfy
the condition (exactness or the allowed gap). When measurements are given, judge only by them:
pick the candidate with the smallest median time per query (for a single query, the contraction
hierarchy's one-off build time is already included in its time). Do not assume any algorithm is
best in general. If no measurements are given, answer from what you know.""";
sem pick_road_algorithm.question_json = "The map, the task, the condition and the eligible candidates (with measurements when given).";

sem pick_road_algorithm_reason_first = """Choose the algorithm that will answer the route queries on this road map
fastest under the stated condition. Only the listed candidates are allowed; they already satisfy
the condition (exactness or the allowed gap). When measurements are given, judge only by them:
pick the candidate with the smallest median time per query (for a single query, the contraction
hierarchy's one-off build time is already included in its time). Do not assume any algorithm is
best in general. If no measurements are given, answer from what you know.""";
sem pick_road_algorithm_reason_first.question_json = "The map, the task, the condition and the eligible candidates (with measurements when given).";

glob answer_format = os.environ.get("ROAD_FORMAT", "pick_first").strip().lower();

def write_result(payload: dict) -> None {
    target = os.environ.get("ADVISOR_RESULT_JSON", "");
    if target {
        Path(target).write_text(json.dumps(payload, ensure_ascii=False));
    } else {
        print(json.dumps(payload, ensure_ascii=False, indent=1));
    }
}

with entry {
    scen = json.loads(Path(os.environ["ADVISOR_INPUT"]).read_text());
    q = json.dumps(scen["question"], ensure_ascii=False);
    t0 = time.monotonic();
    try {
        r = pick_road_algorithm_reason_first(q) if answer_format == "reason_first" else pick_road_algorithm(q);
        pick = getattr(r.pick, "value", str(r.pick));
        write_result({"outcome": "ok", "pick": pick, "reason": r.reason, "format": answer_format,
                      "seconds": round(time.monotonic() - t0, 2), "calls": _call_log});
    } except Exception as e {
        write_result({"outcome": "error", "error": f"{type(e).__name__}: {e}"[:1500],
                      "seconds": round(time.monotonic() - t0, 2), "calls": _call_log});
    }
}
