"""Talking route planner (PLAN item 1.4): Jac + byLLM front end for routes/talk.py.

The model gets two narrow jobs: turn a typed request into a RouteRequest, and explain a
planned route from the facts object. Code (routes/talk.py) checks both: the places must
exist on the map, and every number and road name in the explanation must be in the facts.
Failures fall back to a rule-based parser and a template explanation, so an answer is
always correct even when a model is not.

Run from sp_sandbox (PYTHONPATH=. so routes/ is importable):
    PLAN_REQUEST="fastest way from Washington Square Park to Times Square in Manhattan" \
        PYTHONPATH=. .venv/bin/jac run routes/planner_talk.jac
Models (LiteLLM names, same conventions as advisor.jac):
    PARSE_MODEL   default ollama_chat/gemma4:26b      (parsing)
    EXPLAIN_MODEL default the same as PARSE_MODEL     (explanation)
    *_API_BASE    e.g. http://127.0.0.1:1234/v1 for LM Studio (with an openai/<model> name)
    PLAN_CITY     map to use when the request names none (sugar_land, manhattan, pune_central, chongqing_core)
    PLAN_MODE     auto (default) | rules  (rules = no model at all: rule parser + template)
Output: the answer on screen, and the full record in routes/results/talk_last.json.
"""

import json;
import os;
import time;
import litellm;
import from enum { Enum }
import from pathlib { Path }
import from byllm.lib { Model, MockLLM, MockRawResponse }
import from routes.talk { answer, CITIES }
import from routes.talk_eval { run as run_eval, finish as finish_eval }

glob parse_model_name = os.environ.get("PARSE_MODEL", "ollama_chat/gemma4:26b");
glob explain_model_name = os.environ.get("EXPLAIN_MODEL", parse_model_name);
glob parse_api_base = os.environ.get("PARSE_API_BASE", "");
glob explain_api_base = os.environ.get("EXPLAIN_API_BASE", parse_api_base if explain_model_name == parse_model_name else "");

# byllm forwards only a few parameters to LiteLLM; timeout, max_tokens and keep-alive are
# added by wrapping litellm.completion (same approach as advisor.jac).
glob llm_timeout = int(os.environ.get("BYLLM_TIMEOUT", "120"));
glob llm_max_tokens = int(os.environ.get("BYLLM_MAX_TOKENS", "4000"));
glob llm_keep_alive = os.environ.get("LLM_KEEP_ALIVE", "2m");
# THINK=off asks Ollama models not to "think" before answering (LM Studio: switch it off in the app).
glob llm_think = os.environ.get("THINK", "").strip().lower();
# PLAN_TEMPERATURE (2026-12-17): sent with every model call when set, recorded in each call log and
# in the run label (_t0). Unset = the runtime's own default, as in all runs before this date.
glob llm_temperature = os.environ.get("PLAN_TEMPERATURE", "").strip();
glob _orig_completion = litellm.completion;
glob _calls: list = [0];
glob _call_log: list = [];   # per call: model, seconds, prompt/completion tokens
# byllm does not always pass a model's api_base on to LiteLLM, and without it an "openai/..."
# model goes to api.openai.com. So the address is also added here, per model.
glob _bases = {parse_model_name: parse_api_base, explain_model_name: explain_api_base};

def keep_alive_seconds(v: str) -> int {
    v = v.strip().lower();
    units = {"s": 1, "m": 60, "h": 3600};
    if v and v[-1] in units {
        return int(float(v[:-1]) * units[v[-1]]);
    }
    return int(float(v)) if v else 0;
}

def _completion_with_extras(*args: any, **kwargs: any) -> any {
    _calls[0] += 1;
    kwargs.setdefault("timeout", llm_timeout);
    m = str(kwargs.get("model", ""));
    base = _bases.get(m) or next((b for (n, b) in _bases.items() if b and m.endswith(n.split("/", 1)[-1])), "");
    if base {
        kwargs["api_base"] = base;
        if not kwargs.get("api_key") or kwargs.get("api_key") == "local" {
            kwargs["api_key"] = os.environ.get("BYLLM_API_KEY", "lm-studio");
        }
    }
    if llm_temperature {
        kwargs["temperature"] = float(llm_temperature);
    }
    if llm_max_tokens > 0 {
        kwargs.setdefault("max_tokens", llm_max_tokens);
    }
    if str(kwargs.get("model", "")).startswith("ollama") {
        kwargs.setdefault("keep_alive", llm_keep_alive);
        if llm_think == "off" {
            # LiteLLM turns a reasoning_effort outside low/medium/high into Ollama's think=false
            kwargs.setdefault("reasoning_effort", "none");
        }
    } elif base {
        # LM Studio: unload a just-in-time loaded model after the same idle time
        kwargs.setdefault("extra_body", {"ttl": keep_alive_seconds(llm_keep_alive)});
    }
    t_call = time.monotonic();
    resp = _orig_completion(*args, **kwargs);
    usage = getattr(resp, "usage", None);
    _call_log.append({
        "model": m,
        "temperature": kwargs.get("temperature"),
        "seconds": round(time.monotonic() - t_call, 1),
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
    });
    return resp;
}

glob _patched = setattr(litellm, "completion", _completion_with_extras);

def make_model(name: str, api_base: str) -> Model {
    key = os.environ.get("BYLLM_API_KEY", "local" if name.startswith("openai/") and api_base else "");
    return Model(model_name=name, api_key=key, config=({"api_base": api_base} if api_base else {}));
}

# PLAN_MOCK_FILE: a JSON list of raw model replies, used instead of a real model (tests).
def mock_model(path: str) -> MockLLM {
    replies = json.loads(Path(path).read_text());
    return MockLLM(model_name="mockllm", config={"outputs": [MockRawResponse(content=r) for r in replies]});
}

glob _mock_file = os.environ.get("PLAN_MOCK_FILE", "");
glob _mock = mock_model(_mock_file) if _mock_file else None;
glob parse_llm = _mock if _mock else make_model(parse_model_name, parse_api_base);
glob explain_llm = _mock if _mock else make_model(explain_model_name, explain_api_base);

"""Map keys the planner has. A fixed list lets local models constrain their output."""
enum City {
    SUGAR_LAND = "sugar_land",
    MANHATTAN = "manhattan",
    PUNE_CENTRAL = "pune_central",
    CHONGQING_CORE = "chongqing_core",
    NOT_STATED = ""
}

enum Optimise {
    FASTEST = "fastest",
    SHORTEST = "shortest"
}

obj RouteRequest {
    has city: City;
    has origin: str;
    has destination: str;
    has optimise: Optimise;
    has alternatives: int;
    has stops: list[str];
    has return_to_start: bool;
    has keep_order: bool;
}

sem RouteRequest = "A request to plan a car route on a city map: from one place to another, or a trip through several places.";
sem RouteRequest.city = "The city map the request is about: Sugar Land (Texas), Manhattan (New York), Pune (India) or Chongqing (China). NOT_STATED if the request does not say.";
sem RouteRequest.origin = "Where the trip starts, copied as written in the request (keep the original spelling and language), without the city name.";
sem RouteRequest.destination = "Where the trip ends, copied as written in the request, without the city name. Empty if the trip ends anywhere or goes back to the start.";
sem RouteRequest.stops = "Places to visit on the way, between origin and destination, each copied as written (not the origin or the destination). Empty for a simple A-to-B request.";
sem RouteRequest.return_to_start = "True if the trip should end back where it started (\"and back\", \"round trip\").";
sem RouteRequest.keep_order = "True only if the request says to visit the stops in the order given; otherwise the planner chooses the best order.";
sem RouteRequest.optimise = "SHORTEST if the request asks for the shortest distance; otherwise FASTEST.";
sem RouteRequest.alternatives = "How many alternative routes are asked for, 0 to 3 (0 if none are mentioned).";

def parse_request(request: str) -> RouteRequest by parse_llm();

sem parse_request = "Read a route request and fill in every field. Copy place names; do not translate, shorten or correct them.";
sem parse_request.request = "The user's request, in their own words.";

def explain_route(facts_json: str, feedback: str) -> str by explain_llm();

sem explain_route = """Explain the planned route to a driver in 2 to 4 plain sentences.
Use ONLY the facts given: the start and end, the distance (distance_km), the travel time
(travel_time_min), the main roads with their lengths, and any warnings. Every number you write
must appear in the facts (you may round it); never compute new numbers such as speeds or
percentages that are not in the facts. Name only roads that appear in the facts' steps.
Say that the time is a free-flow estimate, not live traffic. Round for a driver: distances
over 1 km in km with one decimal (3019.1 m -> 3.0 km), shorter ones to the nearest 10 m
(281.7 m -> 280 m); times in whole or one-decimal minutes. Mention the main roads in the
order they are driven. For a trip (facts.trip is true), give the visiting order
(stops_in_order), the total distance and driving time, the saving against the order the stops
were given in (saving_vs_given_order_pct, if above 0), and say that time spent at the stops is
not included. If 'feedback' is not empty, it
lists mistakes in your previous answer: fix them.""";
sem explain_route.facts_json = "The planner's facts object (JSON): totals, steps with road names and lengths, main_roads, alternatives, warnings and checks.";
sem explain_route.feedback = "Empty, or the problems found in your previous answer.";

def run_answer(text: str, city: str, mode: str) -> any {
    if mode == "rules" {
        return answer(text, None, None, city);
    }
    return answer(text, parse_request, explain_route, city);
}

def eval_label(mode: str) -> str {
    if mode == "rules" {
        return "rules";
    }
    if _mock {
        return "mock";
    }
    suffix = "_think-off" if llm_think == "off" else "";
    if llm_temperature {
        suffix = suffix + "_t" + llm_temperature.replace(".", "p");
    }
    if parse_model_name == explain_model_name {
        return parse_model_name + suffix;
    }
    return f"{parse_model_name}+{explain_model_name}";
}

def single_request() -> None {
    text = os.environ.get("PLAN_REQUEST", "fastest way from Washington Square Park to Times Square in Manhattan");
    city = os.environ.get("PLAN_CITY", "");
    mode = os.environ.get("PLAN_MODE", "auto").lower();
    t0 = time.monotonic();
    result = run_answer(text, city, mode);
    elapsed = round(time.monotonic() - t0, 2);

    print(f"\nRequest: {text}");
    print(f"Parsed by {result.parsed_by}: {result.request}");
    if result.parsed_by == "rules" and result.parse_problems {
        print(f"  model parse not used because: {'; '.join(result.parse_problems)}");
    }
    if result.ok {
        print(f"\n{result.explanation}\n");
        v = result.verification;
        status = "verified" if v.get("ok") else "NOT verified";
        print(f"Explanation by {result.explained_by}: {status}, {v.get('numbers_checked', 0)} numbers checked");
        if v.get("model_problems") {
            print(f"  model answer rejected because: {'; '.join(v['model_problems'])}");
        }
    } else {
        print("Could not plan this request:");
        for p in result.problems {
            print(f"  - {p}");
        }
        for s in result.suggestions {
            if "for" in s {
                print(f"  did you mean: {s['name']}");
            } else {
                print(f"  nearby: {s['name']} ({s.get('distance_m', '?')} m)");
            }
        }
    }
    print(f"({elapsed} s, {_calls[0]} model calls; parse model {parse_model_name}, explain model {explain_model_name})");
    for c in _call_log {
        print(f"  call: {c['seconds']} s, {c['prompt_tokens']} prompt + {c['completion_tokens']} output tokens ({c['model']})");
    }

    record = {
        "request": text, "mode": mode, "elapsed_s": elapsed, "model_calls": _calls[0],
        "parse_model": parse_model_name, "explain_model": explain_model_name,
        "ok": result.ok, "parsed_by": result.parsed_by, "parsed": result.request,
        "explained_by": result.explained_by, "explanation": result.explanation,
        "verification": result.verification, "problems": result.problems, "suggestions": result.suggestions, "attempts": result.attempts, "calls": _call_log, "parse_problems": result.parse_problems,
    };
    out = Path("routes/results/talk_last.json");
    out.parent.mkdir(parents=True, exist_ok=True);
    out.write_text(json.dumps(record, ensure_ascii=False, indent=1));
}

with entry {
    if os.environ.get("PLAN_EVAL", "") {
        # Evaluation set (item 1.6): every frozen request, then the scores.
        mode = os.environ.get("PLAN_MODE", "auto").lower();
        cases = Path(os.environ.get("PLAN_EVAL_CASES", "routes/talk_cases.json"));
        label = os.environ.get("PLAN_EVAL_LABEL", eval_label(mode));
        if cases.name != "talk_cases.json" {
            label = f"{cases.stem}_{label}";
        }
        # Phase 2.5: PLAN_EVAL_REPEATS=3 PLAN_EVAL_GOLD=1 -> the explanation step only, 3 times per request
        repeats = int(os.environ.get("PLAN_EVAL_REPEATS", "1"));
        gold = os.environ.get("PLAN_EVAL_GOLD", "") not in ("", "0");
        if gold or repeats > 1 {
            tag = "-gold" if gold else "";
            label = label + "_explain" + tag + "-x" + str(repeats);
        }
        print(f"Evaluating the talking planner: {label} ({cases})");
        if mode == "rules" {
            path = run_eval(None, None, _call_log, label, cases_path=cases, repeats=repeats, gold_parse=gold);
        } else {
            path = run_eval(parse_request, explain_route, _call_log, label, cases_path=cases,
                            repeats=repeats, gold_parse=gold);
        }
        if gold or repeats > 1 {
            print(f"Done: {path}. Score with: .venv/bin/python -m routes.explain_eval {path}");
        } else {
            finish_eval(path, cases);
        }
    } else {
        single_request();
    }
}
