# jac-llm-route-planner: shortest paths on real city maps, explained by local LLMs

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24971312.svg)](https://doi.org/10.5281/zenodo.24971312)

A local workbench for shortest-path and multi-stop routing on OpenStreetMap road networks, with a
"talking" layer: a small local language model reads a typed request ("start from Ciqikou, visit
Chaotianmen and Hong Ya Dong, last stop Guanyinqiao"), the planner computes the route, and the model
explains it. **The model never computes anything.** Every number, road name and stop order in its
explanation is checked against the planner's own figures before it is shown, and a fixed template
answers when a model's explanation fails the check.

The repository also contains the measurements behind each design choice: road-routing benchmarks on
four cities, a multi-stop solver study on real courier deliveries (LaDe), and an evaluation of an
LLM "algorithm advisor" against measured ground truth.

Everything runs on one laptop. No map service, API key or cloud model is needed: maps are built from
OpenStreetMap extracts, and the language models run in Ollama or LM Studio.

## What is in it

| Part | What it does | Where |
|---|---|---|
| Road router | Contraction hierarchies, Dijkstra, bidirectional Dijkstra, A*, weighted A*, beam search; "Auto" picks the measured winner per city | `routes/ch.py`, `routes/search.py`, `routes/map_service.py` |
| Planner | Resolves places, streets and map clicks; returns a facts object (distance, time, steps, main roads, warnings, self-checks) | `routes/planner.py` |
| Multi-stop trips | Up to 15 stops; open end, round trip or fixed end; exact (Held–Karp) up to 13 stops, otherwise OR-Tools / or-opt / simulated annealing | `routes/planner.py`, `routes/tsp/` |
| Talking layer | Request parsing and explanation by a local model (Jac + byllm), with a rule parser fallback, an explanation checker and a template fallback | `routes/talk.py`, `routes/planner_talk.jac` |
| Workbench | Browser UI at `http://127.0.0.1:8766`: benchmarks, advisor, tests, and a map tab with Ask box, trip mode, English labels for Chongqing | `workbench.py`, `static/` |
| Studies | Road benchmark, LaDe delivery study, LLM-advisor benchmark, talking-planner evaluation | `routes/road_benchmark.py`, `routes/lade_study.py`, `llm_bench/`, `routes/talk_eval.py` |
| Algorithm prototypes | SMA*, k simple shortest paths (KSSP_LL_Heap), BMSSP (Duan et al. 2025) as NetworkX-style functions | `nx_extensions/` |

## Quick start

```bash
git clone https://github.com/SSGITss9/jac-llm-route-planner.git && cd jac-llm-route-planner
python3.12 -m venv .venv && .venv/bin/pip install -e ".[maps,llm,dev]"
.venv/bin/pytest -q                          # no maps or models needed

# Build a map (once; needs osmium-tool, see "Maps" below)
.venv/bin/python -m routes.download_maps --only manhattan --pbf <extract>.osm.pbf
.venv/bin/python -m routes.places_offline --only manhattan

# Plan a route from the command line
.venv/bin/python -m routes.planner manhattan "Washington Square Park" "Times Square"

# Ask in plain words (rules only, no model)
PYTHONPATH=. PLAN_MODE=rules PLAN_REQUEST="From Union Square via Bryant Park to Times Square in Manhattan" \
  .venv/bin/jac run routes/planner_talk.jac

# Workbench
.venv/bin/python workbench.py                # then open http://127.0.0.1:8766
```

Start the Workbench from a normal terminal. Some IDE terminals filter local network ports, which
blocks the calls to Ollama (port 11434) and LM Studio (port 1234).

### Local models

| Setting | Ollama | LM Studio |
|---|---|---|
| Model used in the evaluation | `gemma4:26b` | `google/gemma-4-12b` |
| Environment | `PARSE_MODEL=ollama_chat/gemma4:26b THINK=off` | `PARSE_MODEL=openai/google/gemma-4-12b PARSE_API_BASE=http://127.0.0.1:1234/v1` |
| Thinking | `THINK=off` sends `think: false` | turn thinking off in the model's saved default settings (a reload after an idle unload restores the default) |

With thinking on, Gemma 26B used about 2,500 tokens and 53 s per request; with it off, about 80
tokens and 2 s, at the same accuracy.

## Results

All timings are from a MacBook Pro (M5 Max), pure Python, median of repeated runs. Travel times are
free-flow estimates from speed limits and road classes, not traffic.

### Talking planner

| Set | Setup | End to end | Trips | Refusals | Explanations verified | s / request |
|---|---|---|---|---|---|---|
| Main set, 36 requests (2026-12-04) | Gemma 4 12B, LM Studio, thinking off | **97.2%** | 5/5 | 7/7 | 100% | 3.6 |
| | Gemma 4 26B, Ollama, thinking off | 94.4% | 4/5 | 7/7 | 100% | 2.0 |
| | Rules only | 75.0% | 1/5 | 7/7 | 100% (template) | 0.1 |
| Held-out trips, 12 requests | Gemma 4 12B | 83.3% | **8/10** | 2/2 | 100% | 5.5 |
| | Gemma 4 26B | 83.3% | **8/10** | 2/2 | 100% | 2.7 |
| | Rules only | 16.7% | 0/10 | 2/2 | – | 0.0 |

The main set covers four cities and includes Hindi-English, Chinese, reversed and paraphrased
requests, and requests that must be refused (unknown places, unknown city, non-route questions).
The trip rules were adjusted after seeing the main set's trip results, so trip accuracy should be
read from the **held-out set**, written afterwards. Both held-out misses were caused by those rules
overriding a correct model reading ("exactly that sequence", "ending up at"); the rules were extended
afterwards, which the held-out figure does not reflect.

### Road routing (30 random trips per city, median ms)

| Method | Sugar Land (time) | Manhattan (distance) | Manhattan (time) | Pune (time) | Chongqing (time) |
|---|---|---|---|---|---|
| Contraction hierarchies | **0.17** | 0.56 | **0.65** | **0.49** | **3.07** |
| A* | 0.72 | **0.20** | 0.91 | 2.19 | 5.48 |
| Dijkstra | 1.12 | 1.12 | 1.14 | 4.12 | 13.65 |
| NetworkX Dijkstra | 1.49 | 1.51 | 1.55 | 5.68 | 18.73 |

Map sizes: Sugar Land 5,844 intersections; Manhattan 4,552; central Pune 15,879; Chongqing core
38,728. No single method wins everywhere: A* wins Manhattan by distance (grid geometry), CH wins the
rest. Weighted A* and beam search are fast but often not optimal (beam search up to 35% off), so the
planner does not offer them. Production routing engines written in C++ are orders of magnitude faster;
these numbers compare methods with each other, not with such engines.

### Multi-stop routes on real deliveries (LaDe, Chongqing)

300 courier trips (median 9 stops) from the LaDe dataset, routed on the Chongqing road map. The best
stop order is a median **37.8% shorter** in distance than the order the courier followed (p25 23.9%,
p75 48.2%) and 37.1% shorter in free-flow time. This is an upper bound on the saving from reordering:
pick-ups, time windows, parking and customer availability are not in the data. Solvers reaching the
best order: OR-Tools 100%, simulated annealing 96%, genetic 87%, or-opt 78%, nearest neighbour 20%.
The coordinates in the public file are in China's GCJ-02 system and were converted to WGS-84; two
independent tests (road fit and building footprints) support this.

### LLM algorithm advisor (24 scenarios × 3 repeats)

| Prompt | Gemini 3.5 Flash | Gemma 4 12B | Qwen 3.8 27B | DeepSeek-R1 8B |
|---|---|---|---|---|
| v1: results only | 98.3% | 84.7% | 82.0% | 72.7% |
| v2: rules in the prompt | – | 88.8% | 92.9% | 96.6% |
| v3: eligible candidates in the input | – | **98.4%** | – | 98.1% |

Errors came mostly from the rules of the question, not from the reading of numbers: once code applies
the rules and the model only chooses among eligible candidates, small local models match the cloud
model. Only 48% of Gemma's v3 explanations passed a check of their numbers, which is why the route
planner checks every explanation.

## Maps

Maps are not included. `routes/download_maps.py` builds them from OpenStreetMap extracts
(Geofabrik), cut to a bounding box with `osmium extract`; `routes/places_offline.py` adds named
places; `routes/names_en.py` adds English and pinyin names for Chongqing. Built maps, extracts and
caches go to `routes/maps/` (git-ignored). Overpass is supported but unreliable for large areas.

## Data and licences

- Code in this repository: MIT licence (see `LICENSE`).
- `routes/ch.py` and `routes/search.py` adapt code from Alaa Khamis, *Optimization Algorithms*
  (Manning, 2024), MIT licence; see `routes/THIRD_PARTY_NOTICES.md` and `routes/tsp/THIRD_PARTY_NOTICES.md`.
- Map data © OpenStreetMap contributors, ODbL. Map tiles in the Workbench are OpenStreetMap's.
- Leaflet 1.9.4 is vendored under its BSD-2-Clause licence (`static/vendor/leaflet/LICENSE`).
- LaDe (Wu et al., KDD 2024) is CC BY-NC 4.0. It is **not** redistributed: download it yourself;
  only aggregate results are published here, with no maps of delivery points; no commercial use.
- Uses OSMnx (Boeing 2025), NetworkX, OR-Tools, Jac/byllm, LiteLLM, pypinyin.

## Limitations

- Pure-Python timings and samples of 30 trips per city.
- Travel times are free-flow estimates; no traffic, turn costs or time-of-day effects.
- Place names come from OpenStreetMap and are incomplete; several places can share a name (the
  planner warns and offers "did you mean" suggestions).
- Explanation checks cover numbers, road names, stop order and traffic claims; direction words
  (left, north) are not checked.
- Evaluation sets are small (36 and 12 requests); the held-out set is the one to quote for trips.

## Authors

Subodh Sonwalkar, with Claude (Anthropic) and Antigravity (Google), which wrote and reviewed much of
the code under his direction. Every result in this README was run and checked on his machine.

## Citation

If you use this code or its results, please cite it (GitHub's "Cite this repository" button reads
`CITATION.cff`):

```bibtex
@software{sonwalkar_2026_jac_llm_route_planner,
  author  = {Sonwalkar, Subodh},
  title   = {jac-llm-route-planner: shortest paths on real city maps, explained by local LLMs},
  year    = {2026},
  version = {0.1.0},
  license = {MIT},
  doi     = {10.5281/zenodo.24971312},
  url     = {https://github.com/SSGITss9/jac-llm-route-planner}
}
```

The DOI above always points to the latest version. To cite exactly v0.1.0, use
[10.5281/zenodo.24971313](https://doi.org/10.5281/zenodo.24971313).

Please also cite the work it builds on, where relevant:

- Boeing, G. (2025). Modeling and analyzing urban networks and amenities with OSMnx. *Geographical Analysis*, 57(4).
- Wu, L., et al. (2024). LaDe: The first comprehensive last-mile express dataset from industry. *KDD 2024*.
- Geisberger, R., Sanders, P., Schultes, D., and Delling, D. (2008). Contraction hierarchies: Faster and simpler hierarchical routing in road networks. *WEA 2008*.
- Duan, R., et al. (2025). Breaking the sorting barrier for directed single-source shortest paths. arXiv:2504.17033.
- Khamis, A. (2024). *Optimization Algorithms: AI techniques for design, planning, and control problems*. Manning.
- OpenStreetMap contributors. Map data under the Open Database License (ODbL).
