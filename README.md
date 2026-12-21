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
| Claim checker | `claimcheck`, a standard-library package: numbers up to display rounding, near-misspelt names, comparative claims, numbers credited to the wrong item, and a retry-then-template guard; the planner's checker is built on it | `claimcheck/` |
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
| Held-out trips set 2, 22 requests, temperature 0 | Gemma 4 12B, LM Studio | 86.4% | 17/20 | 2/2 | 100% | 3.6 |
| | Gemma 4 26B, Ollama, thinking off | **90.9%** | **18/20** | 2/2 | 100% | 2.4 |
| | qwen3.6-27b, LM Studio | **90.9%** | **18/20** | 2/2 | 100% | 10.7 |
| | Rules only | 9.1% | 0/20 | 2/2 | 100% (template) | 0.1 |

The main set covers four cities and includes Hindi-English, Chinese, reversed and paraphrased
requests, and requests that must be refused (unknown places, unknown city, non-route questions).
The trip rules were adjusted after seeing the main set's trip results, so trip accuracy should be
read from the **held-out set**, written afterwards. Both misses on the first held-out set
came from phrasings the rules did not know ("exactly that sequence", "ending up at"); that the models
had read them correctly was inferred, because those runs did not log the model's reading. The rules
were extended afterwards, which that figure does not reflect. A second held-out set (20 trips) logs
each model's reading before the rules: there the rules repaired 5–9 readings per model and broke one.
The models' own readings, before the rules, were correct on 9, 10 and 14 of the 20 trips (Gemma 12B,
Gemma 26B, qwen); most errors were a "keep this order" flag set on trips that did not ask for it.
With default sampling instead of temperature 0, the trip scores were 16, 18 and 18 of 20.

### Explanation checker against a human rater

| Comparison (53 explanations, out of sample) | Agreement | False acceptance | False rejection | κ |
|---|---|---|---|---|
| Frozen checker vs final labels | 49 (82–97%) | 1/7 | 3/46 | 0.71 |
| Frozen checker vs labels as first rated | 42 (67–88%) | 8/14 | 3/39 | 0.40 |
| Checker as it ran then | 35 (53–77%) | 1/7 | 17/46 | 0.25 |

One rater, the author. The final labels count a warning left out of an explanation as not wrong,
because code appends missing warnings before display; that rule was settled after the rating, with the
key open, and changed 7 labels, all on explanations the checker had accepted. Both rows are reported.
On the development set a strict exact-match check rejected 49 of 51 correct explanations.
`python routes/results/rating/score_rating.py` rebuilds this table from `human_labels.json`.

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
The coordinates in the public file are consistent with GCJ-02, the coordinate system Chinese regulations
require for published map data; two independent tests (road fit and building footprints) support this, so
they were converted to WGS-84 with the widely used open-source method before matching to OpenStreetMap.

### LLM algorithm advisor (24 scenarios × 3 repeats)

| Prompt | Gemini 3.5 Flash | Gemma 4 12B | Qwen 3.8 27B | DeepSeek-R1 8B |
|---|---|---|---|---|
| v1: results only | 98.3% | 84.7% | 82.0% | 72.7% |
| v2: rules in the prompt | – | 88.8% | 92.9% | 96.6% |
| v3: eligible candidates in the input | – | **98.4%** | – | 98.1% |

Errors came mostly from the rules of the question, not from the reading of numbers: once code applies
the rules and the model only chooses among eligible candidates, small local models match the cloud
model. Gemma's v3 rationales quoted real numbers in 22 of 23
answers, but 12 of 23 contained garbled field names; a free-text reason can be wrong in ways a number
check misses, which is why the route planner checks every explanation it shows.

On real road maps (99 questions with a clear answer), three changes to the question and answer format
(removing an ambiguous input field, asking for the reason before the pick, temperature 0) took the
three local models from 33–97 to 99 of 99. The changes were chosen one after another on the same
questions, so the frozen designs were then tested on fresh questions (checksums in
`llm_bench/FRESH_MANIFEST.sha256`, written before any model run):

| Fresh test of the frozen design | Gemma 4 12B | Gemma 4 26B | qwen3.6-27b | DeepSeek-R1 8B |
|---|---|---|---|---|
| Road maps, v4, 30 clear questions from new trips × 3 repeats | 90/90 | 90/90 | 90/90 | – |
| Synthetic graphs, v3, new seeds 101–404 | 97.8% | – | – | 98.0% |

On the fresh road questions qwen3.6-27b's reasons still called another algorithm fastest in 9 of
105 (12 of 105 on the tuning questions), though every clear pick was right.

A comparative-claim check (`claimcheck.compare`, below), run after the fact on all 1,575 logged
road-advisor reasons, flags the same reasons on the v4 runs (qwen 12/105 tuned, 9/105 fresh; Gemma none)
and more on earlier rounds, where false claims often agree with a wrong pick:
`python llm_bench/score_comparisons.py`.

### `claimcheck`: the checker as a reusable package

The explanation checker is a small standard-library package, `claimcheck/`, that any project can use to
check model-written prose against facts its own code computed: numbers up to display rounding (or exactly,
as a strict baseline), near-misspelt names, comparative and superlative claims, numbers credited to the wrong
item, and a generate-check-retry-template guard. The route planner's checker is built on it; moving it there
changed no verdict on any of the 641 logged explanations (`routes/results/rating2/regress_checker.py`).
See `claimcheck/README.md`.

## Maps

Maps are not included. You build each city once from an OpenStreetMap extract; after that everything
runs offline. Built maps and extracts go to `routes/maps/` (git-ignored).

**1. Install osmium-tool**, which cuts a small area out of a large extract:

```bash
brew install osmium-tool          # macOS (Homebrew)
sudo apt install osmium-tool      # Debian / Ubuntu
osmium --version                  # check it is on your PATH
```

**2. Download the regional extract for each city** from Geofabrik (download.geofabrik.de). Sizes are
from December 2026.

| City key | Geofabrik file | Size |
|---|---|---|
| `sugar_land` | north-america/us/texas-latest.osm.pbf | about 700 MB |
| `manhattan` | north-america/us/new-york-latest.osm.pbf | about 480 MB |
| `pune_central` | asia/india/western-zone-latest.osm.pbf (if your cut in step 3 comes out nearly empty, use asia/india-latest.osm.pbf, 1.6 GB) | about 215 MB |
| `chongqing_core` | asia/china/chongqing-latest.osm.pbf | about 31 MB |

**3. Cut each city out with `osmium extract`.** The boxes are west,south,east,north in degrees and
cover each map with a margin. The file names must be exactly these, in `routes/maps/extracts/`:

```bash
mkdir -p routes/maps/extracts
osmium extract -b -95.70,29.54,-95.58,29.67   texas-latest.osm.pbf      -o routes/maps/extracts/sugar_land.osm.pbf
osmium extract -b -74.03,40.69,-73.90,40.89   new-york-latest.osm.pbf   -o routes/maps/extracts/manhattan.osm.pbf
osmium extract -b 73.79,18.46,73.92,18.58     western-zone-latest.osm.pbf -o routes/maps/extracts/pune_central.osm.pbf
osmium extract -b 106.22,29.35,106.78,29.85   chongqing-latest.osm.pbf  -o routes/maps/extracts/chongqing_core.osm.pbf
```

Each cut file is a few megabytes (ours: Sugar Land 3.4 MB, Manhattan 26 MB, Pune 5.7 MB, Chongqing
8.7 MB). The regional files can be deleted afterwards.

**4. Build the road networks, then add named places**, one city at a time:

```bash
.venv/bin/python -m routes.download_maps --only chongqing_core --pbf routes/maps/extracts/chongqing_core.osm.pbf
.venv/bin/python -m routes.places_offline --only chongqing_core
```

Repeat for `sugar_land`, `manhattan` and `pune_central`. Pune and Chongqing are cut to a fixed radius around the
city centre. Sugar Land and Manhattan are cut to the city boundary, which needs one online lookup
(OpenStreetMap's Nominatim); without internet the whole box is kept, giving a slightly larger map.
`routes/names_en.py` adds English and pinyin names for Chongqing when the map loads.

**5. Check the result:** `.venv/bin/pytest -q` now also runs the tests that need the maps, and
`routes/maps/<city>.meta.json` records each map's size and bounding box.

OpenStreetMap changes daily, so a map built today differs slightly from ours (built in November
2026 from extracts of that month): the paper's map sizes and timings will not match exactly.
Sugar Land can also be built straight from OpenStreetMap's Overpass service with
`.venv/bin/python -m routes.download_maps --only sugar_land`, as ours was; Overpass is unreliable
for the larger cities.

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
- The checker's agreement figures measure agreement with one rater, the author; there is no second rater.
- No baseline in which the model itself computes routes was run, and thinking-on models were not compared.
- Evaluation sets are small (36 requests, and held-out sets of 12 and 22); the held-out sets are the ones to quote for trips.

## Authors

Subodh Sonwalkar, with Claude (Anthropic) and Antigravity (Google), which wrote and reviewed much of
the code under his direction. Every result in this README was run and checked on his machine.

## Paper

Sonwalkar, S. *Let Code Compute, Let the Model Talk: Checked LLM Explanations and Algorithm Selection for
Shortest-Path and Multi-Stop Routing on a Laptop.* Preprint in preparation (arXiv link to follow). Its
appendix gives the commands that rebuild its tables and figures from this repository, with the maps
rebuilt from OpenStreetMap (see "Maps") and the LaDe data obtained from its authors.

## Citation

If you use this code or its results, please cite it (GitHub's "Cite this repository" button reads
`CITATION.cff`):

```bibtex
@software{sonwalkar_2026_jac_llm_route_planner,
  author  = {Sonwalkar, Subodh},
  title   = {jac-llm-route-planner: shortest paths on real city maps, explained by local LLMs},
  year    = {2026},
  version = {0.3.0},
  license = {MIT},
  doi     = {10.5281/zenodo.24971312},
  url     = {https://github.com/SSGITss9/jac-llm-route-planner}
}
```

The DOI above always points to the latest version. To cite exactly v0.3.0, use
[10.5281/zenodo.25473237](https://doi.org/10.5281/zenodo.25473237); for v0.2.0,
[10.5281/zenodo.25438367](https://doi.org/10.5281/zenodo.25438367); for v0.1.0,
[10.5281/zenodo.24971313](https://doi.org/10.5281/zenodo.24971313).

Please also cite the work it builds on, where relevant:

- Boeing, G. (2025). Modeling and analyzing urban networks and amenities with OSMnx. *Geographical Analysis*, 57(4).
- Wu, L., et al. (2024). LaDe: The first comprehensive last-mile express dataset from industry. *KDD 2024*.
- Geisberger, R., Sanders, P., Schultes, D., and Delling, D. (2008). Contraction hierarchies: Faster and simpler hierarchical routing in road networks. *WEA 2008*.
- Duan, R., et al. (2025). Breaking the sorting barrier for directed single-source shortest paths. arXiv:2504.17033.
- Khamis, A. (2024). *Optimization Algorithms: AI techniques for design, planning, and control problems*. Manning.
- OpenStreetMap contributors. Map data under the Open Database License (ODbL).
