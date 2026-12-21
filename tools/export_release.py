#!/usr/bin/env python3
"""Copy the publishable files of sp_sandbox into a clean folder that becomes the public repository.

    python release/export_release.py <target-folder>        (run from sp_sandbox/)

Only files matching INCLUDE are copied; anything matching NEVER is refused even if included.
Absolute paths of this machine inside copied text files are rewritten to repository-relative ones,
and the export is scanned for secrets and personal paths at the end (non-zero exit if any are found).
The working folder is not changed.
"""
from __future__ import annotations

import fnmatch
import re
import shutil
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent          # sp_sandbox/
REL = SRC / "release"

INCLUDE = [
    "workbench.py", "benchmark.py", "advisor.jac",
    "nx_extensions/*.py",
    "claimcheck/*.py", "claimcheck/README.md",
    "routes/*.py", "routes/planner_talk.jac", "routes/talk_cases.json", "routes/talk_cases_trips_holdout.json",
    "routes/talk_cases_trips_holdout2.json",
    "routes/THIRD_PARTY_NOTICES.md",
    "routes/tsp/*.py", "routes/tsp/README.md", "routes/tsp/THIRD_PARTY_NOTICES.md",
    "routes/tsp/data/berlin52.tsp", "routes/tsp/data/eilA101.vrp",
    "routes/tsp/data/Final_School_Bus_Stops_QES.csv", "routes/tsp/data/Trip_matrix.csv",
    "routes/tsp/results/tsp_results.json",
    "routes/results/road_*.json", "routes/results/lade_study_summary.json",
    "routes/results/talk_eval_*.jsonl", "routes/results/talk_eval_*.summary.json",
    "routes/results/talk_eval_*.explain_rows.csv", "routes/results/talk_eval_*.explain_summary.json",
    "routes/results/rating/*.py", "routes/results/rating/*.json",      # human ratings (section 5, Table 4)
    "routes/results/rating2/*.py", "routes/results/rating2/*.json",
    "llm_bench/*.py", "llm_bench/*.jac", "llm_bench/README.md", "llm_bench/scenarios/*.json",
    "llm_bench/scenarios_road/*.json", "llm_bench/scenarios_road_v2/*.json",
    "llm_bench/scenarios_road_fresh/*.json", "llm_bench/scenarios_fresh/*.json", "llm_bench/FRESH_MANIFEST.sha256",
    "routes/results/road_fresh/*.json", "llm_bench/results/summary.fresh.csv", "llm_bench/results/summary.fresh.json",
    "llm_bench/results/summary.csv", "llm_bench/results/summary.json", "llm_bench/results/*.jsonl",
    "llm_bench/results/road_*summary.csv", "llm_bench/results/road_*summary.json", "llm_bench/results/road_*mcnemar.csv", "llm_bench/results/road_comparisons.csv",
    "static/index.html", "static/map.html", "static/map.js", "static/map.css",
    "static/vendor/leaflet/*", "static/vendor/leaflet/images/*",
    "tests/*.py",
]
NEVER = [
    ".env", "*.env", "*.bak", "*.pyc", ".DS_Store", "*/__pycache__/*", "*/.jac/*",
    "routes/maps/*", "routes/tsp/data/lade/*", "stack/*", "tests/test_stack_failure_map.py",
    "routes/results/*_days.csv", "routes/results/talk_last.json", "static/*_places_en.json",
    "llm_bench/results/archive/*", "llm_bench/results/*pilot*",
    "*.pre[0-9]*", "*.pre_*",   # backups made before an edit (talk.py.pre32, run_bench.py.pre_v4)
]
# Files written by the release itself (source in release/ -> path in the repository)
FROM_RELEASE = {
    "README.md": "README.md", "LICENSE": "LICENSE", "CITATION.cff": "CITATION.cff", "SECURITY.md": "SECURITY.md", "pyproject.toml": "pyproject.toml",
    "ci.yml": ".github/workflows/ci.yml", "gitignore": ".gitignore", "export_release.py": "tools/export_release.py",
}
SECRET = re.compile(r"(AIza[0-9A-Za-z_\-]{20,}|sk-[A-Za-z0-9]{20,}|hf_[A-Za-z0-9]{20,}|"
                    r"(?:API_KEY|SECRET|TOKEN|PASSWORD)\s*=\s*['\"]?[A-Za-z0-9_\-]{12,})")
TEXT_SUFFIXES = {".py", ".jac", ".json", ".jsonl", ".md", ".html", ".js", ".css", ".csv", ".toml", ".yml", ".txt", ".tsp", ".vrp", ""}


def matches(rel: str, patterns: list[str]) -> bool:
    return any(fnmatch.fnmatch(rel, p) for p in patterns)


def main(target: Path) -> int:
    if target.exists() and any(target.iterdir()):
        print(f"{target} is not empty; choose a new folder.")
        return 2
    target.mkdir(parents=True, exist_ok=True)
    home_paths = {str(SRC) + "/", str(SRC)}
    copied, refused = [], []
    for path in sorted(SRC.rglob("*")):
        if not path.is_file() or ".venv" in path.parts or path.is_relative_to(REL):
            continue
        rel = path.relative_to(SRC).as_posix()
        if not matches(rel, INCLUDE):
            continue
        if matches(rel, NEVER) or path.name in (".env",):
            refused.append(rel)
            continue
        dest = target / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="strict")
            for hp in sorted(home_paths, key=len, reverse=True):
                text = text.replace(hp, "" if hp.endswith("/") else ".")
            dest.write_text(text, encoding="utf-8")
        else:
            shutil.copy2(path, dest)
        copied.append(rel)
    # NetworkX-PR notes from the old top-level README
    if (SRC / "README.md").exists():
        (target / "nx_extensions/README.md").write_text((SRC / "README.md").read_text(encoding="utf-8"), encoding="utf-8")
        copied.append("nx_extensions/README.md")
    for src_name, dest_rel in FROM_RELEASE.items():
        if (REL / src_name).exists():
            dest = target / dest_rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(REL / src_name, dest)
            copied.append(dest_rel)

    problems = []
    for f in target.rglob("*"):
        if f.is_file() and f.suffix in TEXT_SUFFIXES and f.relative_to(target).as_posix() != "tools/export_release.py":
            t = f.read_text(encoding="utf-8", errors="ignore")
            for m in SECRET.finditer(t):
                problems.append(f"possible secret in {f.relative_to(target)}: {m.group(0)[:12]}…")
            if "/Users/" in t or "/home/" in t:
                problems.append(f"personal path in {f.relative_to(target)}")
    size = sum(f.stat().st_size for f in target.rglob("*") if f.is_file())
    print(f"Copied {len(copied)} files ({size / 1e6:.1f} MB) to {target}")
    if refused:
        print(f"Refused {len(refused)}: " + ", ".join(refused[:10]) + (" …" if len(refused) > 10 else ""))
    for p in problems:
        print("CHECK:", p)
    print("Secret and path scan:", "clean" if not problems else f"{len(problems)} item(s) to check")
    return 1 if problems else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(Path(sys.argv[1]).expanduser().resolve()))
