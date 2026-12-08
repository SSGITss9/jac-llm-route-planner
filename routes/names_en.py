"""Build offline English/pinyin name tables for OSM city extracts.

Reads an OpenStreetMap PBF extract (read-only via pyosmium) and extracts
name / name:en pairs for all named roads and places, falling back to
pypinyin transliteration with standard road/bridge suffix rules.

Usage:
    .venv/bin/python -m routes.names_en [city_key]
Default city_key: chongqing_core
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any

from pypinyin import Style, lazy_pinyin

from routes.download_maps import PLACE_TAGS

HERE = Path(__file__).resolve().parent
MAPS_DIR = HERE / "maps"
EXTRACTS_DIR = MAPS_DIR / "extracts"
STATIC_DIR = HERE.parent / "static"

# Generic endings peeled off the end of a name, longest first (applied repeatedly), so that
# 泰山大道东段 -> "Taishan Dadao Dongduan" rather than one run-on word. Road endings follow
# the usual Chinese road-sign style (解放西路 -> "Jiefang Xilu"); a few unambiguous
# feature words are given in English.
SECTION_SUFFIXES: tuple[tuple[str, str], ...] = tuple(
    (f"{zh}段", f"{py}duan") for zh, py in (
        ("东", "Dong"), ("西", "Xi"), ("南", "Nan"), ("北", "Bei"), ("中", "Zhong"),
        ("一", "Yi"), ("二", "Er"), ("三", "San"), ("四", "Si"), ("五", "Wu"),
    )
)
ROAD_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("高速公路", "Expressway"),
    ("快速路", "Expressway"),
    ("高速", "Expressway"),
    ("隧道", "Tunnel"),
    ("立交", "Interchange"),
    ("大桥", "Bridge"),
    ("大道", "Dadao"),
    ("支路", "Zhilu"),
    ("路", "Lu"),
    ("街", "Jie"),
    ("巷", "Xiang"),
)
_DIRECTIONS = {"东": "Dong", "西": "Xi", "南": "Nan", "北": "Bei", "中": "Zhong"}
PLACE_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("地铁站", "Metro Station"),
    ("火车站", "Railway Station"),
    ("小学", "Primary School"),
    ("中学", "Middle School"),
    ("大学", "University"),
    ("学校", "School"),
    ("医院", "Hospital"),
    ("公园", "Park"),
    ("广场", "Square"),
    ("酒店", "Hotel"),
    ("宾馆", "Hotel"),
    ("市场", "Market"),
    ("幼儿园", "Kindergarten"),
)
_ALL_SUFFIXES = SECTION_SUFFIXES + ROAD_SUFFIXES + PLACE_SUFFIXES


def is_latin_name(name: str) -> bool:
    """True if the name contains no CJK characters (e.g. '7-Eleven', 'G212'): keep it as is."""
    return not re.search(r"[\u3400-\u9fff\uf900-\ufaff]", name or "")


_CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
_TOKEN_RE = re.compile(r"([\u4e00-\u9fff]+|[^\u4e00-\u9fff]+)")


def normalize_search_text(text: str) -> str:
    """Normalize text for case-insensitive matching ignoring spaces and tone marks."""
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFD", text)
    no_marks = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", "", no_marks).lower()


def _py(run: str) -> str:
    return "".join(lazy_pinyin(run, style=Style.NORMAL)).capitalize()


def _transliterate_cjk_run(run: str) -> str:
    """Pinyin for a CJK run: generic endings split off as separate words, the stem joined."""
    tail: list[str] = []
    stem = run
    changed = True
    while changed and stem:
        changed = False
        for zh_suffix, en_suffix in _ALL_SUFFIXES:
            if stem.endswith(zh_suffix) and len(stem) > len(zh_suffix):
                stem = stem[: -len(zh_suffix)]
                word = en_suffix
                # 西路 -> "Xilu", 东街 -> "Dongjie": a direction belongs to the road word
                if zh_suffix in ("路", "街", "大道") and len(stem) > 1 and stem[-1] in _DIRECTIONS:
                    word = _DIRECTIONS[stem[-1]] + en_suffix.lower()
                    stem = stem[:-1]
                tail.insert(0, word)
                changed = True
                break
    return " ".join([_py(stem)] + tail) if stem else " ".join(tail)


def transliterate_zh(name: str) -> str:
    """Transliterate a Chinese (or mixed) name to title-cased pinyin.

    - Syllables within each CJK word/stem are joined and title-cased.
    - Common suffixes are mapped:
        路 -> Lu, 街 -> Jie, 大道 -> Dadao, 高速(公路) -> Expressway, 大桥 -> Bridge.
    - Non-CJK segments (ASCII, digits, punctuation) are preserved cleanly.
    """
    # Full-width brackets and spaces (common in Chinese names) become ASCII ones
    cleaned = name.translate(str.maketrans({"（": "(", "）": ")", "　": " ", "，": ",", "、": ","})).strip()
    if not cleaned:
        return ""
    if not _CJK_RE.search(cleaned):
        return cleaned

    parts: list[str] = []
    for token in _TOKEN_RE.findall(cleaned):
        if _CJK_RE.fullmatch(token):
            parts.append(_transliterate_cjk_run(token))
        else:
            stripped = token.strip()
            if stripped:
                parts.append(stripped)

    # Join tokens cleanly, avoiding stray spaces around punctuation
    result = " ".join(parts)
    result = re.sub(r"\s+([,.)\]}\-_/])", r"\1", result)
    result = re.sub(r"([(\[{/\-])\s+", r"\1", result)
    result = re.sub(r"(\w)\(", r"\1 (", result)  # "7-Eleven (..." not "7-Eleven(..."
    return re.sub(r"\s+", " ", result).strip()


def _is_place_tags(tags: Any) -> bool:
    """Return True if OSM tag mapping matches PLACE_TAGS from download_maps."""
    for key, val in PLACE_TAGS.items():
        if val is True:
            if key in tags:
                return True
        elif tags.get(key) == val:
            return True
    return False


def build_names_en(
    extract_path: Path,
    output_path: Path,
    city: str = "chongqing_core",
    gazetteer_path: Path | None = None,
    static_places_out: Path | None = None,
) -> dict[str, Any]:
    """Read OSM PBF extract (read-only) and build <city>.names_en.json."""
    import osmium

    if not extract_path.exists():
        raise FileNotFoundError(f"OSM extract not found: {extract_path}")

    class NameCollector(osmium.SimpleHandler):
        def __init__(self) -> None:
            super().__init__()
            self.roads: dict[str, str] = {}
            self.places: dict[str, str] = {}

        @staticmethod
        def _record(store: dict[str, str], zh: str, en: str) -> None:
            zh_clean = zh.strip()
            en_clean = en.strip() if en else ""
            if not zh_clean:
                return
            if zh_clean not in store or (en_clean and not store[zh_clean]):
                store[zh_clean] = en_clean

        def node(self, n: Any) -> None:
            t = n.tags
            name = t.get("name")
            if name and _is_place_tags(t):
                self._record(self.places, name, t.get("name:en", ""))

        def way(self, w: Any) -> None:
            t = w.tags
            name = t.get("name")
            if not name:
                return
            en = t.get("name:en", "")
            if "highway" in t:
                self._record(self.roads, name, en)
            if _is_place_tags(t):
                self._record(self.places, name, en)

        def relation(self, r: Any) -> None:
            t = r.tags
            name = t.get("name")
            if not name:
                return
            en = t.get("name:en", "")
            if "highway" in t or t.get("route") == "road":
                self._record(self.roads, name, en)
            if _is_place_tags(t):
                self._record(self.places, name, en)

    collector = NameCollector()
    collector.apply_file(str(extract_path))

    roads_dict: dict[str, dict[str, Any]] = {}
    roads_osm = 0
    roads_pinyin = 0
    for zh in sorted(collector.roads):
        en = collector.roads[zh] or None
        source = "osm" if en else ("original" if is_latin_name(zh) else "pinyin")
        if source == "osm":
            roads_osm += 1
        elif source == "pinyin":
            roads_pinyin += 1
        roads_dict[zh] = {
            "zh": zh,
            "en": en,
            "pinyin": transliterate_zh(zh),
            "source": source,
        }

    places_dict: dict[str, dict[str, Any]] = {}
    places_osm = 0
    places_pinyin = 0
    for zh in sorted(collector.places):
        en = collector.places[zh] or None
        source = "osm" if en else ("original" if is_latin_name(zh) else "pinyin")
        if source == "osm":
            places_osm += 1
        elif source == "pinyin":
            places_pinyin += 1
        places_dict[zh] = {
            "zh": zh,
            "en": en,
            "pinyin": transliterate_zh(zh),
            "source": source,
        }

    payload: dict[str, Any] = {
        "city": city,
        "counts": {
            "roads_total": len(roads_dict),
            "roads_osm": roads_osm,
            "roads_pinyin": roads_pinyin,
            "places_total": len(places_dict),
            "places_osm": places_osm,
            "places_pinyin": places_pinyin,
        },
        "roads": roads_dict,
        "places": places_dict,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")

    # Optionally emit a compact static places lookup for client-side nearby-place labels
    if gazetteer_path and gazetteer_path.exists() and static_places_out is not None:
        gaz = json.loads(gazetteer_path.read_text(encoding="utf-8"))
        compact_places: list[dict[str, Any]] = []
        for p in gaz.get("places", []):
            zh = str(p.get("name", "")).strip()
            if not zh:
                continue
            entry = places_dict.get(zh)
            en_val = (entry["en"] if entry and entry.get("en") else None) or p.get("name_en") or None
            if en_val:
                disp_en = en_val
                src = "osm"
            elif entry:
                disp_en = entry["pinyin"]
                src = entry.get("source", "pinyin")
            else:
                disp_en = transliterate_zh(zh)
                src = "original" if is_latin_name(zh) else "pinyin"
            compact_places.append({
                "zh": zh,
                "en": disp_en,
                "source": src,
                "kind": p.get("kind", "place"),
                "node": int(p["node"]),
                "lat": round(float(p["lat"]), 6),
                "lon": round(float(p["lon"]), 6),
            })
        static_places_out.parent.mkdir(parents=True, exist_ok=True)
        static_places_out.write_text(json.dumps(compact_places, ensure_ascii=False), encoding="utf-8")

    return payload


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    city = args[0] if args else "chongqing_core"

    extract_path = EXTRACTS_DIR / f"{city}.osm.pbf"
    output_path = MAPS_DIR / f"{city}.names_en.json"
    gazetteer_path = MAPS_DIR / f"{city}.gazetteer.json"
    static_places_out = STATIC_DIR / f"{city}_places_en.json"

    result = build_names_en(
        extract_path=extract_path,
        output_path=output_path,
        city=city,
        gazetteer_path=gazetteer_path,
        static_places_out=static_places_out,
    )
    c = result["counts"]
    print(f"Built {output_path}")
    print(f"  Roads : {c['roads_total']} total | {c['roads_osm']} OSM English | {c['roads_pinyin']} pinyin only | {c['roads_total'] - c['roads_osm'] - c['roads_pinyin']} already in Latin script")
    print(f"  Places: {c['places_total']} total | {c['places_osm']} OSM English | {c['places_pinyin']} pinyin only | {c['places_total'] - c['places_osm'] - c['places_pinyin']} already in Latin script")
    if static_places_out.exists():
        print(f"Built {static_places_out} ({static_places_out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
