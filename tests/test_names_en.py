"""Unit tests for routes/names_en.py and names_en integration in routes/map_service.py."""

import networkx as nx
import pytest

import routes.map_service as map_service
from routes.names_en import normalize_search_text, transliterate_zh


def test_transliterate_five_fixed_names():
    """Verify pypinyin transliteration and common suffix rules on 5 fixed names."""
    cases = [
        ("劳动路", "Laodong Lu"),
        ("解放西街", "Jiefang Xijie"),
        ("渝鲁大道", "Yulu Dadao"),
        ("兰海高速", "Lanhai Expressway"),
        ("朝天门大桥", "Chaotianmen Bridge"),
    ]
    for zh, expected in cases:
        assert transliterate_zh(zh) == expected


def test_transliterate_splits_generic_endings_and_keeps_latin_names():
    """Compound endings become separate words; names already in Latin script are untouched."""
    from routes.names_en import is_latin_name

    cases = [
        ("泰山大道东段", "Taishan Dadao Dongduan"),
        ("渝州路二段", "Yuzhou Lu Erduan"),
        ("鹅公岩隧道", "Egongyan Tunnel"),
        ("巴蜀中学", "Bashu Middle School"),
        ("凯伦酒店", "Kailun Hotel"),
        ("华良学校", "Hualiang School"),
        ("松树桥中学（A区）", "Songshuqiao Middle School (A Qu)"),
        ("7-Eleven（解放碑店）", "7-Eleven (Jiefangbeidian)"),
    ]
    for zh, expected in cases:
        assert transliterate_zh(zh) == expected
    assert is_latin_name("7-Eleven") and is_latin_name("G212")
    assert not is_latin_name("重庆北站")
    assert transliterate_zh("7-Eleven") == "7-Eleven"

    # Tone marks, spaces, and case are ignored by normalize_search_text
    assert normalize_search_text("Láodòng Lù") == "laodonglu"
    assert normalize_search_text("Laodong Lu") == "laodonglu"
    assert normalize_search_text("  LAODONG   LU ") == "laodonglu"


def _make_zh_city(key: str, *, with_names_en: bool) -> map_service.CityData:
    G = nx.MultiDiGraph()
    G.add_node(0, x=106.5000, y=29.5500)
    G.add_node(1, x=106.5005, y=29.5500)
    G.add_node(2, x=106.5010, y=29.5500)
    G.add_node(3, x=106.5015, y=29.5500)

    G.add_edge(0, 1, key=0, length=100.0, travel_time=10.0, name="劳动路")
    G.add_edge(1, 2, key=0, length=120.0, travel_time=12.0, name="渝鲁大道")
    G.add_edge(2, 3, key=0, length=90.0, travel_time=9.0, name="朝天门大桥")

    gazetteer = {
        "places": [
            {"name": "重庆北站", "kind": "railway=station", "node": 0, "lat": 29.5500, "lon": 106.5000, "name_en": "Chongqing North"},
            {"name": "解放碑", "kind": "tourism=attraction", "node": 2, "lat": 29.5500, "lon": 106.5010},
        ],
        "streets": {
            "劳动路": [0, 1],
            "渝鲁大道": [1, 2],
            "朝天门大桥": [2, 3],
        },
        "intersections": {
            "劳动路 & 渝鲁大道": 1,
        },
    }
    meta = {
        "key": key,
        "label": "Synthetic Zh City",
        "max_speed_kph": 60.0,
        "bbox": {"south": 29.54, "north": 29.56, "west": 106.49, "east": 106.51},
    }
    names_en = None
    if with_names_en:
        names_en = {
            "city": key,
            "roads": {
                "劳动路": {"zh": "劳动路", "en": "Laodong Road", "pinyin": "Laodong Lu", "source": "osm"},
                "渝鲁大道": {"zh": "渝鲁大道", "en": None, "pinyin": "Yulu Dadao", "source": "pinyin"},
                "朝天门大桥": {"zh": "朝天门大桥", "en": "Chaotianmen Bridge", "pinyin": "Chaotianmen Bridge", "source": "osm"},
            },
            "places": {
                "重庆北站": {"zh": "重庆北站", "en": "Chongqing North", "pinyin": "Chongqingbeizhan", "source": "osm"},
                "解放碑": {"zh": "解放碑", "en": None, "pinyin": "Jiefangbei", "source": "pinyin"},
            },
        }
    return map_service.CityData(key, G, gazetteer, meta, names_en=names_en)


@pytest.fixture
def zh_cities():
    with map_service._CACHE_LOCK:
        map_service._CACHE["syn_zh_en"] = _make_zh_city("syn_zh_en", with_names_en=True)
        map_service._CACHE["syn_zh_plain"] = _make_zh_city("syn_zh_plain", with_names_en=False)
    yield
    with map_service._CACHE_LOCK:
        map_service._CACHE.pop("syn_zh_en", None)
        map_service._CACHE.pop("syn_zh_plain", None)


def test_search_finds_road_by_english_and_pinyin(zh_cities):
    """search() matches roads by OSM English name and by pinyin ignoring spaces and tone marks."""
    # Match by OSM English name
    res_en = map_service.search("syn_zh_en", "Laodong Road")
    streets_en = [r for r in res_en if r["type"] == "street"]
    assert len(streets_en) == 1
    assert streets_en[0]["name_zh"] == "劳动路"
    assert streets_en[0]["name_en"] == "Laodong Road"
    assert streets_en[0]["name_source"] == "osm"

    # Match same road by pinyin with tone marks and no space
    res_py1 = map_service.search("syn_zh_en", "LáodòngLù")
    streets_py1 = [r for r in res_py1 if r["type"] == "street"]
    assert len(streets_py1) == 1
    assert streets_py1[0]["name_zh"] == "劳动路"

    # Match pinyin-only road ignoring spaces & tone marks
    res_py2 = map_service.search("syn_zh_en", "yúlǔ dadao")
    streets_py2 = [r for r in res_py2 if r["type"] == "street"]
    assert len(streets_py2) == 1
    assert streets_py2[0]["name_zh"] == "渝鲁大道"
    assert streets_py2[0]["name_en"] == "Yulu Dadao"
    assert streets_py2[0]["name_source"] == "pinyin"


def test_route_roads_and_places_carry_name_en(zh_cities):
    """route() adds name_en and name_source to roads and place endpoints when names_en exists."""
    facts = map_service.route("syn_zh_en", 0, 2, weight="length", method="dijkstra")

    # Top-level keys remain strictly unchanged
    assert set(facts.keys()) == {
        "city", "weight", "method_used", "method_reason",
        "origin", "destination", "distance_m", "travel_time_s",
        "compute_ms", "nodes_settled", "path_nodes", "geometry",
        "roads", "alternatives", "warnings",
    }

    # Roads carry name_en and name_source
    assert len(facts["roads"]) == 2
    assert facts["roads"][0]["name"] == "劳动路"
    assert facts["roads"][0]["name_en"] == "Laodong Road"
    assert facts["roads"][0]["name_source"] == "osm"
    assert facts["roads"][1]["name"] == "渝鲁大道"
    assert facts["roads"][1]["name_en"] == "Yulu Dadao"
    assert facts["roads"][1]["name_source"] == "pinyin"

    # Origin and destination come from places -> carry name_en and name_source
    assert facts["origin"]["name_en"] == "Chongqing North"
    assert facts["origin"]["name_source"] == "osm"
    assert facts["destination"]["name_en"] == "Jiefangbei"
    assert facts["destination"]["name_source"] == "pinyin"

    # Non-place destination node (node 3) does NOT gain name_en
    facts2 = map_service.route("syn_zh_en", 0, 3, weight="length", method="dijkstra")
    assert "name_en" not in facts2["destination"]
    assert "name_source" not in facts2["destination"]


def test_city_without_names_file_unchanged(zh_cities):
    """Nothing changes for cities that do not have a names_en.json file."""
    # Search does not match pinyin and keeps exact original keys
    assert map_service.search("syn_zh_plain", "yuludadao") == []
    res = map_service.search("syn_zh_plain", "劳动")
    assert len(res) >= 1
    for item in res:
        assert set(item.keys()) == {"type", "name", "node", "lat", "lon", "kind"}

    # Route roads and origin/destination keep exact original keys
    facts = map_service.route("syn_zh_plain", 0, 2, weight="length", method="dijkstra")
    assert set(facts["origin"].keys()) == {"node", "lat", "lon"}
    assert set(facts["destination"].keys()) == {"node", "lat", "lon"}
    for rd in facts["roads"]:
        assert set(rd.keys()) == {"name", "length_m"}
