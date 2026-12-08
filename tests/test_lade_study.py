"""Tests for routes/lade_study.py that need neither the LaDe data nor the map files."""

from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd

from routes.lade_study import gcj_to_wgs, open_path_solutions, seq_cost, units, wgs_to_gcj


def test_gcj_offset_and_round_trip():
    # In central Chongqing the GCJ-02 offset is about 373 m east and 300 m south
    lng, lat = 106.5, 29.6
    glng, glat = wgs_to_gcj(lng, lat)
    assert 360 < (glng - lng) * 96_800 < 385
    assert -310 < (glat - lat) * 111_000 < -290
    blng, blat = gcj_to_wgs(glng, glat)
    assert abs(blng - lng) < 1e-7 and abs(blat - lat) < 1e-7


def test_open_path_matches_brute_force():
    rng = np.random.default_rng(3)
    m = rng.uniform(100, 1000, size=(8, 8))
    np.fill_diagonal(m, 0)
    brute = min(seq_cost(m, [0, *p]) for p in itertools.permutations(range(1, 8)))
    sols = open_path_solutions(m, time_limit=0.3, seed=7)
    assert abs(sols["held_karp"]["cost"] - brute) < 1e-6
    assert all(s["cost"] >= brute - 1e-6 for s in sols.values())


def test_trips_split_on_long_breaks():
    d = pd.DataFrame({
        "courier_id": [1] * 5,
        "day": ["07-01"] * 5,
        "order_id": range(5),
        "delivery_time": ["07-01 09:00:00", "07-01 09:10:00", "07-01 09:35:00",
                          "07-01 11:00:00", "07-01 11:20:00"],
    })
    trip = argparse.Namespace(unit="trip", max_gap_min=30)
    parts = [len(p) for _, _, p in units(d, trip)]
    assert parts == [3, 2]
    day = argparse.Namespace(unit="day", max_gap_min=30)
    assert [len(p) for _, _, p in units(d, day)] == [5]
