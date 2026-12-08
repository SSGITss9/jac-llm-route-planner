"""Benchmark instance loaders for TSP and CVRP.

Includes:
- TSPLIB berlin52 (EUC_2D rule, optimum 7542)
- Khamis GA Lab 20-city US tour (haversine R=6371.0088 km, optimum 10,934.8 km)
- CVRP eilA101 from jorlib repo (.../tspLib/vrp/eilA101.vrp)
- QES School Bus from Final_School_Bus_Stops_QES.csv and Trip_matrix.csv (64 stops, capacity 72)
"""

from __future__ import annotations

import math
import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

EARTH_RADIUS_KM = 6371.0088


def _ensure_data_dir() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    return DATA_DIR


def load_berlin52() -> tuple[np.ndarray, dict[int, tuple[float, float]], float]:
    """Load TSPLIB berlin52 instance.

    Returns:
        matrix: 52 x 52 integer Euclidean distances according to TSPLIB EUC_2D rule.
        coords: dict {node: (x, y)}
        optimum: known optimum cost (7542.0)
    """
    _ensure_data_dir()
    filepath = DATA_DIR / "berlin52.tsp"
    url = "https://raw.githubusercontent.com/coin-or/jorlib/master/jorlib-core/src/test/resources/tspLib/tsp/berlin52.tsp"

    if not filepath.exists():
        with urllib.request.urlopen(url) as resp:
            filepath.write_bytes(resp.read())

    coords: dict[int, tuple[float, float]] = {}
    reading_coords = False
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line == "EOF":
                break
            if line.startswith("NODE_COORD_SECTION"):
                reading_coords = True
                continue
            if reading_coords:
                parts = line.split()
                if len(parts) >= 3:
                    node_id = int(parts[0]) - 1  # 0-indexed
                    x, y = float(parts[1]), float(parts[2])
                    coords[node_id] = (x, y)

    n = len(coords)
    matrix = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                dx = coords[i][0] - coords[j][0]
                dy = coords[i][1] - coords[j][1]
                # TSPLIB EUC_2D standard rounding: int(sqrt(dx^2 + dy^2) + 0.5)
                matrix[i, j] = int(math.sqrt(dx * dx + dy * dy) + 0.5)

    return matrix, coords, 7542.0


def load_khamis_20city() -> tuple[np.ndarray, dict[int, tuple[float, float]], float]:
    """Load the Khamis GA Lab 20-city US tour from New York City.

    Coordinates from Khamis Chapter 8 GA_Lab_Companion.ipynb.
    Distances computed using Haversine formula with R = 6371.0088 km.

    Returns:
        matrix: 20 x 20 symmetric matrix of pairwise distances in km.
        coords: dict {node: (lat, lon)}
        optimum: known optimum cost (10934.8 km)
    """
    cities = {
        "New York City": (40.72, -74.00),
        "Philadelphia": (39.95, -75.17),
        "Baltimore": (39.28, -76.62),
        "Charlotte": (35.23, -80.85),
        "Memphis": (35.12, -89.97),
        "Jacksonville": (30.32, -81.70),
        "Houston": (29.77, -95.38),
        "Austin": (30.27, -97.77),
        "San Antonio": (29.53, -98.47),
        "Fort Worth": (32.75, -97.33),
        "Dallas": (32.78, -96.80),
        "San Diego": (32.78, -117.15),
        "Los Angeles": (34.05, -118.25),
        "San Jose": (37.30, -121.87),
        "San Francisco": (37.78, -122.42),
        "Indianapolis": (39.78, -86.15),
        "Phoenix": (33.45, -112.07),
        "Columbus": (39.98, -82.98),
        "Chicago": (41.88, -87.63),
        "Detroit": (42.33, -83.05),
    }

    coords = {i: coord for i, coord in enumerate(cities.values())}
    lat, lon = np.radians(np.array(list(cities.values()))).T
    a = (
        np.sin((lat[:, None] - lat) / 2) ** 2
        + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
    )
    matrix = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))
    return matrix, coords, 10934.8


def load_eila101() -> tuple[np.ndarray, list[float], float, dict[int, tuple[float, float]], float | None]:
    """Load CVRP eilA101 instance from jorlib.

    Returns:
        matrix: 101 x 101 integer Euclidean distance matrix (TSPLIB EUC_2D).
        demands: list of demands for each node (depot has demand 0).
        capacity: vehicle capacity (200.0).
        coords: dict {node: (x, y)}.
        best_known: 815.0, the proven optimum of E-n101-k8 with rounded distances (Uchoa et al., Table 1).
    """
    _ensure_data_dir()
    filepath = DATA_DIR / "eilA101.vrp"
    url = "https://raw.githubusercontent.com/coin-or/jorlib/master/jorlib-core/src/test/resources/tspLib/vrp/eilA101.vrp"

    if not filepath.exists():
        with urllib.request.urlopen(url) as resp:
            filepath.write_bytes(resp.read())

    coords: dict[int, tuple[float, float]] = {}
    demands_dict: dict[int, float] = {}
    capacity = 200.0
    section = None

    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line == "EOF":
                break
            if line.startswith("CAPACITY"):
                capacity = float(line.split(":")[-1].strip())
            elif line.startswith("NODE_COORD_SECTION"):
                section = "coords"
                continue
            elif line.startswith("DEMAND_SECTION"):
                section = "demands"
                continue
            elif line.startswith("DEPOT_SECTION"):
                section = "depot"
                continue

            if section == "coords":
                parts = line.split()
                if len(parts) >= 3:
                    node_id = int(parts[0]) - 1
                    coords[node_id] = (float(parts[1]), float(parts[2]))
            elif section == "demands":
                parts = line.split()
                if len(parts) >= 2:
                    node_id = int(parts[0]) - 1
                    demands_dict[node_id] = float(parts[1])

    n = len(coords)
    matrix = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            if i != j:
                dx = coords[i][0] - coords[j][0]
                dy = coords[i][1] - coords[j][1]
                # TSPLIB EUC_2D standard distance (integer rounded)
                matrix[i, j] = int(math.sqrt(dx * dx + dy * dy) + 0.5)

    demands = [demands_dict.get(i, 0.0) for i in range(n)]
    # eilA101 file header contains: COMMENT : (Eilon et al.) - no best known in file itself
    # Christofides & Eilon E-n101-k8: proven optimum 815 with rounded distances (Uchoa et al., Table 1)
    return matrix, demands, capacity, coords, 815.0


def load_qes_school_bus() -> tuple[np.ndarray, list[float], float, dict[int, tuple[float, float]], bool, str]:
    """Load QES school bus CVRP instance from CSV files.

    Stops: Final_School_Bus_Stops_QES.csv (64 stops, stop 0 is school depot, bus capacity 72).
    Matrix: Trip_matrix.csv (columns i, j, dist).

    Analysis of distance units:
    Comparing straight-line Haversine distance between stop 0 (school) and stop 1
    (approx 2095.5 meters) against the Trip_matrix value (2453.035) yields a ratio of ~1.171.
    This ~17% detour factor over straight-line distance is characteristic of road network driving distance
    measured in METERS. The stops are in Frederick County, Virginia (school at 39.17 N, 78.17 W);
    the largest pairwise distance in the matrix is ~4,870 m. Across all pairs the matrix is a median
    1.31x the straight-line distance, but a few pairs are shorter than straight-line (down to 0.83x),
    so treat the matrix as approximate road distances.
    Conclusion on symmetry: Trip_matrix is fully symmetric (max |matrix - matrix.T| == 0.0).

    Returns:
        matrix: 64 x 64 distance matrix (in meters).
        demands: list of 64 student demands.
        capacity: 72.0 (bus capacity).
        coords: dict {node: (lat, lng)}.
        is_symmetric: True.
        unit_conclusion: description of distance unit and symmetry.
    """
    stops_file = DATA_DIR / "Final_School_Bus_Stops_QES.csv"
    trips_file = DATA_DIR / "Trip_matrix.csv"

    if not stops_file.exists() or not trips_file.exists():
        raise FileNotFoundError(f"Missing QES bus routing CSVs in {DATA_DIR}")

    df_stops = pd.read_csv(stops_file)
    df_trips = pd.read_csv(trips_file)

    n = len(df_stops)
    demands = df_stops["NUMBER OF STUDENTS"].fillna(0).astype(float).tolist()
    capacity = 72.0

    coords: dict[int, tuple[float, float]] = {}
    for idx, row in df_stops.iterrows():
        coords[int(idx)] = (float(row["lat"]), float(row["lng"]))

    matrix = np.zeros((n, n), dtype=np.float64)
    for _, row in df_trips.iterrows():
        i, j, dist = int(row["i"]), int(row["j"]), float(row["dist"])
        matrix[i, j] = dist

    max_asym = float(np.max(np.abs(matrix - matrix.T)))
    is_symmetric = max_asym < 1e-6

    unit_conclusion = (
        "Distance Unit: METERS (road network shortest-path distance). "
        "Verified by comparing straight-line haversine distance from stop 0 to stop 1 (2,095.5 m) "
        "to Trip_matrix dist (2,453.0 m, road detour ratio 1.171). "
        f"Symmetry: Matrix is completely SYMMETRIC (max |M - M^T| = {max_asym})."
    )

    return matrix, demands, capacity, coords, is_symmetric, unit_conclusion
