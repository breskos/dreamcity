"""Loading the location data set."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data" / "locations.csv"


@dataclass
class Locations:
    names: list[str]
    coords: np.ndarray  # shape (n, 2), columns: lat, lng


def load_locations(path: Path = DEFAULT_DATA) -> Locations:
    """Read the CSV (id, name, lat, lng, slug) and drop rows without coordinates."""
    names: list[str] = []
    coords: list[tuple[float, float]] = []
    with open(path, newline="", encoding="utf-8") as f:
        for _id, name, lat, lng, _slug in csv.reader(f):
            lat_f, lng_f = float(lat), float(lng)
            if lat_f == 0.0 or lng_f == 0.0:
                continue
            names.append(name)
            coords.append((lat_f, lng_f))
    return Locations(names=names, coords=np.array(coords))
