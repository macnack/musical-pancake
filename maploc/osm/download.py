# Copyright (c) Meta Platforms, Inc. and affiliates.
# Modification: extended OSM download functions
# to support fetching historical OpenStreetMap data
# by adding a date parameter to the Overpass API query.
# Updated code for urllib3 PoolManager usage.

import json
from http.client import responses
from pathlib import Path
from typing import Any, Dict, Optional
from unittest import result

import urllib3

from .. import logger
from ..utils.geo import BoundaryBox

OSM_URL = "https://api.openstreetmap.org/api/0.6/map.json"

_http = urllib3.PoolManager()

def get_osm(
    boundary_box: BoundaryBox,
    cache_path: Optional[Path] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    if not overwrite and cache_path is not None and cache_path.is_file():
        return json.loads(cache_path.read_text())

    (bottom, left), (top, right) = boundary_box.min_, boundary_box.max_
    query = {"bbox": f"{left},{bottom},{right},{top}"}

    logger.info("Calling the OpenStreetMap API...")
    result = _http.request("GET", OSM_URL, fields=query, timeout=10.0)
    if result.status != 200:
        error = result.info()["error"]
        raise ValueError(f"{result.status} {responses[result.status]}: {error}")

    if cache_path is not None:
        cache_path.write_bytes(result.data)
    return json.loads(result.data.decode("utf-8"))

OVERPASS_URL = "https://overpass-api.de/api/interpreter"


def get_osm_at_date(
    boundary_box,                 # your BoundaryBox
    date_iso: str,
    cache_path: Optional[Path] = None,
    overwrite: bool = False,
)  -> Dict[str, Any]:
    if not overwrite and cache_path is not None and cache_path.is_file():
        return json.loads(cache_path.read_text())

    (bottom, left), (top, right) = boundary_box.min_, boundary_box.max_

    overpass_ql = f"""
    [out:json][timeout:180][date:"{date_iso}"];
    (
      node({bottom},{left},{top},{right});
      way({bottom},{left},{top},{right});
      relation({bottom},{left},{top},{right});
    );
    out meta;
    >;
    out meta qt;
    """.strip()

    r = _http.request(
        "POST",
        OVERPASS_URL,
        fields={"data": overpass_ql},
        headers={"User-Agent": "research (maciej.krupka@put.poznan.pl)"},
        timeout=urllib3.Timeout(connect=10.0, read=180.0),
    )
    if r.status != 200:
        raise ValueError(f"{r.status}: {r.data[:200]!r}")

    if cache_path is not None:
        cache_path.write_bytes(r.data)
    return json.loads(r.data.decode("utf-8"))