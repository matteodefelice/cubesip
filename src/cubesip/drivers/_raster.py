"""Shared helpers for raster drivers (remote GeoTIFF reading and CF grid coordinates)."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

import numpy as np
from pyproj import CRS

T = TypeVar("T")
R = TypeVar("R")

# Warn above this size when a driver holds the whole cube in memory before writing.
MAX_IN_MEMORY_BYTES = 2_000_000_000
READ_WORKERS = 4

GDAL_HTTP_ENV: dict[str, str] = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "2",
}


def vsicurl(path: str) -> str:
    """Wrap an http(s) URL in GDAL's ``/vsicurl/``; leave local paths unchanged."""
    return f"/vsicurl/{path}" if "://" in path else path


def read_parallel(
    func: Callable[[T], R], items: Sequence[T], workers: int = READ_WORKERS
) -> Iterator[R]:
    """Run ``func`` on each item in a thread pool (up to ``workers`` threads), in order."""
    if not items:
        return
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        yield from pool.map(func, items)


def grid_coords(x: np.ndarray, y: np.ndarray, crs: str) -> dict[str, Any]:
    """Build CF-compliant spatial coordinates (``lat``/``lon`` or ``y``/``x``) and
    ``spatial_ref`` for a dataset.
    """
    crs_obj = CRS.from_user_input(crs)
    spatial_ref = ((), 0, {**crs_obj.to_cf(), "spatial_ref": crs_obj.to_wkt()})
    if crs_obj.is_geographic:
        return {
            "lat": ("lat", y, {"standard_name": "latitude", "units": "degrees_north"}),
            "lon": ("lon", x, {"standard_name": "longitude", "units": "degrees_east"}),
            "spatial_ref": spatial_ref,
        }
    return {
        "y": ("y", y, {"standard_name": "projection_y_coordinate", "units": "m"}),
        "x": ("x", x, {"standard_name": "projection_x_coordinate", "units": "m"}),
        "spatial_ref": spatial_ref,
    }
