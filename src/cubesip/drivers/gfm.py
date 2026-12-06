"""GFM driver: Copernicus Global Flood Monitoring, read from EODC's public STAC catalogue.

The Global Flood Monitoring (GFM) service of the Copernicus Emergency Management Service maps
floods worldwide from every Sentinel-1 IW GRD acquisition, in near real time and back to 2015.
EODC publishes the outputs as the STAC collection ``GFM`` at https://stac.eodc.eu/api/v1: one
item per Sentinel-1 scene and Equi7Grid tile (300 x 300 km at 20 m), each with one
cloud-optimised GeoTIFF per layer on ``data.eodc.eu``. No account is needed; only the pixels
over the geohash are read, with HTTP range requests.

- dataset: ``GFM``.
- variables: the item asset keys (uint8, 255 is nodata, i.e. not observed in that pass):

  - ``ensemble_flood_extent``, ``ensemble_water_extent``: observed flood / water extent of the
    ensemble of the three algorithms (0 no, 1 yes);
  - ``ensemble_likelihood``: likelihood of the ensemble classification;
  - ``exclusion_mask``: 1 where floods cannot be detected (radar shadow, steep slopes, urban
    areas...): there a 0 in the flood extent means "unknown", not "dry";
  - ``advisory_flags``: conditions that make the result less reliable (0: none);
  - ``dlr_*``, ``list_*``, ``tuw_*`` ``flood_extent`` / ``likelihood``: the three algorithms'
    own outputs;
  - ``reference_water_mask``: normal water (Sentinel-1 reference period 2017-2021). It does not
    change with time, so it is written without a time dimension.

- time: the days to search. Each time step is one Sentinel-1 pass over the cell (the scenes
  of one pass, about 25 s apart, are merged), stamped with its first acquisition time (UTC).
  Passes that have no valid pixel in the cell (the scene footprint only touches the tile) are
  dropped. A request for ``reference_water_mask`` alone takes ``time: null``.
- options: none.
- grid: the native Equi7Grid of the continent (an azimuthal equidistant projection, e.g.
  ``EU020M``), 20 m pixels aligned with the tiles. When a cell lies on the border of two
  continental grids, the grid whose tiles cover most of it is used and the other one is
  dropped (``check`` says so).

Pixel values are kept as published; the meaning of the likelihood, advisory-flag and
reference-water codes is in the GFM product documentation (https://extwiki.eodc.eu/en/GFM).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import xarray as xr

from cubesip import spatial
from cubesip.drivers._raster import (
    GDAL_HTTP_ENV,
    MAX_IN_MEMORY_BYTES,
    grid_coords,
    read_parallel,
    vsicurl,
)
from cubesip.drivers.base import (
    DatasetInfo,
    DatasetNotFoundError,
    Driver,
    EmptyResultError,
    SizeEstimate,
)
from cubesip.geohash import BBox
from cubesip.output import provenance_attrs, write_netcdf
from cubesip.request import Request, TimeRange

log = logging.getLogger(__name__)

STAC_API = "https://stac.eodc.eu/api/v1"
COLLECTION = "GFM"
TIMEOUT_S = 120
PAGE_LIMIT = 200
MAX_PAGES = 50  # 10000 items: decades of passes over one cell
RESOLUTION = 20.0
NODATA = 255
# The scenes of one Sentinel-1 pass follow each other about 25 s apart; two passes over the
# same place are hours apart.
PASS_GAP_S = 300
GDAL_ENV = {**GDAL_HTTP_ENV, "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif"}

LAYERS = {
    "ensemble_flood_extent": "observed flood extent (ensemble)",
    "ensemble_water_extent": "observed water extent (ensemble)",
    "ensemble_likelihood": "flood likelihood (ensemble)",
    "exclusion_mask": "exclusion mask (ensemble): floods cannot be detected where 1",
    "advisory_flags": "advisory flags",
    "dlr_flood_extent": "observed flood extent (DLR algorithm)",
    "dlr_likelihood": "flood likelihood (DLR algorithm)",
    "list_flood_extent": "observed flood extent (LIST algorithm)",
    "list_likelihood": "flood likelihood (LIST algorithm)",
    "tuw_flood_extent": "observed flood extent (TUW algorithm)",
    "tuw_likelihood": "flood likelihood (TUW algorithm)",
    "reference_water_mask": "reference water mask (Sentinel-1, 2017-2021)",
}
STATIC = frozenset({"reference_water_mask"})
VARIABLES = tuple(LAYERS)
BINARY = frozenset(
    {
        "ensemble_flood_extent",
        "ensemble_water_extent",
        "exclusion_mask",
        "dlr_flood_extent",
        "list_flood_extent",
        "tuw_flood_extent",
    }
)


@dataclass(frozen=True)
class Item:
    """One GFM STAC item: a Sentinel-1 scene on one Equi7Grid tile."""

    id: str
    time: pd.Timestamp  # acquisition time, UTC without time zone
    tile: str  # e.g. EU020M_E045N021T3
    bounds: tuple[float, float, float, float]  # west, south, east, north in the tile's CRS
    crs: str  # WKT
    assets: dict[str, str] = field(hash=False, compare=False)

    @property
    def subgrid(self) -> str:
        """The continental Equi7 grid, e.g. EU020M."""
        return self.tile.split("_")[0]

    def overlap(self, bounds: tuple[float, float, float, float]) -> float:
        """Area (m²) the tile shares with the bounds (west, south, east, north)."""
        width = min(self.bounds[2], bounds[2]) - max(self.bounds[0], bounds[0])
        height = min(self.bounds[3], bounds[3]) - max(self.bounds[1], bounds[1])
        return max(width, 0.0) * max(height, 0.0)


@dataclass(frozen=True)
class Grid:
    """The output grid: pixel edges in the Equi7 subgrid's metres, and its CRS."""

    west: float
    south: float
    east: float
    north: float
    crs: str
    resolution: float = RESOLUTION

    @property
    def bounds(self) -> tuple[float, float, float, float]:
        """(west, south, east, north)."""
        return self.west, self.south, self.east, self.north

    @property
    def width(self) -> int:
        """Number of columns."""
        return round((self.east - self.west) / self.resolution)

    @property
    def height(self) -> int:
        """Number of rows."""
        return round((self.north - self.south) / self.resolution)


@dataclass
class Selection:
    """The items over a cell, on the continental grid chosen for it."""

    subgrid: str
    grid: Grid
    items: list[Item]
    dropped_subgrids: list[str]

    @property
    def tiles(self) -> list[Item]:
        """One item per Equi7 tile (the latest), for layers that do not change with time."""
        latest: dict[str, Item] = {}
        for item in self.items:
            if item.tile not in latest or item.time > latest[item.tile].time:
                latest[item.tile] = item
        return [latest[t] for t in sorted(latest)]


class GfmDriver(Driver):
    name = "gfm"
    max_request_bytes = MAX_IN_MEMORY_BYTES

    def __init__(self, config) -> None:
        """Set up the driver with an empty memory of item searches already made."""
        super().__init__(config)
        self._selections: dict[tuple[str, TimeRange | None], Selection] = {}

    @property
    def backend_url(self) -> str:
        """The GFM collection in EODC's STAC catalogue."""
        return f"{STAC_API}/collections/{COLLECTION}"

    def dataset_key(self, dataset: str) -> str:
        """The dataset name in upper case without spaces."""
        return dataset.strip().upper()

    def validate(self, request: Request) -> None:
        """Refuse an unknown dataset or variable, and a time range that does not fit the
        variables: time-varying layers need one, the reference water mask alone takes none.
        """
        super().validate(request)
        if self.dataset_key(request.dataset) != COLLECTION:
            raise ValueError(f"the gfm driver has one dataset, 'GFM'; got {request.dataset!r}")
        unknown = [v for v in request.variables if v not in LAYERS]
        if unknown:
            raise ValueError(f"unknown GFM layers {unknown}; available: {list(VARIABLES)}")
        if dynamic_variables(request.variables):
            if request.time is None:
                raise ValueError(
                    "GFM flood layers change with every Sentinel-1 pass: give a time range"
                )
        else:
            self.require_static(request, "the GFM reference water mask does not change")

    # -- search -----------------------------------------------------------------------

    def selection(self, request: Request) -> Selection:
        """The items over the request's cell and period, on the continental grid chosen for
        it (searched once per driver). Raises EmptyResultError when there are none.
        """
        key = (request.geohash, request.time)
        if key not in self._selections:
            box = request.bbox
            if request.time is None:
                items = self._items_covering(box)
            else:
                items = [i for f in search(box, request.time) if (i := parse_item(f)) is not None]
            self._selections[key] = select_subgrid(items, box, request.geohash)
        return self._selections[key]

    def _items_covering(self, box: BBox) -> list[Item]:
        """Recent items, page by page, until their tiles cover the whole cell (for the
        reference water mask, which is the same in every item of a tile).
        """
        items: list[Item] = []
        for page in search_pages(box, None):
            items += [i for f in page if (i := parse_item(f)) is not None]
            try:
                selection = select_subgrid(items, box, "")
            except EmptyResultError:
                continue
            grid = selection.grid
            covered = sum(t.overlap(grid.bounds) for t in selection.tiles)
            if covered >= (grid.east - grid.west) * (grid.north - grid.south) * 0.999:
                break
        return items

    # -- check ------------------------------------------------------------------------

    def describe(self, request: Request) -> DatasetInfo:
        """List the layers, and search the items to report the grid and the number of passes."""
        info = DatasetInfo(
            dataset=self.dataset_key(request.dataset),
            available_variables=list(VARIABLES),
            missing_variables=[v for v in request.variables if v not in LAYERS],
        )
        if info.missing_variables:
            return info
        try:
            selection = self.selection(request)
        except requests.HTTPError as exc:
            raise DatasetNotFoundError(f"GFM STAC search failed: {exc}") from exc
        info.crs = crs_label(selection.grid.crs)
        if dynamic_variables(request.variables):
            n = len(group_passes(selection.items))
            info.notes.append(
                f"{n} Sentinel-1 pass(es) touch the cell; those without valid pixels in it "
                "are dropped"
            )
        if selection.dropped_subgrids:
            info.notes.append(
                f"the cell also touches the Equi7 grid(s) {selection.dropped_subgrids}; only "
                f"{selection.subgrid} is read, so part of the cell may stay nodata"
            )
        return info

    def estimate_size(self, request: Request) -> SizeEstimate:
        """Upper bound: pixels times layers times passes, one byte per value."""
        selection = self.selection(request)
        grid = selection.grid
        pixels = grid.width * grid.height
        dynamic = dynamic_variables(request.variables)
        n_static = len(request.variables) - len(dynamic)
        n_passes = len(group_passes(selection.items)) if dynamic else 0
        return SizeEstimate(
            nbytes=pixels * (len(dynamic) * n_passes + n_static),
            method="estimate",
            detail=(
                f"{grid.width}x{grid.height} px at 20 m, {len(request.variables)} layer(s), "
                f"at most {n_passes} pass(es), uint8"
            ),
        )

    # -- fetch ------------------------------------------------------------------------

    def fetch(self, request: Request, out_path: Path) -> Path:
        """Read the cell's window of every item, merge the scenes of each pass, drop passes
        without valid pixels and save the result as NetCDF.
        """
        selection = self.selection(request)
        grid = selection.grid
        dynamic = dynamic_variables(request.variables)
        static = [v for v in request.variables if v in STATIC]
        used: list[str] = []
        times: list[pd.Timestamp] = []
        stacks: dict[str, list[np.ndarray]] = {v: [] for v in dynamic}
        if dynamic:
            passes = group_passes(selection.items)
            items = [item for group in passes for item in group]
            log.info(
                "GFM %s: reading %d item(s) in %d pass(es) for %s",
                selection.subgrid,
                len(items),
                len(passes),
                request.geohash,
            )
            blocks = dict(read_parallel(lambda i: (i.id, read_item(i, grid, dynamic)), items))
            for group in passes:
                merged = {v: np.full((grid.height, grid.width), NODATA, "uint8") for v in dynamic}
                for item in group:
                    for v, (window, block) in (blocks[item.id] or {}).items():
                        target = merged[v][window]
                        empty = target == NODATA
                        target[empty] = block[empty]
                    if blocks[item.id]:
                        used.append(item.id)
                if any((m != NODATA).any() for m in merged.values()):
                    times.append(group[0].time)
                    for v in dynamic:
                        stacks[v].append(merged[v])
            if not times:
                raise EmptyResultError(
                    f"no GFM pass has valid pixels at {request.geohash} in the period"
                )
        statics: dict[str, np.ndarray] = {}
        for v in static:
            out = np.full((grid.height, grid.width), NODATA, "uint8")
            for item in selection.tiles:
                window, block = read_window(item.assets[v], item, grid)
                if block is not None:
                    target = out[window]
                    empty = target == NODATA
                    target[empty] = block[empty]
            statics[v] = out
        ds = flood_dataset(stacks, statics, times, grid, selection.subgrid)
        attrs = provenance_attrs(request, self.dataset_key(request.dataset), self.backend_url)
        if used:
            attrs["source_items"] = "\n".join(sorted(set(used)))
        attrs["license"] = (
            "Copernicus Emergency Management Service, Global Flood Monitoring "
            "(https://global-flood.emergency.copernicus.eu/terms-of-service/)"
        )
        return write_netcdf(ds, out_path, attrs)


# -- helpers ------------------------------------------------------------------------------


def crs_label(wkt: str) -> str:
    """The EPSG code of an Equi7 grid (e.g. EPSG:27704 for Europe) when pyproj knows it, else
    the WKT.
    """
    from pyproj import CRS

    epsg = CRS.from_wkt(wkt).to_epsg()
    return f"EPSG:{epsg}" if epsg else wkt


def dynamic_variables(variables) -> list[str]:
    """The requested layers that change with every pass, in request order."""
    return [v for v in variables if v not in STATIC]


def search_pages(box: BBox, time: TimeRange | None):
    """Yield the features of the GFM item search over the box (and period), page by page,
    newest first.
    """
    params: dict[str, Any] | None = {
        "collections": COLLECTION,
        "bbox": ",".join(f"{v:.6f}" for v in box),
        "limit": PAGE_LIMIT,
    }
    if time is not None:
        params["datetime"] = f"{time.start}T00:00:00Z/{time.end}T23:59:59Z"
    url = f"{STAC_API}/search"
    for _ in range(MAX_PAGES):
        response = requests.get(url, params=params, timeout=TIMEOUT_S)
        response.raise_for_status()
        page = response.json()
        yield page.get("features", [])
        nxt = next((link for link in page.get("links", []) if link.get("rel") == "next"), None)
        if nxt is None:
            return
        url, params = nxt["href"], None
    log.warning("GFM search stopped after %d pages", MAX_PAGES)


def search(box: BBox, time: TimeRange | None) -> list[dict]:
    """All features of the GFM item search over the box and period."""
    return [f for page in search_pages(box, time) for f in page]


def parse_item(feature: dict) -> Item | None:
    """An Item from a STAC feature, or None when it lacks the projection fields."""
    props = feature.get("properties") or {}
    try:
        bbox = props["proj:bbox"]
        crs = props["proj:wkt2"]
        tile = props["Equi7Tile"]
        when = pd.Timestamp(props["datetime"]).tz_convert(None)
    except (KeyError, TypeError, ValueError):
        return None
    assets = {k: a["href"] for k, a in (feature.get("assets") or {}).items() if k in LAYERS}
    return Item(feature["id"], when, tile, tuple(float(v) for v in bbox), crs, assets)


def select_subgrid(items: list[Item], box: BBox, geohash: str) -> Selection:
    """Keep the items whose tile really overlaps the cell, on the continental grid that
    covers most of it. (A search by lon/lat box also returns tiles of other continents whose
    footprint, drawn in lon/lat, wraps around the antimeridian.)
    """
    by_subgrid: dict[str, list[Item]] = {}
    for item in items:
        by_subgrid.setdefault(item.subgrid, []).append(item)
    scored = []
    for name, group in by_subgrid.items():
        grid = output_grid(box, group[0].crs)
        kept = [i for i in group if i.overlap(grid.bounds) > 0]
        if kept:
            tiles = {i.tile: i for i in kept}
            scored.append((sum(t.overlap(grid.bounds) for t in tiles.values()), name, grid, kept))
    if not scored:
        where = f" at {geohash}" if geohash else ""
        raise EmptyResultError(f"no GFM items{where} in the period")
    scored.sort(key=lambda s: (-s[0], s[1]))
    _, name, grid, kept = scored[0]
    kept.sort(key=lambda i: (i.time, i.id))
    return Selection(name, grid, kept, [s[1] for s in scored[1:]])


def output_grid(box: BBox, crs: str) -> Grid:
    """The 20 m grid of the Equi7 subgrid that covers the geohash box (edges snapped outwards,
    so pixels line up with the tiles, whose edges are on whole 100 km).
    """
    native = spatial.to_native_bounds(box, crs)
    res = RESOLUTION
    return Grid(
        west=math.floor(round(native.west / res, 6)) * res,
        south=math.floor(round(native.south / res, 6)) * res,
        east=math.ceil(round(native.east / res, 6)) * res,
        north=math.ceil(round(native.north / res, 6)) * res,
        crs=crs,
    )


def group_passes(items: list[Item]) -> list[list[Item]]:
    """Group the items (sorted by time) into Sentinel-1 passes: a new pass starts after a gap
    of more than PASS_GAP_S seconds.
    """
    passes: list[list[Item]] = []
    for item in sorted(items, key=lambda i: (i.time, i.id)):
        if passes and (item.time - passes[-1][-1].time).total_seconds() <= PASS_GAP_S:
            passes[-1].append(item)
        else:
            passes.append([item])
    return passes


def tile_window(item: Item, grid: Grid):
    """Where a tile overlaps the grid: the (rows, cols) slices on the output and the
    rasterio Window inside the tile; None when they do not overlap.
    """
    from rasterio.windows import Window

    west, south = max(grid.west, item.bounds[0]), max(grid.south, item.bounds[1])
    east, north = min(grid.east, item.bounds[2]), min(grid.north, item.bounds[3])
    if east <= west or north <= south:
        return None
    res = grid.resolution
    rows = slice(round((grid.north - north) / res), round((grid.north - south) / res))
    cols = slice(round((west - grid.west) / res), round((east - grid.west) / res))
    window = Window(
        round((west - item.bounds[0]) / res),
        round((item.bounds[3] - north) / res),
        cols.stop - cols.start,
        rows.stop - rows.start,
    )
    return (rows, cols), window


def read_window(href: str, item: Item, grid: Grid):
    """Read the part of one layer of a tile that falls on the grid. Returns ((rows, cols),
    array), or (None, None) when the tile does not overlap the grid.
    """
    import rasterio

    placed = tile_window(item, grid)
    if placed is None:
        return None, None
    slices, window = placed
    with rasterio.Env(**GDAL_ENV), rasterio.open(vsicurl(href)) as src:
        return slices, src.read(1, window=window)


def read_item(item: Item, grid: Grid, variables: list[str]):
    """Read the requested layers of one item over the grid: {variable: (slices, array)}, or
    None when the first layer has no valid pixel there (the scene does not cover the cell),
    so its other layers are not read.
    """
    first, *rest = variables
    slices, block = read_window(item.assets[first], item, grid)
    if block is None or not (block != NODATA).any():
        return None
    out = {first: (slices, block)}
    for v in rest:
        out[v] = read_window(item.assets[v], item, grid)
    return out


def flood_dataset(
    stacks: dict[str, list[np.ndarray]],
    statics: dict[str, np.ndarray],
    times: list[pd.Timestamp],
    grid: Grid,
    subgrid: str,
) -> xr.Dataset:
    """Wrap the layers (time, y, x for passes; y, x for the reference water mask) into a
    dataset with pixel-centre coordinates and the CRS recorded.
    """
    res = grid.resolution
    x = grid.west + res * (np.arange(grid.width) + 0.5)
    y = grid.north - res * (np.arange(grid.height) + 0.5)

    def attrs(name: str) -> dict[str, Any]:
        out: dict[str, Any] = {
            "long_name": LAYERS[name],
            "grid_mapping": "spatial_ref",
            # Not a _FillValue: that would turn the layers into floats when read back.
            "gfm_nodata": NODATA,
            "comment": f"{NODATA} is nodata (not observed)",
        }
        if name in BINARY:
            out["flag_values"] = np.array([0, 1], dtype="uint8")
            out["flag_meanings"] = "no yes"
        return out

    data_vars: dict[str, Any] = {
        v: (("time", "y", "x"), np.stack(arrays), attrs(v)) for v, arrays in stacks.items()
    }
    data_vars |= {v: (("y", "x"), array, attrs(v)) for v, array in statics.items()}
    coords = grid_coords(x, y, grid.crs)
    if stacks:
        coords["time"] = (
            "time",
            pd.DatetimeIndex(times).values,
            {"long_name": "Sentinel-1 acquisition time (UTC), first scene of the pass"},
        )
    ds = xr.Dataset(data_vars, coords=coords)
    ds.attrs["gfm_equi7_grid"] = subgrid
    return ds
