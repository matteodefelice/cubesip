"""GFW driver: raster layers of Global Forest Watch, read window by window from the 10 x 10
degree GeoTIFF tiles behind the GFW Data API (https://data-api.globalforestwatch.org).

The Data API publishes each dataset version as "raster tile sets": one set of GeoTIFF tiles
per *pixel meaning* (what a pixel value stands for, e.g. ``year`` of tree cover loss,
``percent`` tree cover density, ``date_conf`` of the integrated deforestation alerts) and per
*grid* (``10/40000`` is 10 x 10 degree tiles of 40000 x 40000 pixels, about 30 m;
``10/100000`` about 10 m). Listing datasets, versions and tiles needs no account; downloading
tiles needs a free GFW API key (``gfw.api_key`` in the config, or ``$GFW_API_KEY``). The
download endpoint answers with a signed S3 URL, from which only the pixels over the geohash
are read with HTTP range requests.

- dataset: a Data API dataset id, optionally with a version, e.g. ``umd_tree_cover_loss``
  (the latest version) or ``umd_tree_cover_loss/v1.12``. ``latest`` is resolved to the
  concrete version before the cache is looked up, so a new release is downloaded again
  instead of being mixed with the old one.
- variables: pixel meanings of the version's raster tile sets, e.g. ``year``,
  ``intensity__tcd30_2000`` (loss year / loss where tree cover density was at least 30%),
  ``percent``, ``date_conf``. ``cubesip.check`` lists those available.
- time: ``null``. GFW layers are static maps; dates (loss year, alert date) are pixel
  values, not a time dimension.
- options: ``grid`` (e.g. ``"10/100000"``; default ``10/40000`` when it has every requested
  variable, else the finest grid that has them all) and ``decode`` (default true: values
  listed in the layer's value table as numbers are replaced by those numbers, e.g. loss year
  1..25 becomes 2001..2025).
- output: lat/lon (EPSG:4326) on the layer's own pixel grid, in the layer's data type, with
  the layer's nodata value where there is no data or no tile (sea).

Integrated alerts (``date_conf``) pack the alert date and its confidence into one number;
:func:`decode_date_conf` splits them.
"""

from __future__ import annotations

import csv
import logging
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import requests
import xarray as xr
from pyproj import CRS

from cubesip.drivers.base import (
    DatasetInfo,
    DatasetNotFoundError,
    Driver,
    EmptyResultError,
    SizeEstimate,
)
from cubesip.geohash import BBox
from cubesip.output import provenance_attrs, write_netcdf
from cubesip.request import Request

log = logging.getLogger(__name__)

API_URL = "https://data-api.globalforestwatch.org"
API_KEY_ENV = "GFW_API_KEY"
CRS_LATLON = "EPSG:4326"
TIMEOUT_S = 120
# The whole cube is held in memory before writing; warn above this estimate.
MAX_REQUEST_BYTES = 2_000_000_000
READ_WORKERS = 4
DEFAULT_GRID = "10/40000"
GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    # Signed S3 URLs are valid for GET only: a HEAD request would be refused.
    "CPL_VSIL_CURL_USE_HEAD": "NO",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "2",
}
# A raster tile set's URI: .../raster/epsg-4326/<grid>/<pixel meaning>/geotiff/{tile_id}.tif
_TILE_SET_URI = re.compile(r"/raster/epsg-4326/(\d+/\d+)/([^/]+)/geotiff/\{tile_id\}\.tif$")
_GRID = re.compile(r"^(\d+)/(\d+)$")
# Integrated alerts: date_conf = 10000 * confidence + days since this day.
ALERT_EPOCH = "2014-12-31"
ALERT_CONFIDENCE = {2: "low", 3: "high", 4: "highest"}


@dataclass(frozen=True)
class TileSet:
    """One raster tile set of a dataset version: a pixel meaning on a grid."""

    pixel_meaning: str
    grid: str
    asset_id: str

    @property
    def resolution(self) -> float:
        """Pixel size in degrees."""
        return grid_resolution(self.grid)


@dataclass(frozen=True)
class Tile:
    """One GeoTIFF tile: its edges in degrees and its id (e.g. ``50N_000E``)."""

    west: float
    south: float
    east: float
    north: float
    tile_id: str


@dataclass
class Layer:
    """What is needed to read one variable: its tile set, its tiles, data type and nodata, and
    the value table used to decode it (empty when there is none or it is not numeric).
    """

    tile_set: TileSet
    tiles: list[Tile]
    dtype: str
    nodata: float | None
    unit: str | None = None
    description: str | None = None
    values: dict[int, float] = field(default_factory=dict)


@dataclass(frozen=True)
class Grid:
    """The output grid, as pixel indices on the global grid of the layer: columns from -180,
    rows from +90, ``res`` degrees per pixel.
    """

    col0: int
    col1: int
    row0: int
    row1: int
    res: float

    @property
    def width(self) -> int:
        """Number of columns."""
        return self.col1 - self.col0

    @property
    def height(self) -> int:
        """Number of rows."""
        return self.row1 - self.row0


class GfwDriver(Driver):
    name = "gfw"
    supported_options = frozenset({"grid", "decode"})

    def __init__(self, config) -> None:
        """Set up the driver with empty memories of resolved versions, tile sets and tiles."""
        super().__init__(config)
        self._versions: dict[str, str] = {}
        self._tile_sets: dict[str, list[TileSet]] = {}
        self._layers: dict[tuple[str, str, str], Layer] = {}

    # -- settings -----------------------------------------------------------------------

    @property
    def backend_url(self) -> str:
        """The GFW Data API."""
        return API_URL

    @property
    def max_request_bytes(self) -> int | None:
        """Size above which the check warns, since the whole cube is held in memory."""
        return MAX_REQUEST_BYTES

    def api_key(self) -> str:
        """The GFW API key from the config (``gfw.api_key``) or ``$GFW_API_KEY``. Raises
        PermissionError when neither is set.
        """
        section = getattr(self.config, "gfw", None)
        if section is not None and section.api_key is not None:
            return section.api_key.get_secret_value()
        if os.environ.get(API_KEY_ENV):
            return os.environ[API_KEY_ENV]
        raise PermissionError(
            "downloading GFW tiles needs a GFW API key: set gfw.api_key in cubesip.yaml or "
            f"${API_KEY_ENV} (see docs/drivers.md, 'Global Forest Watch', to get one)"
        )

    def index_dir(self) -> Path:
        """Folder where the tile lists are kept."""
        return Path(self.config.data_dir) / "_index"

    # -- dataset and version ----------------------------------------------------------

    def dataset_key(self, dataset: str) -> str:
        """``<dataset>/<version>``, with ``latest`` (or no version) resolved to the concrete
        version, so that files of two releases are never mixed in the cache.
        """
        name, version = split_dataset(dataset)
        if version == "latest":
            if name not in self._versions:
                data = api_get(f"/dataset/{name}/latest")
                self._versions[name] = data["version"]
            version = self._versions[name]
        return f"{name}/{version}"

    def validate(self, request: Request) -> None:
        """Refuse requests this driver cannot serve: a malformed dataset id, a time range,
        or malformed options.
        """
        super().validate(request)
        split_dataset(request.dataset)
        if request.time is not None:
            raise ValueError(
                "GFW layers are static maps (dates such as the loss year are pixel values): "
                "use time=null in the request"
            )
        grid = request.options.get("grid")
        if grid is not None:
            grid_resolution(grid)
        if not isinstance(request.options.get("decode", True), bool):
            raise ValueError("options.decode must be true or false")

    def tile_sets(self, dataset_key: str) -> list[TileSet]:
        """The raster tile sets of a dataset version (lat/lon grids only). Raises
        DatasetNotFoundError when the version has none.
        """
        if dataset_key not in self._tile_sets:
            name, version = split_dataset(dataset_key)
            data = api_get(f"/dataset/{name}/{version}")
            sets = []
            for asset_type, uri, asset_id in data.get("assets", []):
                match = _TILE_SET_URI.search(uri)
                if asset_type == "Raster tile set" and match:
                    sets.append(TileSet(match[2], match[1], asset_id))
            if not sets:
                raise DatasetNotFoundError(
                    f"GFW dataset {dataset_key} has no raster tile sets (it may be a vector "
                    "or tabular dataset, which this driver does not read)"
                )
            self._tile_sets[dataset_key] = sets
        return self._tile_sets[dataset_key]

    def pixel_meanings(self, dataset_key: str) -> list[str]:
        """The variables a dataset version offers."""
        return sorted({s.pixel_meaning for s in self.tile_sets(dataset_key)})

    def choose_grid(self, request: Request) -> str:
        """The grid to read: options.grid; else 10/40000 (GFW's native 30 m Landsat grid) when
        it has every requested variable; else the finest grid that has them all. 30 m layers
        are also published on 10/100000 (10 m), resampled to match the 10 m alerts, which
        would only make the file 6 times larger. Raises ValueError when no grid has them all.
        """
        key = self.dataset_key(request.dataset)
        sets = self.tile_sets(key)
        wanted = set(request.variables)
        grids = {
            grid
            for grid in {s.grid for s in sets}
            if wanted <= {s.pixel_meaning for s in sets if s.grid == grid}
        }
        chosen = request.options.get("grid")
        if chosen is not None:
            if chosen not in grids:
                raise ValueError(
                    f"grid {chosen!r} of {key} does not have every variable in "
                    f"{sorted(wanted)}; grids that do: {sorted(grids) or 'none'}"
                )
            return chosen
        if not grids:
            per_var = {
                v: sorted(s.grid for s in sets if s.pixel_meaning == v) for v in sorted(wanted)
            }
            raise ValueError(f"no single grid of {key} has all of {sorted(wanted)}: {per_var}")
        if DEFAULT_GRID in grids:
            return DEFAULT_GRID
        return min(grids, key=grid_resolution)

    def layer(self, dataset_key: str, grid: str, pixel_meaning: str) -> Layer:
        """The tiles, data type, nodata and value table of one variable on one grid."""
        cache_key = (dataset_key, grid, pixel_meaning)
        if cache_key not in self._layers:
            tile_set = next(
                s
                for s in self.tile_sets(dataset_key)
                if s.grid == grid and s.pixel_meaning == pixel_meaning
            )
            tiles, dtype, nodata = self.tile_index(dataset_key, tile_set)
            layer = Layer(tile_set, tiles, dtype, nodata)
            band = asset_band_metadata(tile_set.asset_id)
            layer.unit = band.get("unit")
            layer.description = band.get("description")
            layer.values = numeric_values_table(band.get("values_table"))
            self._layers[cache_key] = layer
        return self._layers[cache_key]

    def tile_index(
        self, dataset_key: str, tile_set: TileSet
    ) -> tuple[list[Tile], str, float | None]:
        """The tiles of a tile set, with its data type and nodata value. The list comes from the
        tile set's public ``tiles.geojson`` and is kept as a CSV under ``<data_dir>/_index/``;
        versions are not changed once published, so it is never refreshed.
        """
        slug = re.sub(
            r"[^A-Za-z0-9.-]+", "_", f"{dataset_key}_{tile_set.grid}_{tile_set.pixel_meaning}"
        )
        path = self.index_dir() / f"gfw_{slug}.csv"
        if not path.is_file():
            features = api_get(f"/asset/{tile_set.asset_id}/tiles_info")["features"]
            write_index_csv(path, *tiles_from_features(features))
        return read_index_csv(path)

    # -- check ------------------------------------------------------------------------

    def describe(self, request: Request) -> DatasetInfo:
        """Check that the dataset version exists, which variables it has, and that tiles cover
        the geohash; the grid chosen and any area without tiles are reported as notes.
        """
        key = self.dataset_key(request.dataset)
        available = self.pixel_meanings(key)
        info = DatasetInfo(
            dataset=key,
            available_variables=available,
            missing_variables=[v for v in request.variables if v not in available],
            crs=CRS_LATLON,
        )
        if info.missing_variables:
            return info
        grid_name = self.choose_grid(request)
        grid = output_grid(request.bbox, grid_resolution(grid_name))
        area = grid.width * grid.height
        for variable in request.variables:
            layer = self.layer(key, grid_name, variable)
            covered = sum(tile_pixels(t, grid)[2] for t in layer.tiles)
            if covered == 0:
                raise ValueError(
                    f"no {key} {variable} tiles at {request.geohash} (outside the layer's "
                    "coverage, e.g. sea or outside the tropics)"
                )
            if covered < area:
                info.notes.append(
                    f"{100 * (1 - covered / area):.0f}% of the area has no {variable} tile: "
                    "those pixels will be nodata"
                )
        return info

    def estimate_size(self, request: Request) -> SizeEstimate:
        """Exact size of the output: pixels times the size of each variable's data type."""
        key = self.dataset_key(request.dataset)
        grid_name = self.choose_grid(request)
        grid = output_grid(request.bbox, grid_resolution(grid_name))
        per_pixel = 0
        for variable in request.variables:
            layer = self.layer(key, grid_name, variable)
            per_pixel += np.dtype(output_dtype(layer, decode(request))).itemsize
        return SizeEstimate(
            nbytes=grid.width * grid.height * per_pixel,
            method="exact",
            detail=f"{grid.width}x{grid.height} px on grid {grid_name}, "
            f"{len(request.variables)} variable(s)",
        )

    # -- fetch ------------------------------------------------------------------------

    def signed_url(self, dataset_key: str, grid: str, pixel_meaning: str, tile_id: str) -> str:
        """Ask the Data API for one tile and return the signed S3 URL it redirects to."""
        name, version = split_dataset(dataset_key)
        url = f"{API_URL}/dataset/{name}/{version}/download/geotiff"
        params = {"grid": grid, "tile_id": tile_id, "pixel_meaning": pixel_meaning}
        try:
            response = requests.get(
                url,
                params=params,
                headers={"x-api-key": self.api_key()},
                allow_redirects=False,
                timeout=TIMEOUT_S,
            )
        except requests.RequestException as exc:
            raise DatasetNotFoundError(f"cannot reach the GFW Data API: {exc}") from exc
        if response.status_code in (301, 302, 303, 307, 308):
            return response.headers["Location"]
        if response.status_code in (401, 403):
            raise PermissionError(
                f"the GFW Data API refused the download (HTTP {response.status_code}): "
                f"{_message(response)}. Check gfw.api_key; a key restricted to some domains "
                "only works from those"
            )
        if response.status_code == 404:
            raise DatasetNotFoundError(
                f"GFW tile {tile_id} of {dataset_key} {pixel_meaning} ({grid}) not found"
            )
        raise RuntimeError(
            f"GFW download of tile {tile_id} failed (HTTP {response.status_code}): "
            f"{_message(response)}"
        )

    def fetch(self, request: Request, out_path: Path) -> Path:
        """Read the pixels over the geohash from every tile it overlaps, for each variable,
        mosaic them on the output grid, decode them if asked and save the result as NetCDF.
        """
        key = self.dataset_key(request.dataset)
        grid_name = self.choose_grid(request)
        grid = output_grid(request.bbox, grid_resolution(grid_name))
        variables: dict[str, xr.DataArray] = {}
        used: list[str] = []
        for variable in request.variables:
            layer = self.layer(key, grid_name, variable)
            fill = layer.nodata if layer.nodata is not None else 0
            data = np.full((grid.height, grid.width), fill, dtype=layer.dtype)
            tiles = [t for t in layer.tiles if tile_pixels(t, grid)[2] > 0]
            log.info(
                "GFW %s %s: reading %d tile(s) for %s", key, variable, len(tiles), request.geohash
            )

            def locate(tile: Tile, variable=variable) -> str:
                return self.signed_url(key, grid_name, variable, tile.tile_id)

            for tile, block, (rows, cols) in read_tiles(tiles, grid, locate):
                data[rows, cols] = block
                used.append(f"{variable}:{tile.tile_id}")
            variables[variable] = layer_array(data, layer, decode(request))
        if not used:
            raise EmptyResultError(f"no GFW {key} tiles at {request.geohash}")
        ds = xr.Dataset(variables, coords=latlon_coords(grid))
        attrs = provenance_attrs(request, key, self.backend_url)
        attrs["gfw_grid"] = grid_name
        attrs["source_tiles"] = "\n".join(sorted(set(used)))
        attrs["source"] = f"Global Forest Watch Data API, {API_URL}/dataset/{key}"
        return write_netcdf(ds, out_path, attrs)


# -- request helpers ----------------------------------------------------------------------


def split_dataset(dataset: str) -> tuple[str, str]:
    """Split ``<dataset>[/<version>]`` into the dataset id and the version (``latest`` when
    none is given). Raises ValueError for a malformed id or version.
    """
    name, _, version = dataset.strip().strip("/").partition("/")
    version = version or "latest"
    if not re.fullmatch(r"[a-z][a-z0-9_-]{2,}", name):
        raise ValueError(
            f"not a GFW dataset id: {dataset!r}; expected e.g. 'umd_tree_cover_loss' or "
            "'umd_tree_cover_loss/v1.12' (ids are listed at "
            f"{API_URL}/datasets)"
        )
    if version != "latest" and not re.fullmatch(r"v\d{1,8}(\.\d{1,3}){0,2}", version):
        raise ValueError(f"not a GFW version: {version!r}; expected e.g. 'v1.12' or 'latest'")
    return name, version


def decode(request: Request) -> bool:
    """Whether to decode values with the layer's value table (option ``decode``, default true)."""
    return bool(request.options.get("decode", True))


def grid_resolution(grid: str) -> float:
    """Pixel size in degrees of a grid written ``<degrees per tile>/<pixels per tile>``.
    Raises ValueError for any other form (web-mercator ``zoom_N`` grids are not read).
    """
    match = _GRID.match(str(grid))
    if not match or int(match[2]) == 0:
        raise ValueError(
            f"options.grid must be '<degrees>/<pixels>', e.g. '10/40000', got {grid!r}"
        )
    return int(match[1]) / int(match[2])


# -- grid helpers -------------------------------------------------------------------------


def output_grid(box: BBox, res: float) -> Grid:
    """The pixels of the global grid that the geohash box touches (edges snapped outwards)."""

    def index(value: float, origin: float) -> float:
        return round(abs(value - origin) / res, 6)

    return Grid(
        col0=math.floor(index(box.west, -180)),
        col1=math.ceil(index(box.east, -180)),
        row0=math.floor(index(box.north, 90)),
        row1=math.ceil(index(box.south, 90)),
        res=res,
    )


def tile_pixels(tile: Tile, grid: Grid) -> tuple[tuple[slice, slice], tuple[int, int], int]:
    """Where a tile overlaps the grid: the (rows, cols) slices on the output, the (row, col)
    offset of the overlap inside the tile, and the number of pixels shared.
    """
    t_col0 = round((tile.west + 180) / grid.res)
    t_col1 = round((tile.east + 180) / grid.res)
    t_row0 = round((90 - tile.north) / grid.res)
    t_row1 = round((90 - tile.south) / grid.res)
    col0, col1 = max(grid.col0, t_col0), min(grid.col1, t_col1)
    row0, row1 = max(grid.row0, t_row0), min(grid.row1, t_row1)
    if col1 <= col0 or row1 <= row0:
        return (slice(0, 0), slice(0, 0)), (0, 0), 0
    out = (slice(row0 - grid.row0, row1 - grid.row0), slice(col0 - grid.col0, col1 - grid.col0))
    return out, (row0 - t_row0, col0 - t_col0), (row1 - row0) * (col1 - col0)


def latlon_coords(grid: Grid) -> dict[str, Any]:
    """Pixel-centre latitude and longitude, and the CRS as a grid-mapping coordinate."""
    lon = -180 + grid.res * (np.arange(grid.col0, grid.col1) + 0.5)
    lat = 90 - grid.res * (np.arange(grid.row0, grid.row1) + 0.5)
    crs = CRS.from_user_input(CRS_LATLON)
    return {
        "lat": ("lat", lat, {"standard_name": "latitude", "units": "degrees_north"}),
        "lon": ("lon", lon, {"standard_name": "longitude", "units": "degrees_east"}),
        "spatial_ref": ((), 0, {**crs.to_cf(), "spatial_ref": crs.to_wkt()}),
    }


def read_tiles(tiles: list[Tile], grid: Grid, locate):
    """Read the part of each tile that falls on the grid, in parallel; ``locate(tile)`` gives
    the URL (or local path) of a tile. Yields (tile, 2-D array, (row slice, col slice)).
    """
    import rasterio
    from rasterio.windows import Window

    def read_one(tile: Tile):
        (rows, cols), (row_off, col_off), _ = tile_pixels(tile, grid)
        location = locate(tile)
        path = f"/vsicurl/{location}" if "://" in location else location
        window = Window(col_off, row_off, cols.stop - cols.start, rows.stop - rows.start)
        with rasterio.Env(**GDAL_ENV), rasterio.open(path) as src:
            block = src.read(1, window=window)
        return tile, block, (rows, cols)

    if not tiles:
        return
    with ThreadPoolExecutor(max_workers=min(READ_WORKERS, len(tiles))) as pool:
        yield from pool.map(read_one, tiles)


# -- values -------------------------------------------------------------------------------


def numeric_values_table(table: dict | None) -> dict[int, float]:
    """The value table of a layer as {pixel value: number}, or {} when it is missing or any
    meaning is not a number (then values are kept as they are).
    """
    rows = (table or {}).get("rows") or []
    values: dict[int, float] = {}
    for row in rows:
        meaning = row.get("meaning")
        if isinstance(meaning, bool) or not isinstance(meaning, int | float):
            return {}
        values[int(row["value"])] = meaning
    return values


def output_dtype(layer: Layer, decode_: bool) -> str:
    """The data type written for a layer: the decoded numbers' type, or the layer's own."""
    if not (decode_ and layer.values):
        return layer.dtype
    numbers = list(layer.values.values())
    if all(float(n).is_integer() for n in numbers):
        return "uint16" if 0 <= min(numbers) and max(numbers) < 65535 else "int32"
    return "float32"


def layer_array(data: np.ndarray, layer: Layer, decode_: bool) -> xr.DataArray:
    """Wrap a mosaicked layer, replacing values by the numbers of its value table when asked.
    Values not in the table (and nodata) become the output's fill value: 0 for integers,
    NaN for floats.
    """
    attrs: dict[str, Any] = {
        "grid_mapping": "spatial_ref",
        "gfw_pixel_meaning": layer.tile_set.pixel_meaning,
    }
    if layer.unit:
        attrs["units"] = layer.unit
    if layer.description:
        attrs["long_name"] = layer.description
    if decode_ and layer.values:
        dtype = np.dtype(output_dtype(layer, decode_))
        fill = np.nan if dtype.kind == "f" else 0
        lookup = np.full(int(data.max()) + 1 if data.size else 1, fill, dtype=dtype)
        for value, meaning in layer.values.items():
            if 0 <= value < lookup.size:
                lookup[value] = meaning
        out = lookup[data.astype("int64").clip(0)]
        attrs["comment"] = f"decoded with the layer's value table; {fill} where there is no data"
    else:
        out = data
        if layer.nodata is not None:
            # Not a _FillValue: that would turn integer layers into floats when read back.
            attrs["gfw_nodata"] = layer.nodata
            attrs["comment"] = f"{layer.nodata:g} is nodata"
        if layer.values:
            attrs["flag_values"] = np.array(sorted(layer.values), dtype=data.dtype)
    return xr.DataArray(out, dims=("lat", "lon"), attrs=attrs)


def decode_date_conf(date_conf: xr.DataArray) -> tuple[xr.DataArray, xr.DataArray]:
    """Split GFW integrated alerts (``date_conf``) into the alert date (datetime64, NaT where
    there is no alert) and its confidence (2 low, 3 high, 4 highest; 0 where there is none).
    A value is ``10000 * confidence + days since 2014-12-31``.
    """
    raw = date_conf.astype("int64")
    has_alert = raw > 0
    days = (raw % 10000).astype("timedelta64[D]")
    date = xr.where(
        has_alert, np.datetime64(ALERT_EPOCH, "D") + days, np.datetime64("NaT", "D")
    ).astype("datetime64[ns]")
    confidence = xr.where(has_alert, raw // 10000, 0).astype("uint8")
    date.attrs = {"long_name": "date of the first alert"}
    confidence.attrs = {
        "long_name": "alert confidence",
        "flag_values": np.array(list(ALERT_CONFIDENCE), dtype="uint8"),
        "flag_meanings": " ".join(ALERT_CONFIDENCE.values()),
    }
    return date.rename("alert_date"), confidence.rename("alert_confidence")


# -- Data API -----------------------------------------------------------------------------


def api_get(path: str, **params: Any) -> Any:
    """GET a Data API endpoint (following redirects) and return its ``data``. Raises
    DatasetNotFoundError for a missing dataset, version or asset.
    """
    url = f"{API_URL}{path}"
    try:
        response = requests.get(url, params=params or None, timeout=TIMEOUT_S)
    except requests.RequestException as exc:
        raise DatasetNotFoundError(f"cannot reach the GFW Data API: {exc}") from exc
    if response.status_code in (400, 404, 422):
        raise DatasetNotFoundError(f"not found on the GFW Data API: {url} ({_message(response)})")
    response.raise_for_status()
    body = response.json()
    return body["data"] if isinstance(body, dict) and "data" in body else body


def asset_band_metadata(asset_id: str) -> dict:
    """The first band's metadata of a raster asset (unit, description, value table), or {}
    when the API has none (it is optional, and some assets answer with an error).
    """
    try:
        data = api_get(f"/asset/{asset_id}/metadata")
    except (DatasetNotFoundError, requests.HTTPError, ValueError) as exc:
        log.info("no metadata for GFW asset %s: %s", asset_id, exc)
        return {}
    bands = (data or {}).get("bands") or [{}]
    return bands[0] or {}


def _message(response: requests.Response) -> str:
    """The error message of a Data API answer, or its start."""
    try:
        return str(response.json().get("message", ""))[:300]
    except ValueError:
        return response.text[:300]


# -- tile index ---------------------------------------------------------------------------


def tiles_from_features(features: list[dict]) -> tuple[list[Tile], str, float | None]:
    """The tiles listed in a tile set's ``tiles.geojson``, with the data type and nodata value
    of their band.
    """
    tiles = []
    dtype, nodata = "uint8", None
    for feature in features:
        props = feature["properties"]
        west, south, east, north = props["extent"]
        tile_id = Path(props["name"]).stem
        tiles.append(Tile(west, south, east, north, tile_id))
        band = (props.get("bands") or [{}])[0]
        dtype = band.get("data_type") or dtype
        nodata = band.get("no_data", nodata)
    return sorted(tiles, key=lambda t: t.tile_id), dtype, nodata


def write_index_csv(path: Path, tiles: list[Tile], dtype: str, nodata: float | None) -> None:
    """Save a tile list as a CSV (west, south, east, north, tile_id, dtype, nodata), replacing
    the file atomically.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["west", "south", "east", "north", "tile_id", "dtype", "nodata"])
        nodata_text = "" if nodata is None else repr(nodata)
        writer.writerows(
            (t.west, t.south, t.east, t.north, t.tile_id, dtype, nodata_text) for t in tiles
        )
    tmp.replace(path)


def read_index_csv(path: Path) -> tuple[list[Tile], str, float | None]:
    """Read a tile list written by write_index_csv."""
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    tiles = [
        Tile(float(r["west"]), float(r["south"]), float(r["east"]), float(r["north"]), r["tile_id"])
        for r in rows
    ]
    dtype = rows[0]["dtype"] if rows else "uint8"
    nodata = float(rows[0]["nodata"]) if rows and rows[0]["nodata"] else None
    return tiles, dtype, nodata
