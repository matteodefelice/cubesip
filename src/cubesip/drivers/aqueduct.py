"""Aqueduct driver: WRI Aqueduct Floods hazard maps (version 2, 2020), global riverine and
coastal inundation depth per return period, read window by window from the GeoTIFFs on
https://aqueduct.wridata.org/AqueductFloods20/ (listed on
https://datasets.wri.org/datasets/aqueduct-floods-hazard-maps).

WRI publishes one global GeoTIFF (30 arc seconds, about 1 km, EPSG:4326, float32 depth in
metres) per flood type, climate scenario, model or subsidence setting, year and return period:
689 files. This driver names a set of maps that differ only in return period as one
``dataset``, and the return periods as ``variables``, so one request gives a whole
depth-frequency curve in one NetCDF.

- dataset: ``<flood type>/<scenario>/...``, written as one of

  - ``riverine/historical``: baseline (1960-1999, WATCH forcing; WRI stamps it 1980);
  - ``riverine/<rcp4p5|rcp8p5>/<GCM>/<2030|2050|2080>``, GCM one of NorESM1-M, GFDL-ESM2M,
    HadGEM2-ES, IPSL-CM5A-LR, MIROC-ESM-CHEM;
  - ``coastal/historical/<nosub|wtsub>``: baseline sea level, without or with land
    subsidence;
  - ``coastal/historical/wtsub/<2030|2050|2080>``: today's climate with the subsidence
    expected by then;
  - ``coastal/<rcp4p5|rcp8p5>/<nosub|wtsub>/<2030|2050|2080>[/<p5|p50|p95>]``: the
    percentile of the sea-level rise projection; p95 (WRI's default) when left out.

  Case does not matter, and ``river``/``coast``, ``baseline``, ``rcp45``/``rcp4.5`` and
  ``rcp85``/``rcp8.5`` are accepted. The cache uses the canonical form, e.g.
  ``coastal/rcp8p5/wtsub/2050/p95``.
- variables: return periods in years, ``rp2``, ``rp5``, ``rp10``, ``rp25``, ``rp50``,
  ``rp100``, ``rp250``, ``rp500``, ``rp1000``; coastal maps also have ``rp1_5``.
- time: ``null``. The year is part of the dataset.
- options: none. auth: none (CC BY 4.0).
- output: lat/lon (EPSG:4326) on the maps' own pixel grid, every pixel touching the geohash
  cell. Depth in metres: 0 on dry land, NaN where the map has no data (sea, and outside the
  model domain). A cell that is NaN everywhere raises EmptyResultError.

The maps model floods without any flood protection (dikes, levees).

The files are not cloud-optimised: each is stored in strips one row high, so reading a cell
transfers whole rows of the global map (about 4 kB per row compressed). A level-4 cell takes
some seconds per return period, a level-2 cell much longer.
"""

from __future__ import annotations

import logging
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import xarray as xr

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

BASE_URL = "https://aqueduct.wridata.org/AqueductFloods20"
DATASET_PAGE = "https://datasets.wri.org/datasets/aqueduct-floods-hazard-maps"
CITATION = (
    'Ward, P.J., H.C. Winsemius, S. Kuzma, et al. 2020. "Aqueduct Floods Methodology." '
    "Technical Note. Washington, D.C.: World Resources Institute."
)
# The whole cube is held in memory before writing; warn above this estimate.
MAX_REQUEST_BYTES = 2_000_000_000
READ_WORKERS = 4
GDAL_ENV = {
    # The server answers 403 for missing files: without these, GDAL asks for some 30 sidecar
    # files (.aux.xml, .msk, _metadata.xml...) on every open.
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MULTIRANGE": "YES",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MAX_RETRY": "3",
    "GDAL_HTTP_RETRY_DELAY": "2",
}

RIVERINE, COASTAL = "riverine", "coastal"
HISTORICAL = "historical"
SCENARIOS = ("rcp4p5", "rcp8p5")
YEARS = ("2030", "2050", "2080")
GCMS = ("NorESM1-M", "GFDL-ESM2M", "HadGEM2-ES", "IPSL-CM5A-LR", "MIROC-ESM-CHEM")
SUBSIDENCE = ("nosub", "wtsub")
PERCENTILES = ("p5", "p50", "p95")
DEFAULT_PERCENTILE = "p95"
RIVERINE_PERIODS = (2, 5, 10, 25, 50, 100, 250, 500, 1000)
COASTAL_PERIODS = (1.5, *RIVERINE_PERIODS)

_FLOOD_TYPES = {"riverine": RIVERINE, "river": RIVERINE, "inunriver": RIVERINE}
_FLOOD_TYPES |= {"coastal": COASTAL, "coast": COASTAL, "inuncoast": COASTAL}
_SCENARIOS = {"historical": HISTORICAL, "baseline": HISTORICAL, "hist": HISTORICAL}
_SCENARIOS |= {"rcp4p5": "rcp4p5", "rcp45": "rcp4p5", "rcp4.5": "rcp4p5"}
_SCENARIOS |= {"rcp8p5": "rcp8p5", "rcp85": "rcp8p5", "rcp8.5": "rcp8p5"}
_PERCENTILES = {"p5": "p5", "p05": "p5", "p50": "p50", "p95": "p95"}


@dataclass(frozen=True)
class MapSet:
    """A set of Aqueduct maps that differ only in return period."""

    flood_type: str  # riverine | coastal
    scenario: str  # historical | rcp4p5 | rcp8p5
    year: str  # hist (coastal baseline), 1980 (riverine baseline), 2030, 2050, 2080
    model: str | None = None  # riverine: WATCH (baseline) or a GCM
    subsidence: str | None = None  # coastal: nosub | wtsub
    percentile: str | None = None  # coastal future: p5 | p50 | p95

    @property
    def key(self) -> str:
        """The canonical dataset name, used in the manifest and the file names."""
        if self.flood_type == RIVERINE:
            if self.scenario == HISTORICAL:
                return f"{RIVERINE}/{HISTORICAL}"
            return f"{RIVERINE}/{self.scenario}/{self.model}/{self.year}"
        parts = [COASTAL, self.scenario, self.subsidence]
        if self.year != "hist":
            parts.append(self.year)
        if self.percentile:
            parts.append(self.percentile)
        return "/".join(parts)

    @property
    def periods(self) -> tuple[float, ...]:
        """The return periods (years) published for this set."""
        return COASTAL_PERIODS if self.flood_type == COASTAL else RIVERINE_PERIODS

    @property
    def variables(self) -> list[str]:
        """The variable names of the return periods, shortest first."""
        return [variable_name(rp) for rp in self.periods]

    def file_name(self, variable: str) -> str:
        """The GeoTIFF of one return period, as WRI names it."""
        rp = return_period(variable)
        if rp not in self.periods:
            raise ValueError(f"{variable!r} is not a return period of {self.key}")
        if self.flood_type == RIVERINE:
            return f"inunriver_{self.scenario}_{self.model:0>14}_{self.year}_rp{int(rp):05d}.tif"
        whole, frac = divmod(round(rp * 10), 10)
        suffix = {"p5": "_perc_05", "p50": "_perc_50"}.get(self.percentile or "", "")
        return (
            f"inuncoast_{self.scenario}_{self.subsidence}_{self.year}"
            f"_rp{whole:04d}_{frac}{suffix}.tif"
        )


def parse_dataset(dataset: str) -> MapSet:
    """Read a dataset name such as ``riverine/rcp8p5/NorESM1-M/2050`` or
    ``coastal/historical/wtsub``. Raises ValueError, naming what is accepted, for anything
    WRI does not publish.
    """
    parts = [p.strip() for p in dataset.strip().strip("/").split("/")]
    if not parts or not all(parts):
        raise ValueError(f"not an Aqueduct floods dataset: {dataset!r}; {_FORMS}")
    flood_type = _FLOOD_TYPES.get(parts[0].lower())
    scenario = _SCENARIOS.get(parts[1].lower()) if len(parts) > 1 else None
    if flood_type is None or scenario is None:
        raise ValueError(f"not an Aqueduct floods dataset: {dataset!r}; {_FORMS}")
    rest = parts[2:]
    if flood_type == RIVERINE:
        if scenario == HISTORICAL:
            if rest:
                raise ValueError(
                    f"riverine/historical takes no model or year, got {dataset!r}; {_FORMS}"
                )
            return MapSet(RIVERINE, HISTORICAL, "1980", model="WATCH")
        if len(rest) != 2:
            raise ValueError(
                f"riverine future maps are riverine/{scenario}/<GCM>/<year>, got {dataset!r}"
            )
        gcm = {g.lower(): g for g in GCMS}.get(rest[0].lower())
        if gcm is None:
            raise ValueError(f"unknown GCM {rest[0]!r}; Aqueduct uses {', '.join(GCMS)}")
        return MapSet(RIVERINE, scenario, _year(rest[1]), model=gcm)

    if not rest or rest[0].lower() not in SUBSIDENCE:
        raise ValueError(
            f"coastal maps name the subsidence setting (nosub or wtsub) after the scenario, "
            f"e.g. coastal/{scenario}/wtsub; got {dataset!r}"
        )
    subsidence, rest = rest[0].lower(), rest[1:]
    if scenario == HISTORICAL:
        if not rest:
            return MapSet(COASTAL, HISTORICAL, "hist", subsidence=subsidence)
        if len(rest) == 1 and subsidence == "wtsub":
            return MapSet(COASTAL, HISTORICAL, _year(rest[0]), subsidence=subsidence)
        raise ValueError(
            "coastal/historical/nosub has no year; coastal/historical/wtsub/<year> (2030, "
            f"2050, 2080) is today's climate with future subsidence; got {dataset!r}"
        )
    if len(rest) not in (1, 2):
        raise ValueError(
            f"coastal future maps are coastal/{scenario}/{subsidence}/<year>[/<p5|p50|p95>], "
            f"got {dataset!r}"
        )
    percentile = DEFAULT_PERCENTILE
    if len(rest) == 2:
        percentile = _PERCENTILES.get(rest[1].lower())
        if percentile is None:
            raise ValueError(
                f"unknown sea-level rise percentile {rest[1]!r}; use p5, p50 or p95 (default)"
            )
    return MapSet(COASTAL, scenario, _year(rest[0]), subsidence=subsidence, percentile=percentile)


_FORMS = (
    "expected riverine/historical, riverine/<rcp4p5|rcp8p5>/<GCM>/<2030|2050|2080>, "
    "coastal/historical/<nosub|wtsub>[/<year>] or "
    "coastal/<rcp4p5|rcp8p5>/<nosub|wtsub>/<year>[/<p5|p50|p95>]"
)


def _year(text: str) -> str:
    """A projection year; raises ValueError for any year WRI does not publish."""
    if text not in YEARS:
        raise ValueError(f"Aqueduct projections are for {', '.join(YEARS)}, got {text!r}")
    return text


def variable_name(rp: float) -> str:
    """``rp100`` for 100 years, ``rp1_5`` for 1.5 years."""
    return f"rp{rp:g}".replace(".", "_")


def return_period(variable: str) -> float:
    """The return period in years of a variable name; ValueError for anything else."""
    text = variable.strip().lower()
    if text.startswith("rp"):
        try:
            return float(text[2:].replace("_", "."))
        except ValueError:
            pass
    raise ValueError(f"not a return period variable: {variable!r} (expected e.g. 'rp100')")


# -- grid -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Grid:
    """The pixels of a map that the geohash cell touches."""

    row0: int
    row1: int
    col0: int
    col1: int
    transform: Any  # affine.Affine of the whole map
    crs: str

    @property
    def width(self) -> int:
        return self.col1 - self.col0

    @property
    def height(self) -> int:
        return self.row1 - self.row0

    def window(self):
        from rasterio.windows import Window

        return Window(self.col0, self.row0, self.width, self.height)

    def coords(self) -> dict[str, Any]:
        """Pixel-centre latitude and longitude, and the CRS as a grid-mapping coordinate."""
        from pyproj import CRS

        t = self.transform
        lon = t.c + t.a * (np.arange(self.col0, self.col1) + 0.5)
        lat = t.f + t.e * (np.arange(self.row0, self.row1) + 0.5)
        crs = CRS.from_user_input(self.crs)
        return {
            "lat": ("lat", lat, {"standard_name": "latitude", "units": "degrees_north"}),
            "lon": ("lon", lon, {"standard_name": "longitude", "units": "degrees_east"}),
            "spatial_ref": ((), 0, {**crs.to_cf(), "spatial_ref": crs.to_wkt()}),
        }


def cell_grid(box: BBox, transform, width: int, height: int, crs: str) -> Grid:
    """The pixels of a north-up map (``transform``, ``width`` x ``height``) that the box
    touches, edges snapped outwards. Raises EmptyResultError when the box misses the map.
    """

    def index(value: float, origin: float, step: float) -> float:
        return round((value - origin) / step, 6)

    col0 = max(0, math.floor(index(box.west, transform.c, transform.a)))
    col1 = min(width, math.ceil(index(box.east, transform.c, transform.a)))
    row0 = max(0, math.floor(index(box.north, transform.f, transform.e)))
    row1 = min(height, math.ceil(index(box.south, transform.f, transform.e)))
    if col1 <= col0 or row1 <= row0:
        raise EmptyResultError(f"the cell {box} is outside the Aqueduct maps")
    return Grid(row0, row1, col0, col1, transform, crs)


# -- driver ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class MapInfo:
    """What the header of one map says."""

    transform: Any
    width: int
    height: int
    crs: str
    nodata: float | None


class AqueductDriver(Driver):
    name = "aqueduct"

    def __init__(self, config) -> None:
        """Set up the driver with an empty memory of map headers already read."""
        super().__init__(config)
        self._headers: dict[str, MapInfo] = {}

    @property
    def backend_url(self) -> str:
        """The folder the maps are served from."""
        return BASE_URL

    @property
    def max_request_bytes(self) -> int | None:
        """Size above which the check warns, since the whole cube is held in memory."""
        return MAX_REQUEST_BYTES

    def dataset_key(self, dataset: str) -> str:
        """The canonical name of the map set, e.g. ``coastal/rcp8p5/wtsub/2050/p95``."""
        return parse_dataset(dataset).key

    def file_slug(self, dataset_key: str) -> str:
        """Every part of the name, e.g. ``riverine-rcp8p5-NorESM1-M-2050``: the last part
        alone (a year, a percentile) would not tell the files apart.
        """
        return dataset_key.replace("/", "-")

    def validate(self, request: Request) -> None:
        """Refuse a dataset or return period WRI does not publish, and a time range."""
        super().validate(request)
        maps = parse_dataset(request.dataset)
        for variable in request.variables:
            return_period(variable)
        if request.time is not None:
            raise ValueError(
                "Aqueduct flood maps are static (the year is part of the dataset, e.g. "
                "riverine/rcp8p5/NorESM1-M/2050): use time=null in the request"
            )
        unknown = [v for v in request.variables if v not in maps.variables]
        if unknown:
            raise ValueError(
                f"{maps.key} has no return period {unknown}; available: {maps.variables}"
            )

    def location(self, file_name: str) -> str:
        """Where GDAL reads a map from: /vsicurl/ for a URL, the path itself otherwise."""
        base = self.backend_url.rstrip("/")
        return f"/vsicurl/{base}/{file_name}" if "://" in base else f"{base}/{file_name}"

    def header(self, file_name: str) -> MapInfo:
        """Grid, CRS and nodata of one map, read from its header (one small range request).
        Raises DatasetNotFoundError when the file cannot be opened.
        """
        if file_name not in self._headers:
            import rasterio
            from rasterio.errors import RasterioIOError

            try:
                with rasterio.Env(**GDAL_ENV), rasterio.open(self.location(file_name)) as src:
                    self._headers[file_name] = MapInfo(
                        src.transform, src.width, src.height, src.crs.to_string(), src.nodata
                    )
            except RasterioIOError as exc:
                raise DatasetNotFoundError(
                    f"cannot open Aqueduct map {self.backend_url}/{file_name}: {exc}"
                ) from exc
        return self._headers[file_name]

    def grid(self, request: Request) -> Grid:
        """The pixels the request's cell touches, from the first requested map's header."""
        maps = parse_dataset(request.dataset)
        info = self.header(maps.file_name(request.variables[0]))
        return cell_grid(request.bbox, info.transform, info.width, info.height, info.crs)

    def describe(self, request: Request) -> DatasetInfo:
        """List the return periods of the map set and check that its first map is there."""
        maps = parse_dataset(request.dataset)
        info = DatasetInfo(
            dataset=maps.key,
            available_variables=maps.variables,
            missing_variables=[v for v in request.variables if v not in maps.variables],
        )
        if not info.missing_variables:
            info.crs = self.header(maps.file_name(request.variables[0])).crs
        return info

    def estimate_size(self, request: Request) -> SizeEstimate:
        """Exact size of the output: pixels times 4 bytes (float32) per return period."""
        grid = self.grid(request)
        return SizeEstimate(
            nbytes=grid.width * grid.height * 4 * len(request.variables),
            method="exact",
            detail=f"{grid.width}x{grid.height} px, {len(request.variables)} return period(s)",
        )

    def fetch(self, request: Request, out_path: Path) -> Path:
        """Read the cell's window from the map of every requested return period, in parallel,
        and save them as one NetCDF, one variable per return period.
        """
        maps = parse_dataset(request.dataset)
        grid = self.grid(request)
        files = {v: maps.file_name(v) for v in request.variables}
        log.info(
            "Aqueduct %s: reading %d map(s), %dx%d px, for %s",
            maps.key,
            len(files),
            grid.width,
            grid.height,
            request.geohash,
        )
        with ThreadPoolExecutor(max_workers=min(READ_WORKERS, len(files))) as pool:
            blocks = dict(
                zip(files, pool.map(lambda f: self.read(f, grid), files.values()), strict=True)
            )
        variables = {
            v: depth_array(blocks[v], return_period(v), files[v]) for v in request.variables
        }
        if not any(np.isfinite(block).any() for block in blocks.values()):
            raise EmptyResultError(
                f"Aqueduct {maps.key} has no data at {request.geohash} (sea, or outside the "
                "model domain)"
            )
        ds = xr.Dataset(variables, coords=grid.coords())
        attrs = provenance_attrs(request, maps.key, self.backend_url)
        attrs["source"] = f"WRI Aqueduct Floods hazard maps v2 (2020), {DATASET_PAGE}"
        attrs["source_files"] = "\n".join(f"{self.backend_url}/{f}" for f in files.values())
        attrs["license"] = "CC BY 4.0"
        attrs["references"] = CITATION
        return write_netcdf(ds, out_path, attrs)

    def read(self, file_name: str, grid: Grid) -> np.ndarray:
        """The grid's window of one map as float32, with the map's nodata turned into NaN.
        Raises ValueError when the map's grid differs from the one the window was cut on.
        """
        import rasterio
        from rasterio.errors import RasterioIOError

        try:
            with rasterio.Env(**GDAL_ENV), rasterio.open(self.location(file_name)) as src:
                if src.transform != grid.transform:
                    raise ValueError(
                        f"{file_name} is not on the same grid as the other maps of the request"
                    )
                block = src.read(1, window=grid.window()).astype("float32")
                nodata = src.nodata
        except RasterioIOError as exc:
            raise DatasetNotFoundError(
                f"cannot read Aqueduct map {self.backend_url}/{file_name}: {exc}"
            ) from exc
        if nodata is not None:
            block[block == nodata] = np.nan
        return block


def depth_array(block: np.ndarray, rp: float, file_name: str) -> xr.DataArray:
    """Wrap one return period's depths with CF attributes."""
    return xr.DataArray(
        block,
        dims=("lat", "lon"),
        attrs={
            "long_name": f"inundation depth, {rp:g}-year flood",
            "units": "m",
            "return_period_years": rp,
            "grid_mapping": "spatial_ref",
            "comment": "0 on dry land; NaN where the map has no data (sea, outside the model)",
            "aqueduct_file": file_name,
        },
    )
