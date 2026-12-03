"""Satellietdataportaal driver: satellite images of the Netherlands, read as RD map tiles.

The Netherlands Space Office's Satellietdataportaal (https://www.satellietdataportaal.nl)
publishes SuperView, Pleiades NEO and older satellite images of the Netherlands and the
Caribbean Netherlands. Its STAC API (https://api.satellietdataportaal.nl/v2/stac/) lists the
scenes. Each scene's products are whole zips of several GB with no partial download, but each
scene is also served as WMTS map tiles in RD New (EPSG:28992). This driver uses the STAC API
only to find the scenes, then fetches just the tiles that cover the geohash.

The tiles are the portal's **8-bit display rendering** (``RGB`` true colour and ``IRG`` false
colour, stretched for viewing), not the 11/12-bit bands or reflectance. They suit maps,
visual checks and rough indices, not radiometric work.

The images are **not open data**: the STAC search needs a portal account
(``satellietdataportaal.username`` / ``.password`` in the config), and only organisations and
people established in the Netherlands may use them. The tiles themselves are fetched without
the login (a different host, which serves single-scene tiles openly).

- dataset: a STAC collection id of the portal, e.g. ``SuperView-NEO_Nederland`` (list them
  with ``scripts/satellietdataportaal_catalogue.py``).
- variables: ``red``, ``green``, ``blue`` (RGB tiles) and ``nir`` (IRG tiles, whose bands are
  near-infrared, red, green). Only the layers the variables need are read: ``["nir",
  "red"]`` reads the IRG tiles only.
- time: any date range; one time step per acquisition day (UTC). Scenes of the same day are
  joined, the first one (by item id) winning where they overlap.
- options: ``level``, the WMTS zoom level of the RD tile grid (0-16; pixel size 3440.64 m /
  2**level: 13 is 0.42 m, 14 is 0.21 m). Default: the coarsest level at least as fine as
  the scenes' own resolution (14 for 30 cm, 13 for 50 cm, 12 for 1.2 m).
- grid: RD New on the tile grid's own pixels, uint8. Where no scene has data the values are 0.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from urllib.parse import urljoin, urlparse

import numpy as np
import pandas as pd
import requests
import xarray as xr
from pyproj import CRS

from cubesip import spatial
from cubesip.drivers.base import (
    DatasetInfo,
    DatasetNotFoundError,
    Driver,
    EmptyResultError,
    SizeEstimate,
)
from cubesip.drivers.beeldmateriaal import Grid
from cubesip.geohash import BBox
from cubesip.output import provenance_attrs, write_netcdf
from cubesip.request import Request

log = logging.getLogger(__name__)

STAC_URL = "https://api.satellietdataportaal.nl/v2/stac/"
CRS_RD = "EPSG:28992"
PAGE_LIMIT = 100
MAX_PAGES = 50
# The Dutch RD tile grid of the portal's WMTS (TileMatrixSet "EPSG:28992").
TILE_ORIGIN = (-285401.92, 903401.92)  # top-left corner, RD metres
TILE_SIZE = 256
LEVEL0_RES = 3440.64  # metres per pixel at level 00 (scale 12288000 x 0.28 mm)
MAX_LEVEL = 16
TILE_WORKERS = 8
# The whole cube is held in memory before writing; warn above this estimate.
MAX_REQUEST_BYTES = 2_000_000_000
LICENSE = (
    "Satellietdataportaal (Netherlands Space Office, https://www.satellietdataportaal.nl). "
    "Not open data: use is limited to organisations and persons established in the "
    "Netherlands, under the supplier's licence terms."
)
# Which layer holds each variable, and at which band of the tile (0-based).
BANDS = {
    "RGB": {"red": 0, "green": 1, "blue": 2},
    "IRG": {"nir": 0, "red": 1, "green": 2},
}
VARIABLES = ("red", "green", "blue", "nir")
LONG_NAMES = {
    "red": "red (8-bit display rendering)",
    "green": "green (8-bit display rendering)",
    "blue": "blue (8-bit display rendering)",
    "nir": "near-infrared (8-bit display rendering)",
}


@dataclass(frozen=True)
class Layer:
    """One WMTS layer of a scene: the service URL and the layer name."""

    service: str
    name: str


@dataclass(frozen=True)
class Scene:
    """One STAC item: an acquisition, its resolution and its RGB / IRG tile layers."""

    id: str
    day: date
    gsd: float | None
    layers: dict[str, Layer]  # "RGB" / "IRG" -> layer


class SatellietdataportaalDriver(Driver):
    name = "satellietdataportaal"
    supported_options = frozenset({"level"})

    def __init__(self, config) -> None:
        """Set up the driver with an empty memory of searches already made."""
        super().__init__(config)
        self._scenes: dict[tuple, list[Scene]] = {}
        self._session: requests.Session | None = None

    @property
    def backend_url(self) -> str:
        """The portal's STAC API."""
        return self.config.satellietdataportaal.url

    @property
    def max_request_bytes(self) -> int | None:
        """Size above which the check warns, since the whole cube is held in memory."""
        return MAX_REQUEST_BYTES

    def validate(self, request: Request) -> None:
        """Refuse a request without a time range, with unknown variables or a bad level."""
        super().validate(request)
        if request.time is None:
            raise ValueError("satellietdataportaal needs a time range")
        band_sources(request.variables)
        level = request.options.get("level")
        if level is not None and (
            isinstance(level, bool) or not isinstance(level, int) or not 0 <= level <= MAX_LEVEL
        ):
            raise ValueError(f"options.level must be a whole number from 0 to {MAX_LEVEL}")

    # -- STAC API -----------------------------------------------------------------------

    def session(self) -> requests.Session:
        """An HTTP session logged in with the portal account. Raises PermissionError when the
        config has no username or password.
        """
        if self._session is None:
            section = self.config.satellietdataportaal
            if not section.username or section.password is None:
                raise PermissionError(
                    "the satellietdataportaal driver needs a portal account: set "
                    "satellietdataportaal.username and .password in cubesip.yaml"
                )
            self._session = requests.Session()
            self._session.auth = (section.username, section.password.get_secret_value())
        return self._session

    def _send(self, method: str, url: str, **kwargs) -> dict | list | None:
        """Send one request to the STAC API and return the JSON answer, turning a refused login
        or a collection the account has no access to into PermissionError, and a missing page
        into DatasetNotFoundError. The API's links say http://; the login is only ever sent
        over https, and only to the API's own host.
        """
        url = https(url)
        if urlparse(url).hostname != urlparse(self.backend_url).hostname:
            raise ValueError(f"refusing to send the portal login to another host: {url}")
        response = self.session().request(method, url, timeout=120, **kwargs)
        if response.status_code == 401:
            raise PermissionError(
                "the Satellietdataportaal refused the login (HTTP 401): "
                "check satellietdataportaal.username and .password"
            )
        if response.status_code == 403:
            raise PermissionError(
                f"this portal account has no access to {url} (HTTP 403); some collections, "
                "e.g. RadarSat-2, need a separate access request in the portal viewer"
            )
        if response.status_code == 404:
            raise DatasetNotFoundError(f"not found on the Satellietdataportaal: {url}")
        response.raise_for_status()
        return response.json()

    def list_collections(self) -> list[dict]:
        """The collections of the portal's STAC API."""
        answer = self._send("GET", urljoin(self.backend_url, "collections"))
        return answer.get("collections", []) if isinstance(answer, dict) else []

    def search_items(self, collection: str, box: BBox, start: date, end: date) -> list[dict]:
        """All STAC items of a collection that intersect the box between two days (inclusive),
        following the pages of the answer. Raises DatasetNotFoundError for an unknown collection.
        """
        self._send("GET", urljoin(self.backend_url, f"collections/{collection}"))
        body = {
            "collections": [collection],
            "bbox": [box.west, box.south, box.east, box.north],
            "datetime": f"{start.isoformat()}T00:00:00Z/{end.isoformat()}T23:59:59Z",
            "limit": PAGE_LIMIT,
        }
        page = as_page(self._send("POST", urljoin(self.backend_url, "search"), json=body))
        items = list(page["features"])
        for _ in range(MAX_PAGES):
            link = next((li for li in page["links"] if li.get("rel") == "next"), None)
            if link is None:
                break
            if link.get("method", "GET").upper() == "POST":
                next_body = {**body, **link["body"]} if link.get("merge") else link.get("body")
                page = as_page(self._send("POST", link["href"], json=next_body))
            else:
                page = as_page(self._send("GET", link["href"]))
            items += page["features"]
        return items

    def scenes(self, request: Request) -> list[Scene]:
        """The scenes over the request's geohash and period that have tile layers, sorted by
        day and id.
        """
        key = (self.dataset_key(request.dataset), request.geohash, request.time)
        if key not in self._scenes:
            assert request.time is not None  # validate() requires it
            items = self.search_items(key[0], request.bbox, request.time.start, request.time.end)
            parsed = [parse_item(item) for item in items]
            scenes = sorted((s for s in parsed if s is not None), key=lambda s: (s.day, s.id))
            self._scenes[key] = scenes
        return self._scenes[key]

    def selected(self, request: Request) -> list[Scene]:
        """The scenes that have every layer the requested variables need."""
        needed = set(band_sources(request.variables).values())
        return [s for s in self.scenes(request) if needed <= set(s.layers)]

    # -- check --------------------------------------------------------------------------

    def describe(self, request: Request) -> DatasetInfo:
        """Search the scenes and report how many have the layers needed. Raises ValueError when
        no scene covers the geohash in the period.
        """
        scenes = self.scenes(request)
        if not scenes:
            raise ValueError(
                f"no {request.dataset} scenes with map tiles at {request.geohash} between "
                f"{request.time.start} and {request.time.end}"  # type: ignore[union-attr]
            )
        available = sorted({v for s in scenes for p in s.layers for v in BANDS[p]})
        info = DatasetInfo(
            dataset=self.dataset_key(request.dataset),
            available_variables=available,
            missing_variables=[v for v in request.variables if v not in available],
            crs=CRS_RD,
        )
        if info.missing_variables:
            return info
        selected = self.selected(request)
        level = self.level(request, selected)
        info.notes.append(
            f"{len(selected)} scene(s) on {len({s.day for s in selected})} day(s); tiles at "
            f"level {level:02d} ({level_resolution(level):g} m), 8-bit display rendering"
        )
        if len(selected) < len(scenes):
            info.notes.append(
                f"{len(scenes) - len(selected)} scene(s) skipped: no tile layer for "
                f"{sorted(set(band_sources(request.variables).values()))}"
            )
        return info

    def level(self, request: Request, scenes: list[Scene]) -> int:
        """The zoom level: option 'level', else the coarsest one at least as fine as the
        finest scene (level 14 when the resolution is unknown).
        """
        if "level" in request.options:
            return int(request.options["level"])
        gsds = [s.gsd for s in scenes if s.gsd]
        if not gsds:
            return 14
        return min(MAX_LEVEL, max(0, math.ceil(math.log2(LEVEL0_RES / min(gsds)) - 1e-9)))

    def estimate_size(self, request: Request) -> SizeEstimate:
        """Exact size of the output: pixels times variables times days, one byte per value."""
        selected = self.selected(request)
        grid = tile_grid(request.bbox, self.level(request, selected))
        days = len({s.day for s in selected})
        return SizeEstimate(
            nbytes=grid.width * grid.height * len(request.variables) * days,
            method="exact",
            detail=(
                f"{grid.width}x{grid.height} px at {grid.resolution:g} m, "
                f"{len(request.variables)} variable(s), {days} day(s), uint8"
            ),
        )

    # -- fetch --------------------------------------------------------------------------

    def get_tile(self, layer: Layer, level: int, row: int, col: int) -> np.ndarray | None:
        """One RGBA tile (4, 256, 256) of a layer, or None where the server has none. No login
        is sent: the portal serves single-scene tiles openly.
        """
        params = {
            "SERVICE": "WMTS",
            "REQUEST": "GetTile",
            "VERSION": "1.0.0",
            "LAYER": layer.name,
            "STYLE": "default",
            "TILEMATRIXSET": CRS_RD,
            "TILEMATRIX": f"{level:02d}",
            "TILEROW": row,
            "TILECOL": col,
            "FORMAT": "image/png",
        }
        response = requests.get(https(layer.service), params=params, timeout=60)
        if response.status_code in (204, 404):
            return None
        response.raise_for_status()
        if not response.headers.get("Content-Type", "").startswith("image/"):
            return None
        return decode_png(response.content)

    def fetch(self, request: Request, out_path: Path) -> Path:
        """Fetch the tiles over the geohash for each scene and layer, mosaic them on the tile
        grid, join the scenes of each day and save the result as NetCDF.
        """
        selected = self.selected(request)
        if not selected:
            raise EmptyResultError(f"no {request.dataset} scenes at {request.geohash}")
        level = self.level(request, selected)
        grid = tile_grid(request.bbox, level)
        sources = band_sources(request.variables)
        products = group_by_product(sources)
        days = sorted({s.day for s in selected})
        shape = (len(days), grid.height, grid.width)
        data = {v: np.zeros(shape, "uint8") for v in sources}
        filled = {p: np.zeros(shape, bool) for p in products}
        for scene in selected:
            t = days.index(scene.day)
            for product, wanted in products.items():
                image, valid = self.read_layer(scene.layers[product], level, grid)
                new = valid & ~filled[product][t]
                for variable in wanted:
                    data[variable][t][new] = image[BANDS[product][variable]][new]
                filled[product][t] |= new
            log.info("Satellietdataportaal: read the tiles of %s for %s", scene.id, request.geohash)
        if not any(f.any() for f in filled.values()):
            raise EmptyResultError(f"no {request.dataset} pixels at {request.geohash}")
        ds = tiles_dataset(data, days, grid)
        attrs = provenance_attrs(request, self.dataset_key(request.dataset), self.backend_url)
        attrs["source_items"] = "\n".join(s.id for s in selected)
        attrs["source_layers"] = "\n".join(
            sorted({s.layers[p].name for s in selected for p in products})
        )
        attrs["license"] = LICENSE
        return write_netcdf(ds, out_path, attrs)

    def read_layer(self, layer: Layer, level: int, grid: Grid) -> tuple[np.ndarray, np.ndarray]:
        """The layer's tiles over the grid, as (bands (3, rows, cols), valid mask (rows,
        cols)); a pixel is valid where the tile is opaque.
        """
        image = np.zeros((3, grid.height, grid.width), "uint8")
        valid = np.zeros((grid.height, grid.width), bool)
        # The grid in whole pixels of the tile grid, from its top-left corner.
        px0 = round((grid.west - TILE_ORIGIN[0]) / grid.resolution)
        py0 = round((TILE_ORIGIN[1] - grid.north) / grid.resolution)
        cols = range(px0 // TILE_SIZE, (px0 + grid.width - 1) // TILE_SIZE + 1)
        rows = range(py0 // TILE_SIZE, (py0 + grid.height - 1) // TILE_SIZE + 1)
        cells = [(r, c) for r in rows for c in cols]
        with ThreadPoolExecutor(max_workers=min(TILE_WORKERS, len(cells))) as pool:
            tiles = list(pool.map(lambda rc: self.get_tile(layer, level, *rc), cells))
        for (r, c), tile in zip(cells, tiles, strict=True):
            if tile is None:
                continue
            # Where this tile lands on the grid, clipped to the grid.
            top, left = r * TILE_SIZE - py0, c * TILE_SIZE - px0
            g_rows = slice(max(top, 0), min(top + TILE_SIZE, grid.height))
            g_cols = slice(max(left, 0), min(left + TILE_SIZE, grid.width))
            t_rows = slice(g_rows.start - top, g_rows.stop - top)
            t_cols = slice(g_cols.start - left, g_cols.stop - left)
            opaque = tile[3, t_rows, t_cols] > 0
            for band in range(3):
                target = image[band, g_rows, g_cols]
                target[opaque] = tile[band, t_rows, t_cols][opaque]
            valid[g_rows, g_cols] |= opaque
        return image, valid


# -- STAC parsing ---------------------------------------------------------------------------


def https(url: str) -> str:
    """The URL with http:// upgraded to https:// (the portal's links say http)."""
    return "https://" + url[len("http://") :] if url.startswith("http://") else url


def as_page(answer) -> dict:
    """A search answer as {'features': [...], 'links': [...]}. The portal does not always send
    a FeatureCollection: a search without results can come back as an empty list or null.
    """
    if isinstance(answer, list):
        return {"features": answer, "links": []}
    if not isinstance(answer, dict):
        return {"features": [], "links": []}
    return {"features": answer.get("features") or [], "links": answer.get("links") or []}


def layer_product(link: dict) -> str | None:
    """'RGB' or 'IRG' for a WMTS link of an item, from its layer name or title."""
    text = f"{link.get('wmts:layer', '')} {link.get('title', '')}".upper()
    if re.search(r"(?<![A-Z])(NRG|IRG)(?![A-Z])", text):
        return "IRG"
    if re.search(r"(?<![A-Z])RGB(?![A-Z])", text):
        return "RGB"
    return None


def parse_item(item: dict) -> Scene | None:
    """A Scene from a STAC item dict: its day, finest asset resolution and WMTS layers. None
    when the item has no date or no tile layer.
    """
    props = item.get("properties") or {}
    when = props.get("datetime") or props.get("start_datetime")
    if not when:
        return None
    stamp = pd.Timestamp(when)
    day = (stamp.tz_convert("UTC") if stamp.tzinfo else stamp).date()
    layers = {}
    for link in item.get("links") or []:
        if link.get("rel") != "wmts" or not link.get("wmts:layer"):
            continue
        product = layer_product(link)
        if product and product not in layers:
            layers[product] = Layer(service=link["href"], name=link["wmts:layer"])
    if not layers:
        return None
    gsds = [a.get("gsd") for a in (item.get("assets") or {}).values() if a.get("gsd")]
    gsd = min(gsds) if gsds else props.get("gsd")
    return Scene(id=str(item.get("id")), day=day, gsd=gsd, layers=layers)


def band_sources(variables: Iterable[str]) -> dict[str, str]:
    """Which layer each variable is read from. Red and green are in both: they come from the
    RGB tiles when those are read anyway (blue requested, or no nir), otherwise from the IRG
    tiles, so a request never reads more layers than it needs.
    """
    variables = list(variables)
    unknown = [v for v in variables if v not in VARIABLES]
    if unknown:
        raise ValueError(f"unknown variables {unknown}; available: {list(VARIABLES)}")
    use_rgb = "blue" in variables or "nir" not in variables
    return {
        v: "IRG" if v == "nir" else "RGB" if v == "blue" or use_rgb else "IRG" for v in variables
    }


def group_by_product(sources: dict[str, str]) -> dict[str, list[str]]:
    """Variables grouped by the layer they are read from, in request order."""
    groups: dict[str, list[str]] = {}
    for variable, product in sources.items():
        groups.setdefault(product, []).append(variable)
    return groups


# -- grid and tiles -------------------------------------------------------------------------


def level_resolution(level: int) -> float:
    """Pixel size (m) of a level of the RD tile grid."""
    return LEVEL0_RES / 2**level


def tile_grid(box: BBox, level: int) -> Grid:
    """The grid of tile pixels at this level that covers the geohash box (edges on the tile
    grid's own pixel edges, so tiles are copied without resampling).
    """
    res = level_resolution(level)
    native = spatial.to_native_bounds(box, CRS_RD)
    x0, y0 = TILE_ORIGIN
    return Grid(
        west=x0 + math.floor(round((native.west - x0) / res, 6)) * res,
        east=x0 + math.ceil(round((native.east - x0) / res, 6)) * res,
        north=y0 - math.floor(round((y0 - native.north) / res, 6)) * res,
        south=y0 - math.ceil(round((y0 - native.south) / res, 6)) * res,
        resolution=res,
    )


def decode_png(content: bytes) -> np.ndarray:
    """A PNG tile as an RGBA array (4, rows, cols): grey or RGB tiles get a full alpha band."""
    import warnings

    from rasterio.errors import NotGeoreferencedWarning
    from rasterio.io import MemoryFile

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)  # tiles carry no georeference
        with MemoryFile(content) as memfile, memfile.open() as src:
            bands = src.read()
    if bands.shape[0] == 4:
        return bands.astype("uint8")
    rgb = np.repeat(bands[:1], 3, axis=0) if bands.shape[0] < 3 else bands[:3]
    alpha = np.full((1, *rgb.shape[1:]), 255, "uint8")
    return np.concatenate([rgb.astype("uint8"), alpha])


def tiles_dataset(data: dict[str, np.ndarray], days: list[date], grid: Grid) -> xr.Dataset:
    """Wrap the per-variable arrays (time, y, x) into a dataset with pixel-centre RD
    coordinates and the CRS recorded.
    """
    res = grid.resolution
    x = grid.west + res * (np.arange(grid.width) + 0.5)
    y = grid.north - res * (np.arange(grid.height) + 0.5)
    crs = CRS.from_user_input(CRS_RD)
    grid_mapping = {**crs.to_cf(), "spatial_ref": crs.to_wkt()}
    ds = xr.Dataset(
        {
            name: (
                ("time", "y", "x"),
                values,
                {
                    "long_name": LONG_NAMES[name],
                    "units": "1",
                    "grid_mapping": "spatial_ref",
                    "comment": "portal map tiles, stretched for display; 0 where no scene",
                },
            )
            for name, values in data.items()
        },
        coords={
            "time": pd.to_datetime([d.isoformat() for d in days]),
            "y": y,
            "x": x,
            "spatial_ref": ((), 0, grid_mapping),
        },
    )
    ds["time"].attrs["long_name"] = "acquisition day (UTC)"
    ds["x"].attrs.update(standard_name="projection_x_coordinate", units="m")
    ds["y"].attrs.update(standard_name="projection_y_coordinate", units="m")
    return ds
