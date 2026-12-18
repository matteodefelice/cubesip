"""sentinelhub driver: Sentinel Hub BYOC collections on the Copernicus Data Space Ecosystem.

Many Copernicus Land Monitoring Service (CLMS) products are served on CDSE only as Sentinel Hub
"Bring Your Own COG" (BYOC) collections, not as openEO collections: for example the global
1 km daily surface soil moisture from Sentinel-1 (SSM v2). This driver reads them with the
Sentinel Hub Process API (https://sh.dataspace.copernicus.eu): one request returns every day
of a period over the geohash cell as a multi-band GeoTIFF, plus the date of each band.

- dataset: a BYOC collection id, written ``byoc-<uuid>`` or ``<uuid>``, or the name of a known
  collection (``ssm_global_1km_daily_v2``). Collection ids are listed on each product page of
  https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/clms.html
- variables: band names (the catalogue's ``eo:bands``, e.g. ``SSM``).
- time: the days to retrieve. One time step per day with data (the collection's own dates);
  days where the cell was not observed are kept, all nodata.
- options: ``resolution``, the pixel size in degrees, only for collections not in KNOWN (their
  grid cannot be read from the API). Pixels are aligned on whole multiples of it from
  -180 / 90, as for the CLMS global products.
- grid: EPSG:4326 at the collection's native pixel size, edges snapped outwards to the native
  pixel grid, so no value is resampled. The Process API returns at most 2500 x 2500 pixels:
  larger cells are refused (use ``cubesip.split``).
- auth: the ``sentinelhub`` config section: a Sentinel Hub OAuth client (client_id /
  client_secret, from https://shapps.dataspace.copernicus.eu/dashboard). Without one, the login
  of the ``openeo`` section is reused, which works when it points at CDSE.

Values are returned as stored (``units: DN``), e.g. SSM as uint8 with 0.5 % per step and 255
for nodata; the scale is written in each variable's ``comment``. Each download costs Sentinel
Hub processing units from the CDSE account's monthly quota.
"""

from __future__ import annotations

import io
import json
import logging
import math
import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import xarray as xr

from cubesip.config import CDSE_URL
from cubesip.drivers._raster import MAX_IN_MEMORY_BYTES, grid_coords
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

TIMEOUT_S = 300
PAGE_LIMIT = 100
MAX_PAGES = 200  # 20000 dates
MAX_PIXELS = 2500  # Process API limit, per side
# Bytes returned by one Process API call; longer periods are split into several calls.
MAX_RESPONSE_BYTES = 100_000_000
MAX_DATES_PER_CALL = 366
CRS = "EPSG:4326"
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")

SAMPLE_TYPES = {
    "uint8": ("UINT8", "uint8"),
    "uint16": ("UINT16", "uint16"),
    "int16": ("INT16", "int16"),
    "float32": ("FLOAT32", "float32"),
}


@dataclass(frozen=True)
class Known:
    """A BYOC collection whose grid and meaning cubesip knows."""

    name: str
    uuid: str
    resolution: float  # degrees
    title: str
    comments: dict[str, str]


KNOWN = {
    k.name: k
    for k in [
        Known(
            name="ssm_global_1km_daily_v2",
            uuid="870b5ab7-e33d-4cf8-a30a-bab11d3c8101",
            resolution=1 / 112,
            title="CLMS Surface Soil Moisture 2015-present (raster 1 km), global, daily, v2",
            comments={
                "SSM": "surface soil moisture, % of saturation = value * 0.5 "
                "(0-200 valid); 255 is nodata (no Sentinel-1 pass, water, frozen soil...)",
            },
        ),
    ]
}
_KNOWN_BY_UUID = {k.uuid: k for k in KNOWN.values()}


@dataclass(frozen=True)
class Grid:
    """The output grid: pixel indices from -180 (columns) and 90 (rows) at ``resolution``."""

    col0: int
    row0: int
    width: int
    height: int
    resolution: float

    @property
    def bbox(self) -> list[float]:
        """[west, south, east, north] in degrees, on pixel edges."""
        res = self.resolution
        return [
            -180 + self.col0 * res,
            90 - (self.row0 + self.height) * res,
            -180 + (self.col0 + self.width) * res,
            90 - self.row0 * res,
        ]

    @property
    def lon(self) -> np.ndarray:
        """Pixel-centre longitudes."""
        return -180 + (self.col0 + np.arange(self.width) + 0.5) * self.resolution

    @property
    def lat(self) -> np.ndarray:
        """Pixel-centre latitudes, north to south."""
        return 90 - (self.row0 + np.arange(self.height) + 0.5) * self.resolution


def output_grid(box: BBox, resolution: float) -> Grid:
    """The native pixels that cover the geohash box (edges snapped outwards)."""
    res = resolution
    col0 = max(math.floor(round((box.west + 180) / res, 6)), 0)
    col1 = min(math.ceil(round((box.east + 180) / res, 6)), round(360 / res))
    row0 = max(math.floor(round((90 - box.north) / res, 6)), 0)
    row1 = min(math.ceil(round((90 - box.south) / res, 6)), round(180 / res))
    return Grid(col0, row0, col1 - col0, row1 - row0, res)


def collection_type(dataset: str) -> str:
    """``byoc-<uuid>`` for a uuid, ``byoc-<uuid>`` or known name; ValueError otherwise."""
    text = dataset.strip().lower()
    if text in KNOWN:
        return f"byoc-{KNOWN[text].uuid}"
    uuid = text.removeprefix("byoc-")
    if _UUID.fullmatch(uuid):
        return f"byoc-{uuid}"
    raise ValueError(
        f"sentinelhub dataset must be a BYOC collection id (byoc-<uuid> or <uuid>) or one of "
        f"{sorted(KNOWN)}; got {dataset!r}"
    )


def known(dataset_key: str) -> Known | None:
    """The KNOWN entry of a dataset key (``byoc-<uuid>``), if any."""
    return _KNOWN_BY_UUID.get(dataset_key.removeprefix("byoc-"))


def evalscript(variables: list[str], nodata: float | int, sample_type: str) -> str:
    """Return every day (ORBIT mosaicking: one scene per day for BYOC) and every variable as
    bands day by day, raw values (DN), nodata where dataMask is 0; the dates of the bands go to
    the ``userdata`` output.
    """
    nodata_js = "NaN" if isinstance(nodata, float) and math.isnan(nodata) else repr(nodata)
    return f"""//VERSION=3
const VARS = {json.dumps(variables)};
const NODATA = {nodata_js};
function setup() {{
  return {{
    input: [{{bands: VARS.concat(["dataMask"]), units: "DN"}}],
    output: {{id: "default", bands: 1, sampleType: "{sample_type}"}},
    mosaicking: "ORBIT"
  }};
}}
function updateOutput(outputs, collection) {{
  outputs.default.bands = Math.max(collection.scenes.length, 1) * VARS.length;
}}
function updateOutputMetadata(scenes, inputMetadata, outputMetadata) {{
  outputMetadata.userData = {{dates: scenes.orbits.map(o => o.dateFrom)}};
}}
function evaluatePixel(samples) {{
  const out = [];
  for (const s of samples) for (const v of VARS) out.push(s.dataMask ? s[v] : NODATA);
  return out;
}}
"""


class SentinelHubDriver(Driver):
    name = "sentinelhub"
    supported_options = frozenset({"resolution"})
    max_request_bytes = MAX_IN_MEMORY_BYTES

    def __init__(self, config) -> None:
        """Set up the driver; the token, collection metadata and date lists are cached."""
        super().__init__(config)
        self._token: str | None = None
        self._collections: dict[str, dict] = {}
        self._dates: dict[tuple, list[str]] = {}

    @property
    def section(self):
        """The ``sentinelhub`` config section."""
        return self.config.sentinelhub

    @property
    def backend_url(self) -> str:
        """The Sentinel Hub API root."""
        return self.section.url.rstrip("/")

    def dataset_key(self, dataset: str) -> str:
        """``byoc-<uuid>``, whichever way the collection was written."""
        return collection_type(dataset)

    def file_slug(self, dataset_key: str) -> str:
        """The known name of the collection, else ``byoc-`` and the first part of the uuid."""
        entry = known(dataset_key)
        return entry.name.replace("_", "-") if entry else dataset_key[:13]

    def resolution(self, request: Request) -> float:
        """Native pixel size in degrees, from KNOWN or the ``resolution`` option."""
        entry = known(self.dataset_key(request.dataset))
        if entry is not None:
            return entry.resolution
        return float(request.options["resolution"])

    def grid(self, request: Request) -> Grid:
        """The output grid over the request's cell."""
        return output_grid(request.bbox, self.resolution(request))

    def validate(self, request: Request) -> None:
        """Refuse an invalid collection id, a missing time range, a missing or needless
        ``resolution``, and a cell larger than one Process API call.
        """
        super().validate(request)
        key = self.dataset_key(request.dataset)  # ValueError for a bad id
        if request.time is None:
            raise ValueError("sentinelhub collections change with time: give a time range")
        entry = known(key)
        if entry is not None and "resolution" in request.options:
            raise ValueError(
                f"{entry.name} has a known native grid ({entry.resolution:.8g}°): "
                "leave out the resolution option"
            )
        if entry is None:
            res = request.options.get("resolution")
            if not isinstance(res, int | float) or isinstance(res, bool) or res <= 0:
                raise ValueError(
                    f"{key} is not one of the known collections {sorted(KNOWN)}: give its "
                    "native pixel size in degrees as options.resolution, e.g. 0.0089285714 "
                    "(1/112) for the CLMS 1 km global grid"
                )
        grid = self.grid(request)
        if max(grid.width, grid.height) > MAX_PIXELS:
            raise ValueError(
                f"the cell is {grid.width} x {grid.height} pixels; the Sentinel Hub Process API "
                f"returns at most {MAX_PIXELS} per side: use a longer geohash or cubesip.split()"
            )

    # -- authentication ---------------------------------------------------------------

    def token(self, refresh: bool = False) -> str:
        """An access token for Sentinel Hub: from the section's OAuth client, else from the
        openeo section's CDSE login. Never logged or put in messages.
        """
        if self._token is not None and not refresh:
            return self._token
        section = self.section
        if section.client_id and section.client_secret is not None:
            response = requests.post(
                section.token_url,
                data={
                    "grant_type": "client_credentials",
                    "client_id": section.client_id,
                    "client_secret": section.client_secret.get_secret_value(),
                },
                timeout=60,
            )
            if response.status_code in (400, 401, 403):
                raise PermissionError(
                    f"sentinelhub: the OAuth client was refused ({response.status_code})"
                )
            response.raise_for_status()
            self._token = response.json()["access_token"]
            return self._token
        if self.config.openeo.url.rstrip("/") != CDSE_URL:
            raise PermissionError(
                "sentinelhub: set sentinelhub.client_id / client_secret (a Sentinel Hub OAuth "
                "client from https://shapps.dataspace.copernicus.eu/dashboard), or point the "
                f"openeo section at CDSE ({CDSE_URL}) to reuse its login"
            )
        from cubesip.drivers.openeo import OpenEODriver

        connection = OpenEODriver(self.config).connection(authenticate=True)
        bearer = getattr(connection.auth, "bearer", "") or ""
        method, _, token = bearer.partition("/")
        if method != "oidc" or not token:
            raise PermissionError(
                "sentinelhub: the openeo login is not an OIDC login (basic auth?); set "
                "sentinelhub.client_id / client_secret instead"
            )
        self._token = token.rpartition("/")[2]
        return self._token

    def _post(self, path: str, body: dict, accept: str = "*/*"):
        """POST to the API, logging in again once when the token has expired."""
        url = f"{self.backend_url}{path}"
        for attempt in range(2):
            headers = {"Authorization": f"Bearer {self.token(refresh=attempt > 0)}"}
            headers["Accept"] = accept
            response = requests.post(url, json=body, headers=headers, timeout=TIMEOUT_S)
            if response.status_code != 401:
                break
        if response.status_code in (401, 403):
            raise PermissionError(f"sentinelhub: access refused ({response.status_code})")
        return response

    # -- catalogue --------------------------------------------------------------------

    def collection(self, dataset_key: str) -> dict:
        """The STAC description of the collection in the Sentinel Hub catalogue."""
        if dataset_key not in self._collections:
            url = f"{self.backend_url}/api/v1/catalog/1.0.0/collections/{dataset_key}"
            response = requests.get(
                url, headers={"Authorization": f"Bearer {self.token()}"}, timeout=60
            )
            if response.status_code == 401:
                response = requests.get(
                    url, headers={"Authorization": f"Bearer {self.token(True)}"}, timeout=60
                )
            if response.status_code == 404:
                raise DatasetNotFoundError(f"Sentinel Hub collection not found: {dataset_key}")
            if response.status_code in (401, 403):
                raise PermissionError(f"sentinelhub: access refused ({response.status_code})")
            response.raise_for_status()
            self._collections[dataset_key] = response.json()
        return self._collections[dataset_key]

    def dates(self, dataset_key: str, box: BBox, time: TimeRange) -> list[str]:
        """The days (YYYY-MM-DD, ascending) with data in the collection over the box."""
        key = (dataset_key, tuple(box), time)
        if key not in self._dates:
            body: dict[str, Any] = {
                "collections": [dataset_key],
                "bbox": list(box),
                "datetime": f"{time.start}T00:00:00Z/{time.end}T23:59:59Z",
                "limit": PAGE_LIMIT,
                "distinct": "date",
            }
            found: set[str] = set()
            for _ in range(MAX_PAGES):
                response = self._post("/api/v1/catalog/1.0.0/search", body)
                if response.status_code == 404:
                    raise DatasetNotFoundError(f"Sentinel Hub collection not found: {dataset_key}")
                response.raise_for_status()
                page = response.json()
                found.update(page.get("features", []))
                nxt = (page.get("context") or {}).get("next")
                if nxt is None:
                    break
                body["next"] = nxt
            self._dates[key] = sorted(found)
        return self._dates[key]

    # -- check ------------------------------------------------------------------------

    def describe(self, request: Request) -> DatasetInfo:
        """List the bands from the catalogue and count the days in the period."""
        key = self.dataset_key(request.dataset)
        meta = self.collection(key)
        available = band_names(meta)
        info = DatasetInfo(
            dataset=key,
            available_variables=available,
            missing_variables=[v for v in request.variables if available and v not in available],
            crs=CRS,
        )
        n = len(self.dates(key, request.bbox, request.time))
        info.notes.append(f"{n} day(s) with data in the period (some may be nodata in the cell)")
        return info

    def estimate_size(self, request: Request) -> SizeEstimate:
        """Pixels times days times variables, at the collection's data type."""
        key = self.dataset_key(request.dataset)
        grid = self.grid(request)
        _, dtype = sample_type(self.collection(key))
        n = len(self.dates(key, request.bbox, request.time))
        nbytes = grid.width * grid.height * n * len(request.variables) * np.dtype(dtype).itemsize
        return SizeEstimate(
            nbytes=nbytes,
            method="exact",
            detail=f"{grid.width}x{grid.height} px, {n} day(s), "
            f"{len(request.variables)} variable(s), {dtype}",
        )

    # -- fetch ------------------------------------------------------------------------

    def fetch(self, request: Request, out_path: Path) -> Path:
        """Download the period in as few Process API calls as fit MAX_RESPONSE_BYTES, stack the
        days and save them as NetCDF.
        """
        key = self.dataset_key(request.dataset)
        meta = self.collection(key)
        grid = self.grid(request)
        stype, dtype = sample_type(meta)
        fill = nodata_value(meta, dtype)
        days = self.dates(key, request.bbox, request.time)
        if not days:
            raise EmptyResultError(f"no {key} data at {request.geohash} in the period")
        per_day = grid.width * grid.height * len(request.variables) * np.dtype(dtype).itemsize
        size = max(1, min(MAX_DATES_PER_CALL, MAX_RESPONSE_BYTES // per_day))
        script = evalscript(list(request.variables), fill, stype)
        times: list[pd.Timestamp] = []
        blocks: list[np.ndarray] = []
        for i in range(0, len(days), size):
            chunk = days[i : i + size]
            log.info("sentinelhub %s: %s to %s over %s", key, chunk[0], chunk[-1], request.geohash)
            body = process_body(key, grid, chunk[0], chunk[-1], script)
            response = self._post("/api/v1/process", body, accept="application/tar")
            if response.status_code == 400:
                raise ValueError(f"sentinelhub refused the request: {error_message(response)}")
            response.raise_for_status()
            when, cube = read_response(response.content, len(request.variables), dtype)
            times += when
            blocks.append(cube)
        cube = np.concatenate(blocks)  # (time, variable, y, x)
        order = np.argsort(pd.DatetimeIndex(times).values, kind="stable")
        index = pd.DatetimeIndex(times)[order]
        keep = ~index.duplicated()
        cube, index = cube[order][keep], index[keep]
        valid = ~np.isnan(cube) if np.issubdtype(cube.dtype, np.floating) else cube != fill
        if not valid.any():
            raise EmptyResultError(f"only nodata for {key} at {request.geohash} in the period")
        ds = to_dataset(cube, index, list(request.variables), grid, fill, known(key))
        attrs = provenance_attrs(request, key, self.backend_url)
        if meta.get("title"):
            attrs["sentinelhub_collection_title"] = meta["title"]
        entry = known(key)
        if entry is not None:
            attrs["title"] = entry.title
        return write_netcdf(ds, out_path, attrs)


# -- helpers ------------------------------------------------------------------------------


def band_names(meta: dict) -> list[str] | None:
    """Band names from the collection's ``eo:bands`` summary, or None when it has none."""
    bands = (meta.get("summaries") or {}).get("eo:bands") or []
    names = [b["name"] for b in bands if isinstance(b, dict) and b.get("name")]
    return names or None


def _raster_band(meta: dict) -> dict:
    bands = (meta.get("summaries") or {}).get("raster:bands") or [{}]
    return bands[0] if isinstance(bands[0], dict) else {}


def sample_type(meta: dict) -> tuple[str, str]:
    """(Process API sampleType, numpy dtype) of the collection's first band (float32 if the
    catalogue does not say).
    """
    data_type = str(_raster_band(meta).get("data_type", "float32")).lower()
    return SAMPLE_TYPES.get(data_type, SAMPLE_TYPES["float32"])


def nodata_value(meta: dict, dtype: str) -> float | int:
    """The collection's nodata value; NaN for floats, the largest value for integers, when the
    catalogue gives none.
    """
    value = _raster_band(meta).get("nodata")
    if np.issubdtype(np.dtype(dtype), np.floating):
        return float("nan") if value is None else float(value)
    return int(np.iinfo(dtype).max if value is None else value)


def process_body(key: str, grid: Grid, first: str, last: str, script: str) -> dict:
    """The Process API request for the grid and the days first to last (inclusive)."""
    return {
        "input": {
            "bounds": {
                "bbox": grid.bbox,
                "properties": {"crs": "http://www.opengis.net/def/crs/EPSG/0/4326"},
            },
            "data": [
                {
                    "type": key,
                    "dataFilter": {
                        "timeRange": {"from": f"{first}T00:00:00Z", "to": f"{last}T23:59:59Z"}
                    },
                    "processing": {"upsampling": "NEAREST", "downsampling": "NEAREST"},
                }
            ],
        },
        "output": {
            "width": grid.width,
            "height": grid.height,
            "responses": [
                {"identifier": "default", "format": {"type": "image/tiff"}},
                {"identifier": "userdata", "format": {"type": "application/json"}},
            ],
        },
        "evalscript": script,
    }


def read_response(content: bytes, n_vars: int, dtype: str) -> tuple[list[pd.Timestamp], np.ndarray]:
    """Unpack the tar answer: the dates (userdata.json) and the GeoTIFF as an array
    (time, variable, y, x).
    """
    from rasterio.io import MemoryFile

    with tarfile.open(fileobj=io.BytesIO(content)) as tar:
        userdata = json.load(tar.extractfile("userdata.json"))
        tiff = tar.extractfile("default.tif").read()
    dates = [pd.Timestamp(d).tz_convert(None) for d in userdata.get("dates", [])]
    with MemoryFile(tiff) as memfile, memfile.open() as src:
        data = src.read().astype(dtype, copy=False)
    if not dates:  # no scene: one band of nodata
        return [], np.empty((0, n_vars, *data.shape[1:]), dtype)
    if data.shape[0] != len(dates) * n_vars:
        raise ValueError(
            f"sentinelhub returned {data.shape[0]} bands for {len(dates)} day(s) x {n_vars} "
            "variable(s)"
        )
    return dates, data.reshape(len(dates), n_vars, *data.shape[1:])


def error_message(response) -> str:
    """The message of a Sentinel Hub error answer."""
    try:
        return response.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return response.text[:300]


def to_dataset(
    cube: np.ndarray,
    times: pd.DatetimeIndex,
    variables: list[str],
    grid: Grid,
    fill: float | int,
    entry: Known | None,
) -> xr.Dataset:
    """Wrap the (time, variable, lat, lon) cube into a dataset with the CRS recorded."""
    data_vars = {}
    for i, name in enumerate(variables):
        attrs: dict[str, Any] = {"grid_mapping": "spatial_ref"}
        if not (isinstance(fill, float) and math.isnan(fill)):
            # Not a _FillValue: that would turn integer bands into floats when read back.
            attrs["nodata"] = fill
        if entry is not None and name in entry.comments:
            attrs["comment"] = entry.comments[name]
        data_vars[name] = (("time", "lat", "lon"), cube[:, i], attrs)
    coords = grid_coords(grid.lon, grid.lat, CRS)
    coords["time"] = ("time", times.values, {"long_name": "day of the data (UTC)"})
    return xr.Dataset(data_vars, coords=coords)
