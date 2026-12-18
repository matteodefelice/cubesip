"""sentinelhub driver, offline: a fake Sentinel Hub answers the catalogue and Process API calls.

The fake collection is a global daily uint8 band ``SSM`` on the 1/112° grid. Each pixel's value
is the day of the month, except on the 2nd of each month, when the whole cell is nodata (255),
as on a day without a Sentinel-1 pass.
"""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from rasterio.transform import from_bounds

import cubesip
from cubesip.config import Config, SentinelHubConfig
from cubesip.drivers import DatasetNotFoundError, EmptyResultError, sentinelhub
from cubesip.geohash import bbox as decode_bbox

SSM_UUID = "870b5ab7-e33d-4cf8-a30a-bab11d3c8101"
SSM = f"byoc-{SSM_UUID}"
OTHER = "byoc-11111111-2222-3333-4444-555555555555"
GEOHASH = "u0947"  # Beauce, France
NODATA_DAY = 2

COLLECTION = {
    "id": SSM,
    "title": "ssm_global_1km_daily_v2",
    "summaries": {
        "eo:bands": [{"name": "SSM"}],
        "raster:bands": [{"data_type": "uint8", "nodata": 255}],
    },
}


class FakeResponse:
    def __init__(self, status: int, payload=None, content: bytes = b"") -> None:
        self.status_code = status
        self._payload = payload
        self.content = content
        self.text = json.dumps(payload) if payload is not None else ""

    def json(self):
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


class FakeSentinelHub:
    """Answers GET collection, POST catalogue search (distinct dates, 10 per page) and POST
    process (tar with a GeoTIFF and the dates). Records the calls.
    """

    def __init__(self, days: list[str]) -> None:
        self.days = days
        self.calls: list[tuple[str, dict | None]] = []

    def get(self, url, headers=None, timeout=None):
        self.calls.append((url, None))
        collection = url.rsplit("/", 1)[1]
        if collection in (SSM, OTHER):
            return FakeResponse(200, {**COLLECTION, "id": collection})
        return FakeResponse(404, {"code": 404})

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append((url, json))
        if url.endswith("/catalog/1.0.0/search"):
            start, end = (s[:10] for s in json["datetime"].split("/"))
            days = sorted((d for d in self.days if start <= d <= end), reverse=True)
            offset = int(json.get("next", 0))
            page = days[offset : offset + 10]
            context = {"returned": len(page)}
            if offset + 10 < len(days):
                context["next"] = str(offset + 10)
            return FakeResponse(200, {"features": page, "context": context})
        if url.endswith("/process"):
            return FakeResponse(200, content=self._process(json))
        return FakeResponse(404, {})

    def _process(self, body: dict) -> bytes:
        rng = body["input"]["data"][0]["dataFilter"]["timeRange"]
        days = sorted(
            (d for d in self.days if rng["from"][:10] <= d <= rng["to"][:10]), reverse=True
        )
        width, height = body["output"]["width"], body["output"]["height"]
        bands = []
        for day in days:
            value = 255 if int(day[8:]) == NODATA_DAY else int(day[8:])
            bands.append(np.full((height, width), value, "uint8"))
        data = np.stack(bands) if bands else np.full((1, height, width), 255, "uint8")
        tiff = io.BytesIO()
        with rasterio.open(
            tiff,
            "w",
            driver="GTiff",
            width=width,
            height=height,
            count=data.shape[0],
            dtype="uint8",
            crs="EPSG:4326",
            transform=from_bounds(*body["input"]["bounds"]["bbox"], width, height),
        ) as dst:
            dst.write(data)
        userdata = {"dates": [f"{d}T00:00:00Z" for d in days]}
        out = io.BytesIO()
        with tarfile.open(fileobj=out, mode="w") as tar:
            for name, payload in [
                ("default.tif", tiff.getvalue()),
                ("userdata.json", json.dumps(userdata).encode()),
            ]:
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
        return out.getvalue()


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeSentinelHub:
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range("2024-06-01", "2024-07-31")]
    server = FakeSentinelHub(days)
    monkeypatch.setattr(sentinelhub, "requests", server)
    monkeypatch.setattr(sentinelhub.SentinelHubDriver, "token", lambda self, refresh=False: "t")
    return server


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(manifest=tmp_path / "manifest.csv", data_dir=tmp_path / "data")


def _request(**extra) -> dict:
    return {
        "driver": "sentinelhub",
        "dataset": "ssm_global_1km_daily_v2",
        "variables": ["SSM"],
        "geohash": GEOHASH,
        "time": {"start": "2024-06-01", "end": "2024-06-30"},
        **extra,
    }


@pytest.mark.parametrize(
    "dataset", ["ssm_global_1km_daily_v2", "SSM_GLOBAL_1KM_DAILY_V2", SSM_UUID, SSM, f" {SSM} "]
)
def test_dataset_key(config: Config, dataset: str) -> None:
    driver = sentinelhub.SentinelHubDriver(config)
    assert driver.dataset_key(dataset) == SSM
    assert driver.file_slug(SSM) == "ssm-global-1km-daily-v2"
    assert driver.file_slug(OTHER) == "byoc-11111111"


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"dataset": "SENTINEL2_L2A"}, "BYOC collection id"),
        ({"time": None}, "give a time range"),
        ({"options": {"resolution": 0.01}}, "leave out the resolution"),
        ({"dataset": OTHER}, "options.resolution"),
        ({"dataset": OTHER, "options": {"resolution": -1}}, "options.resolution"),
        ({"options": {"max_cloud_cover": 10}}, "not supported"),
        ({"geohash": "u"}, "cubesip.split"),
    ],
)
def test_validate_refuses(config: Config, extra: dict, message: str) -> None:
    driver = sentinelhub.SentinelHubDriver(config)
    with pytest.raises(ValueError, match=message):
        driver.validate(cubesip.Request.from_json(_request(**extra)))


def test_output_grid_is_native_and_covers_the_cell() -> None:
    box = decode_bbox(GEOHASH)
    grid = sentinelhub.output_grid(box, 1 / 112)
    west, south, east, north = grid.bbox
    assert west <= box.west and south <= box.south and east >= box.east and north >= box.north
    assert east - west < box.east - box.west + 2 / 112
    for edge in grid.bbox:
        assert abs(edge * 112 - round(edge * 112)) < 1e-6
    assert np.allclose((grid.lon * 112) % 1, 0.5)
    assert np.allclose((grid.lat * 112) % 1, 0.5)


def test_evalscript() -> None:
    script = sentinelhub.evalscript(["SSM", "UNC"], 255, "UINT8")
    assert 'const VARS = ["SSM", "UNC"];' in script
    assert 'mosaicking: "ORBIT"' in script
    assert "const NODATA = 255;" in script
    assert "const NODATA = NaN;" in sentinelhub.evalscript(["x"], float("nan"), "FLOAT32")


def test_check(config: Config, fake) -> None:
    report = cubesip.check(_request(), config)
    assert report.ok, report.summary()
    assert report.dataset.crs == "EPSG:4326"
    assert any("30 day(s)" in note for note in report.warnings)
    grid = sentinelhub.output_grid(decode_bbox(GEOHASH), 1 / 112)
    assert report.size.nbytes == grid.width * grid.height * 30
    assert report.size.method == "exact"


def test_check_missing_band_and_collection(config: Config, fake) -> None:
    report = cubesip.check(_request(variables=["SSM", "UNC"]), config)
    assert not report.ok and "UNC" in report.error
    missing = "byoc-99999999-2222-3333-4444-555555555555"
    report = cubesip.check(_request(dataset=missing, options={"resolution": 0.01}), config)
    assert not report.ok and "not found" in report.error


def test_run(config: Config, fake, tmp_path: Path) -> None:
    result = cubesip.run(_request(target_dir=str(tmp_path / "out")), config)
    ds = result.dataset
    assert ds["SSM"].dims == ("time", "lat", "lon")
    assert ds["SSM"].dtype == np.uint8
    times = pd.DatetimeIndex(ds["time"].values)
    assert len(times) == 30 and times.is_monotonic_increasing
    assert times[0] == pd.Timestamp("2024-06-01")
    values = ds["SSM"].values
    assert (values[0] == 1).all() and (values[1] == 255).all() and (values[29] == 30).all()
    assert ds["SSM"].attrs["nodata"] == 255
    assert "0.5" in ds["SSM"].attrs["comment"]
    assert result.manifest_rows[0]["crs"] == "EPSG:4326"
    assert result.path.name.startswith(f"sentinelhub_ssm-global-1km-daily-v2_{GEOHASH}_")
    process_calls = [c for c in fake.calls if c[0].endswith("/process")]
    assert len(process_calls) == 1
    body = process_calls[0][1]
    assert body["input"]["data"][0]["type"] == SSM
    assert body["output"]["width"] == ds.sizes["lon"]
    child = _request(geohash=GEOHASH + "b", target_dir=str(tmp_path / "out"))
    assert cubesip.run(child, config).from_cache


def test_long_periods_are_split(config: Config, fake, monkeypatch, tmp_path: Path) -> None:
    grid = sentinelhub.output_grid(decode_bbox(GEOHASH), 1 / 112)
    monkeypatch.setattr(sentinelhub, "MAX_RESPONSE_BYTES", grid.width * grid.height * 25)
    request = _request(time={"start": "2024-06-01", "end": "2024-07-31"}, target_dir=str(tmp_path))
    ds = cubesip.run(request, config).dataset
    assert len([c for c in fake.calls if c[0].endswith("/process")]) == 3
    times = pd.DatetimeIndex(ds["time"].values)
    assert len(times) == 61 and times.is_monotonic_increasing and times.is_unique
    assert (ds["SSM"].sel(time="2024-07-31").values == 31).all()


def test_unknown_collection_with_resolution(config: Config, fake, tmp_path: Path) -> None:
    request = _request(dataset=OTHER, options={"resolution": 1 / 336}, target_dir=str(tmp_path))
    ds = cubesip.run(request, config).dataset
    small = cubesip.run(_request(target_dir=str(tmp_path / "ssm")), config).dataset
    assert ds.sizes["lon"] > 2 * small.sizes["lon"]
    assert "comment" not in ds["SSM"].attrs


def test_no_days_is_empty(config: Config, fake, tmp_path: Path) -> None:
    request = _request(time={"start": "2020-01-01", "end": "2020-01-31"}, target_dir=str(tmp_path))
    with pytest.raises(EmptyResultError):
        cubesip.run(request, config)
    assert not list(tmp_path.glob("*.nc"))


def test_only_nodata_is_empty(config: Config, fake, tmp_path: Path) -> None:
    request = _request(time={"start": "2024-06-02", "end": "2024-06-02"}, target_dir=str(tmp_path))
    with pytest.raises(EmptyResultError):
        cubesip.run(request, config)


def test_missing_collection(config: Config, fake) -> None:
    driver = sentinelhub.SentinelHubDriver(config)
    with pytest.raises(DatasetNotFoundError):
        driver.collection("byoc-99999999-2222-3333-4444-555555555555")


def test_token_needs_client_or_cdse_openeo(config: Config) -> None:
    other = config.model_copy(
        update={"openeo": config.openeo.model_copy(update={"url": "https://openeo.example"})}
    )
    with pytest.raises(PermissionError, match="client_id"):
        sentinelhub.SentinelHubDriver(other).token()


def test_token_from_oauth_client(config: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    seen = {}

    class Fake:
        @staticmethod
        def post(url, data=None, timeout=None):
            seen.update(url=url, data=data)
            return FakeResponse(200, {"access_token": "abc"})

    monkeypatch.setattr(sentinelhub, "requests", Fake)
    cfg = config.model_copy(
        update={"sentinelhub": SentinelHubConfig(client_id="id", client_secret="secret")}
    )
    assert sentinelhub.SentinelHubDriver(cfg).token() == "abc"
    assert seen["data"]["grant_type"] == "client_credentials"
    assert seen["url"].startswith("https://identity.dataspace.copernicus.eu/")
