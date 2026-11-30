"""GFW driver, offline: a fake Data API lists one dataset version whose tiles are small local
GeoTIFFs (10 x 10 degree tiles of 100 x 100 pixels, i.e. 0.1 degree pixels).
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import rasterio
import xarray as xr
from rasterio.transform import from_origin

import cubesip
from cubesip import geohash as gh
from cubesip.config import Config
from cubesip.drivers import DatasetNotFoundError, gfw
from cubesip.request import Request

GEOHASH = "u0p"  # lon 9.84-11.25, lat 45.0-46.41: crosses the tile edge at 10 E
NAME, VERSION = "fake_tree_cover_loss", "v1.2"
GRID = "10/100"


def _tile_values(tile_id: str) -> np.ndarray:
    """50N_010E holds loss year code (col % 25) + 1, so a misplaced window shows up, and its
    first row is nodata; the other tiles hold code 5 (2005) everywhere.
    """
    if tile_id != "50N_010E":
        return np.full((100, 100), 5, "uint8")
    values = np.tile((np.arange(100) % 25 + 1).astype("uint8"), (100, 1))
    values[0] = 0
    return values


def _feature(tile_id: str, west: float, north: float, size: int = 10) -> dict:
    return {
        "type": "Feature",
        "properties": {
            "extent": [west, north - size, west + size, north],
            "name": f"/vsis3/gfw-data-lake/{NAME}/{VERSION}/raster/epsg-4326/{tile_id}.tif",
            "bands": [{"data_type": "uint8", "no_data": 0.0}],
        },
    }


ASSETS = {
    # asset id: (grid, pixel meaning)
    "a-year-100": (GRID, "year"),
    "a-year-50": ("10/50", "year"),
    "a-percent-50": ("10/50", "percent"),
}
TILES = {"50N_000E": (0, 50), "50N_010E": (10, 50), "60N_000E": (0, 60)}


def fake_api(path: str, **params) -> dict:
    """Answers of the Data API for the fake dataset."""
    if path == f"/dataset/{NAME}/latest":
        return {"dataset": NAME, "version": VERSION}
    if path == f"/dataset/{NAME}/{VERSION}":
        assets = [
            [
                "Raster tile set",
                f"s3://gfw-data-lake/{NAME}/{VERSION}/raster/epsg-4326/{grid}/{pm}/geotiff/"
                "{tile_id}.tif",
                asset_id,
            ]
            for asset_id, (grid, pm) in ASSETS.items()
        ]
        assets.append(["COG", f"s3://gfw-data-lake/{NAME}/{VERSION}/cog/year.tif", "cog"])
        assets.append(["Raster tile set", "s3://x/raster/epsg-3857/zoom_3/year/x.png", "web"])
        return {"dataset": NAME, "version": VERSION, "assets": assets}
    if path.endswith("/tiles_info"):
        return {"features": [_feature(t, *corner) for t, corner in TILES.items()]}
    if path == "/asset/a-year-100/metadata":
        rows = [{"value": v, "meaning": 2000 + v} for v in range(1, 26)]
        return {"bands": [{"pixel_meaning": "year", "values_table": {"rows": rows}}]}
    if path.endswith("/metadata"):
        return {"bands": [{"unit": "%"}]}
    raise DatasetNotFoundError(f"not found on the fake API: {path}")


@pytest.fixture
def tiles_dir(tmp_path: Path) -> Path:
    """The year tiles of grid 10/100 as local GeoTIFFs named <tile_id>.tif."""
    folder = tmp_path / "tiles"
    folder.mkdir()
    for tile_id, (west, north) in TILES.items():
        with rasterio.open(
            folder / f"{tile_id}.tif",
            "w",
            driver="GTiff",
            width=100,
            height=100,
            count=1,
            dtype="uint8",
            nodata=0,
            crs="EPSG:4326",
            transform=from_origin(west, north, 0.1, 0.1),
        ) as dst:
            dst.write(_tile_values(tile_id), 1)
    return folder


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(
        manifest=tmp_path / "manifest.csv",
        data_dir=tmp_path / "data",
        gfw={"api_key": "test-key"},
    )


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch, tiles_dir: Path) -> list[str]:
    """Route the Data API to fake_api and tile downloads to the local files. Returns the list
    of tiles asked for.
    """
    asked: list[str] = []

    def signed_url(self, dataset_key, grid, pixel_meaning, tile_id):
        assert (dataset_key, grid, pixel_meaning) == (f"{NAME}/{VERSION}", GRID, "year")
        asked.append(tile_id)
        return str(tiles_dir / f"{tile_id}.tif")

    monkeypatch.setattr(gfw, "api_get", fake_api)
    monkeypatch.setattr(gfw.GfwDriver, "signed_url", signed_url)
    return asked


def _request(**extra) -> dict:
    return {
        "driver": "gfw",
        "dataset": NAME,
        "variables": ["year"],
        "geohash": GEOHASH,
        "time": None,
        **extra,
    }


# -- request handling ---------------------------------------------------------------------


def test_split_dataset() -> None:
    assert gfw.split_dataset("umd_tree_cover_loss") == ("umd_tree_cover_loss", "latest")
    assert gfw.split_dataset(" umd_tree_cover_loss/v1.12/ ") == ("umd_tree_cover_loss", "v1.12")
    with pytest.raises(ValueError, match="not a GFW dataset id"):
        gfw.split_dataset("https://data-api.globalforestwatch.org/dataset/x")
    with pytest.raises(ValueError, match="not a GFW version"):
        gfw.split_dataset("umd_tree_cover_loss/2024")


def test_dataset_key_resolves_latest(config: Config, offline) -> None:
    driver = gfw.GfwDriver(config)
    assert driver.dataset_key(NAME) == f"{NAME}/{VERSION}"
    assert driver.dataset_key(f"{NAME}/latest") == f"{NAME}/{VERSION}"
    assert driver.dataset_key(f"{NAME}/v1.1") == f"{NAME}/v1.1"


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"time": {"start": "2020-01-01", "end": "2020-12-31"}}, "time=null"),
        ({"options": {"grid": "zoom_3"}}, "options.grid"),
        ({"options": {"decode": "yes"}}, "options.decode"),
        ({"options": {"resolution": 30}}, "options not supported"),
    ],
)
def test_validate_refuses(config: Config, extra: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        gfw.GfwDriver(config).validate(Request.model_validate(_request(**extra)))


def test_tile_sets_skip_cogs_and_web_tiles(config: Config, offline) -> None:
    driver = gfw.GfwDriver(config)
    sets = driver.tile_sets(f"{NAME}/{VERSION}")
    assert {(s.grid, s.pixel_meaning) for s in sets} == set(ASSETS.values())
    assert driver.pixel_meanings(f"{NAME}/{VERSION}") == ["percent", "year"]


def test_choose_grid(config: Config, offline) -> None:
    driver = gfw.GfwDriver(config)
    choose = driver.choose_grid
    assert choose(Request.model_validate(_request())) == GRID  # finest
    both = _request(variables=["year", "percent"])
    assert choose(Request.model_validate(both)) == "10/50"
    assert choose(Request.model_validate(_request(options={"grid": "10/50"}))) == "10/50"
    with pytest.raises(ValueError, match="grids that do: \\['10/50'\\]"):
        choose(Request.model_validate({**both, "options": {"grid": GRID}}))


def test_default_grid_is_the_native_30m_one(config: Config, monkeypatch) -> None:
    driver = gfw.GfwDriver(config)
    key = f"{NAME}/{VERSION}"
    driver._tile_sets[key] = [
        gfw.TileSet("year", "10/100000", "a"),
        gfw.TileSet("year", "10/40000", "b"),
    ]
    monkeypatch.setattr(driver, "dataset_key", lambda dataset: key)
    assert driver.choose_grid(Request.model_validate(_request())) == "10/40000"


def test_output_grid_and_tile_pixels() -> None:
    grid = gfw.output_grid(gh.bbox(GEOHASH), 0.1)
    # lon 9.84375 -> col 1898 (9.8), 11.25 -> 1913 (11.3); lat 46.40625 -> row 435, 45 -> 450
    assert (grid.col0, grid.col1, grid.row0, grid.row1) == (1898, 1913, 435, 450)
    west = gfw.Tile(0, 40, 10, 50, "50N_000E")
    east = gfw.Tile(10, 40, 20, 50, "50N_010E")
    north = gfw.Tile(0, 50, 10, 60, "60N_000E")
    assert gfw.tile_pixels(west, grid) == ((slice(0, 15), slice(0, 2)), (35, 98), 30)
    assert gfw.tile_pixels(east, grid) == ((slice(0, 15), slice(2, 15)), (35, 0), 195)
    assert gfw.tile_pixels(north, grid)[2] == 0


# -- check and run ------------------------------------------------------------------------


def test_check(config: Config, offline) -> None:
    report = cubesip.check(_request(), config)
    assert report.ok, report
    assert report.dataset.dataset == f"{NAME}/{VERSION}"
    # 15 x 15 pixels, decoded years are uint16
    assert report.size.nbytes == 15 * 15 * 2
    raw = cubesip.check(_request(options={"decode": False}), config)
    assert raw.size.nbytes == 15 * 15


def test_run_mosaics_and_decodes(config: Config, offline, tmp_path: Path) -> None:
    result = cubesip.run(_request(), config)
    assert sorted(offline) == ["50N_000E", "50N_010E"]  # 60N_000E is not touched
    year = result.dataset["year"].load()
    assert year.dtype == np.uint16
    assert year.shape == (15, 15)
    assert np.allclose(year.lon[[0, -1]], [9.85, 11.25])
    assert np.allclose(year.lat[[0, -1]], [46.45, 45.05])
    # west of 10 E: code 5 -> 2005
    assert (year.values[:, :2] == 2005).all()
    # east of 10 E: tile column c holds code (c % 25) + 1
    expected = 2000 + (np.arange(13) % 25 + 1)
    assert (year.values[:, 2:] == expected).all()
    assert result.path.name.startswith("gfw_fake-tree-cover-loss-v1-2_u0p_static_")
    assert cubesip.spatial.native_crs(result.dataset) == "EPSG:4326"
    attrs = xr.open_dataset(result.path).attrs
    assert attrs["cubesip_dataset"] == f"{NAME}/{VERSION}"
    assert attrs["gfw_grid"] == GRID
    assert attrs["source_tiles"] == "year:50N_000E\nyear:50N_010E"
    result.dataset.close()

    again = cubesip.run(_request(geohash=GEOHASH + "b"), config)
    assert again.from_cache
    assert again.path == result.path
    again.dataset.close()


def test_run_keeps_raw_values(config: Config, offline) -> None:
    result = cubesip.run(_request(options={"decode": False}), config)
    year = result.dataset["year"].load()
    assert year.dtype == np.uint8
    assert (year.values[:, :2] == 5).all()
    assert year.attrs["gfw_nodata"] == 0
    result.dataset.close()


def test_nodata_and_missing_tiles_become_zero(config: Config, offline) -> None:
    # u0z spans lat 49.2-50.6, lon 9.8-11.3: four tiles, of which 60N_010E does not exist.
    year = cubesip.run(_request(geohash="u0z"), config).dataset["year"].load()
    assert sorted(offline) == ["50N_000E", "50N_010E", "60N_000E"]
    north, east = year.lat > 50, year.lon > 10
    assert (year.where(north & ~east, drop=True) == 2005).all()  # 60N_000E holds code 5
    assert (year.where(north & east, drop=True) == 0).all()  # no tile
    assert (year.sel(lat=49.95, method="nearest").where(east, drop=True) == 0).all()  # nodata
    assert (year.where((year.lat < 49.9) & east, drop=True) > 2000).all()


def test_tile_index_is_kept(config: Config, offline) -> None:
    driver = gfw.GfwDriver(config)
    driver.layer(f"{NAME}/{VERSION}", GRID, "year")
    files = list((config.data_dir / "_index").glob("gfw_*.csv"))
    assert [f.name for f in files] == ["gfw_fake_tree_cover_loss_v1.2_10_100_year.csv"]
    tiles, dtype, nodata = gfw.read_index_csv(files[0])
    assert (len(tiles), dtype, nodata) == (3, "uint8", 0.0)


def test_unknown_dataset(config: Config, offline) -> None:
    report = cubesip.check(_request(dataset="no_such_dataset"), config)
    assert not report.ok
    assert "not found" in report.error


# -- API key and signed URLs --------------------------------------------------------------


def test_api_key_from_config_or_env(tmp_path: Path, monkeypatch) -> None:
    bare = Config(manifest=tmp_path / "m.csv")
    monkeypatch.delenv(gfw.API_KEY_ENV, raising=False)
    with pytest.raises(PermissionError, match="GFW API key"):
        gfw.GfwDriver(bare).api_key()
    monkeypatch.setenv(gfw.API_KEY_ENV, "from-env")
    assert gfw.GfwDriver(bare).api_key() == "from-env"
    keyed = Config(manifest=tmp_path / "m.csv", gfw={"api_key": "from-config"})
    assert gfw.GfwDriver(keyed).api_key() == "from-config"
    assert "from-config" not in repr(keyed)


class _Response:
    def __init__(self, status: int, location: str = "", message: str = "") -> None:
        self.status_code = status
        self.headers = {"Location": location} if location else {}
        self._message = message
        self.text = message

    def json(self) -> dict:
        return {"status": "failed", "message": self._message}


def test_signed_url(config: Config, monkeypatch) -> None:
    calls = []

    def fake_get(url, params, headers, allow_redirects, timeout):
        calls.append((url, params, headers, allow_redirects))
        return _Response(307, location="https://s3.example/50N_010E.tif?Signature=x")

    monkeypatch.setattr(gfw.requests, "get", fake_get)
    url = gfw.GfwDriver(config).signed_url(f"{NAME}/{VERSION}", GRID, "year", "50N_010E")
    assert url == "https://s3.example/50N_010E.tif?Signature=x"
    assert calls == [
        (
            f"{gfw.API_URL}/dataset/{NAME}/{VERSION}/download/geotiff",
            {"grid": GRID, "tile_id": "50N_010E", "pixel_meaning": "year"},
            {"x-api-key": "test-key"},
            False,
        )
    ]


def test_signed_url_refused(config: Config, monkeypatch) -> None:
    monkeypatch.setattr(
        gfw.requests, "get", lambda *a, **k: _Response(403, message="missing valid API key")
    )
    with pytest.raises(PermissionError, match="missing valid API key"):
        gfw.GfwDriver(config).signed_url(f"{NAME}/{VERSION}", GRID, "year", "50N_010E")


@pytest.fixture
def served(tiles_dir: Path) -> Iterator[str]:
    """The tiles folder served over HTTP with range requests, in its own process."""
    server = subprocess.Popen(
        [sys.executable, str(Path(__file__).with_name("range_server.py")), str(tiles_dir)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        yield f"http://127.0.0.1:{int(server.stdout.readline())}"
    finally:
        server.kill()
        server.wait()


def test_read_tiles_over_http_with_signed_urls(served: str) -> None:
    """Signed S3 URLs carry a query string and refuse HEAD requests; GDAL must still read
    a window from them.
    """
    grid = gfw.output_grid(gh.bbox(GEOHASH), 0.1)
    tile = gfw.Tile(10, 40, 20, 50, "50N_010E")
    url = f"{served}/50N_010E.tif?X-Amz-Signature=abc&X-Amz-Expires=600"
    [(_, block, (rows, cols))] = list(gfw.read_tiles([tile], grid, lambda t: url))
    assert block.shape == (15, 13)
    assert (rows, cols) == (slice(0, 15), slice(2, 15))
    assert (block == np.arange(13) % 25 + 1).all()


# -- values -------------------------------------------------------------------------------


def test_numeric_values_table() -> None:
    assert gfw.numeric_values_table({"rows": [{"value": 1, "meaning": 2001}]}) == {1: 2001}
    assert gfw.numeric_values_table({"rows": [{"value": 1, "meaning": "low"}]}) == {}
    assert gfw.numeric_values_table(None) == {}


def test_decode_date_conf() -> None:
    raw = xr.DataArray(np.array([[0, 20001, 33653, 40365]], dtype="uint16"), dims=("lat", "lon"))
    date, confidence = gfw.decode_date_conf(raw)
    assert date.name == "alert_date"
    assert np.isnat(date.values[0, 0])
    assert str(date.values[0, 1])[:10] == "2015-01-01"
    assert str(date.values[0, 2])[:10] == "2024-12-31"  # 3653 days after 2014-12-31
    assert str(date.values[0, 3])[:10] == "2015-12-31"
    assert confidence.values.tolist() == [[0, 2, 3, 4]]
