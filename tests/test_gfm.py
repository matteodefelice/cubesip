"""GFM driver, offline: small local GeoTIFFs on the Equi7 Europe grid stand in for the GFM
tiles, and a fake STAC search lists them.

Two tiles split the geohash cell down the middle. Pass 1 has one scene on each tile; pass 2
does not cover the cell (all nodata); pass 3 covers only the west tile, with some flood. A
decoy item on the North America grid (a footprint wrapped around the antimeridian) must be
ignored.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import rasterio
from pyproj import CRS
from rasterio.transform import from_origin

import cubesip
from cubesip.config import Config
from cubesip.drivers import EmptyResultError, gfm
from cubesip.geohash import bbox as decode_bbox
from cubesip.request import Request

GEOHASH = "ezp8qk"  # south of Valencia, Spain
EU_WKT = CRS.from_epsg(27704).to_wkt()  # WGS 84 / Equi7 Europe
NA_WKT = CRS.from_epsg(27705).to_wkt()  # WGS 84 / Equi7 North America
PASS1 = "2024-10-30T06:00:00Z"
PASS1B = "2024-10-30T06:00:25Z"
PASS2 = "2024-10-31T17:30:00Z"
PASS3 = "2024-11-01T06:00:00Z"
RES = gfm.RESOLUTION


def _write(path: Path, bounds: tuple[float, ...], fill: int, flood_cols: int = 0) -> str:
    """A uint8 GeoTIFF on the tile's bounds filled with ``fill``; the first ``flood_cols``
    columns are set to 1.
    """
    width = round((bounds[2] - bounds[0]) / RES)
    height = round((bounds[3] - bounds[1]) / RES)
    data = np.full((height, width), fill, "uint8")
    data[:, :flood_cols] = 1
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=1,
        dtype="uint8",
        nodata=255,
        crs=CRS.from_wkt(EU_WKT),
        transform=from_origin(bounds[0], bounds[3], RES, RES),
    ) as dst:
        dst.write(data, 1)
    return str(path)


def _feature(item_id: str, when: str, tile: str, bounds, wkt: str, assets: dict) -> dict:
    return {
        "id": item_id,
        "properties": {
            "datetime": when,
            "Equi7Tile": tile,
            "proj:bbox": list(bounds),
            "proj:wkt2": wkt,
        },
        "assets": {k: {"href": v} for k, v in assets.items()},
    }


@pytest.fixture
def features(tmp_path: Path) -> list[dict]:
    """The fake catalogue: tiles split at the middle of the cell, on whole kilometres."""
    grid = gfm.output_grid(decode_bbox(GEOHASH), EU_WKT)
    mid = round((grid.west + grid.east) / 2, -3)
    south, north = grid.south - 2000, grid.north + 2000
    west_tile = (grid.west - 2000 - grid.west % 1000, south, mid, north)
    east_tile = (mid, south, grid.east + 2000 - grid.east % 1000, north)
    folder = tmp_path / "tiles"
    folder.mkdir()

    def item(name, when, tile, bounds, flood=0, water=0, flood_cols=0, nodata=False):
        assets = {}
        for layer in gfm.VARIABLES:
            fill = 255 if nodata and layer not in gfm.STATIC else 0
            if layer == "ensemble_water_extent" and not nodata:
                fill = water
            if layer == "reference_water_mask":
                fill = 2 if tile.endswith("W") else 1
            cols = flood_cols if layer == "ensemble_flood_extent" else 0
            assets[layer] = _write(folder / f"{name}_{layer}.tif", bounds, fill, cols)
        return _feature(name, when, tile, bounds, EU_WKT, assets)

    feats = [
        item("p1_west", PASS1, "EU020M_W", west_tile),
        item("p1_east", PASS1B, "EU020M_E", east_tile, water=1),
        item("p2_west", PASS2, "EU020M_W", west_tile, nodata=True),
        item("p3_west", PASS3, "EU020M_W", west_tile, flood_cols=3),
    ]
    decoy = (3600000, 7800000, 3900000, 8100000)
    feats.append(_feature("na_decoy", PASS1, "NA020M_E036N078T3", decoy, NA_WKT, {}))
    return feats


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch, features: list[dict]) -> list:
    """Replace the STAC search by the fake catalogue; returns the list of searches made."""
    calls = []

    def fake_pages(box, time):
        calls.append((box, time))
        feats = features
        if time is not None:
            start = pd.Timestamp(f"{time.start}T00:00:00Z")
            end = pd.Timestamp(f"{time.end}T23:59:59Z")
            feats = [f for f in feats if start <= pd.Timestamp(f["properties"]["datetime"]) <= end]
        yield sorted(feats, key=lambda f: f["properties"]["datetime"], reverse=True)

    monkeypatch.setattr(gfm, "search_pages", fake_pages)
    return calls


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(data_dir=tmp_path / "data", manifest=tmp_path / "manifest.csv")


def _request(**kw) -> dict:
    base = {
        "driver": "gfm",
        "dataset": "GFM",
        "variables": ["ensemble_flood_extent", "ensemble_water_extent"],
        "geohash": GEOHASH,
        "time": {"start": "2024-10-29", "end": "2024-11-02"},
    }
    return {**base, **kw}


# -- validate -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"dataset": "GFM2"}, "one dataset"),
        ({"variables": ["flood"]}, "unknown GFM layers"),
        ({"time": None}, "give a time range"),
        ({"variables": ["reference_water_mask"]}, "time=null"),
        ({"options": {"resolution": 10}}, "not supported"),
    ],
)
def test_validate_refuses(config: Config, changes: dict, message: str) -> None:
    driver = gfm.GfmDriver(config)
    with pytest.raises(ValueError, match=message):
        driver.validate(Request.model_validate(_request(**changes)))


def test_dataset_key_is_case_insensitive(config: Config) -> None:
    driver = gfm.GfmDriver(config)
    assert driver.dataset_key(" gfm ") == "GFM"
    driver.validate(Request.model_validate(_request(dataset="gfm")))


# -- helpers ------------------------------------------------------------------------------


def _item(item_id: str, when: str) -> gfm.Item:
    return gfm.Item(item_id, pd.Timestamp(when), "EU020M_X", (0, 0, 1, 1), EU_WKT, {})


def test_group_passes_joins_consecutive_scenes() -> None:
    items = [
        _item("c", "2024-01-02T06:00:00"),
        _item("a", "2024-01-01T06:00:00"),
        _item("b", "2024-01-01T06:00:25"),
        _item("d", "2024-01-02T17:00:00"),
    ]
    passes = gfm.group_passes(items)
    assert [[i.id for i in p] for p in passes] == [["a", "b"], ["c"], ["d"]]


def test_parse_item_skips_items_without_projection() -> None:
    assert gfm.parse_item({"id": "x", "properties": {"datetime": PASS1}}) is None


def test_output_grid_is_aligned_with_the_tiles() -> None:
    grid = gfm.output_grid(decode_bbox(GEOHASH), EU_WKT)
    for edge in grid.bounds:
        assert edge % RES == pytest.approx(0)
    assert grid.width > 10 and grid.height > 10


# -- check and run ------------------------------------------------------------------------


def test_check_reports_grid_and_passes(config: Config, offline) -> None:
    report = cubesip.check(_request(), config)
    assert report.ok, report.summary()
    assert report.dataset.crs == "EPSG:27704"
    assert any("3 Sentinel-1 pass(es)" in note for note in report.warnings)
    assert report.size.method == "estimate"


def test_run_merges_scenes_and_drops_empty_passes(config: Config, offline, tmp_path) -> None:
    result = cubesip.run(_request(target_dir=str(tmp_path / "out")), config)
    ds = result.dataset
    assert ds["ensemble_flood_extent"].dims == ("time", "y", "x")
    times = pd.DatetimeIndex(ds["time"].values)
    assert list(times) == [pd.Timestamp("2024-10-30T06:00:00"), pd.Timestamp(PASS3[:-1])]
    flood = ds["ensemble_flood_extent"].values
    water = ds["ensemble_water_extent"].values
    # pass 1: both halves observed, water only on the east tile
    assert (flood[0] == 0).all()
    assert (water[0] == 0).any() and (water[0] == 1).any()
    # pass 3: west tile only, east half nodata
    assert (flood[1] == 255).any() and (flood[1] == 0).any()
    assert ds["ensemble_flood_extent"].attrs["gfm_nodata"] == 255
    assert ds["ensemble_flood_extent"].dtype == np.uint8
    assert result.manifest_rows[0]["crs"] == "EPSG:27704"
    assert "na_decoy" not in ds.attrs["source_items"]
    assert "p2_west" not in ds.attrs["source_items"]
    child = _request(geohash=GEOHASH + "k", target_dir=str(tmp_path / "out"))
    assert cubesip.run(child, config).from_cache


def test_reference_water_mask_has_no_time(config: Config, offline, tmp_path) -> None:
    request = _request(
        variables=["ensemble_flood_extent", "reference_water_mask"], target_dir=str(tmp_path)
    )
    ds = cubesip.run(request, config).dataset
    assert ds["reference_water_mask"].dims == ("y", "x")
    assert set(np.unique(ds["reference_water_mask"].values)) == {1, 2}


def test_reference_water_mask_alone_is_static(config: Config, offline, tmp_path) -> None:
    request = _request(variables=["reference_water_mask"], time=None, target_dir=str(tmp_path))
    ds = cubesip.run(request, config).dataset
    assert "time" not in ds.dims
    assert (ds["reference_water_mask"].values != 255).all()
    assert offline[-1][1] is None


def test_no_valid_pass_is_empty(config: Config, offline, tmp_path) -> None:
    request = _request(time={"start": "2024-10-31", "end": "2024-10-31"}, target_dir=str(tmp_path))
    with pytest.raises(EmptyResultError):
        cubesip.run(request, config)
    assert not list(tmp_path.glob("*.nc"))


def test_no_items_is_empty(config: Config, offline, tmp_path) -> None:
    request = _request(time={"start": "2020-01-01", "end": "2020-01-31"}, target_dir=str(tmp_path))
    with pytest.raises(EmptyResultError):
        cubesip.run(request, config)
