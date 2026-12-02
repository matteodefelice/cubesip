"""Aqueduct driver, offline: small maps with WRI's file names, 0.1 degree pixels over lon 0-10,
lat 50-55, stand in for the global ones. West of 2 E is sea (nodata), north of 54 N is dry
land (0), elsewhere the depth is rp / 100 + 0.001 * column, so a misplaced window or a mixed-up
return period shows up.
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
from cubesip.drivers import DatasetNotFoundError, EmptyResultError, aqueduct
from cubesip.drivers.aqueduct import AqueductDriver, parse_dataset
from cubesip.request import Request

WEST, NORTH, RES, WIDTH, HEIGHT = 0.0, 55.0, 0.1, 100, 50
NODATA = -9999.0
RIVER = "riverine/rcp8p5/NorESM1-M/2050"
COAST = "coastal/historical/nosub"
LAND = gh.encode(52.5, 5.0, precision=3)  # u15 inside the maps, all wet
SEA = gh.encode(52.5, 0.5, precision=4)


def _depth(rp: float) -> np.ndarray:
    data = np.tile((rp / 100 + 0.001 * np.arange(WIDTH)).astype("float32"), (HEIGHT, 1))
    data[:10, :] = 0  # north of 54 N: dry
    data[:, :20] = NODATA  # west of 2 E: sea
    return data


@pytest.fixture
def maps_dir(tmp_path: Path) -> Path:
    """The maps of RIVER and COAST, under WRI's file names."""
    folder = tmp_path / "maps"
    folder.mkdir()
    for dataset in (RIVER, COAST):
        maps = parse_dataset(dataset)
        for variable, rp in zip(maps.variables, maps.periods, strict=True):
            with rasterio.open(
                folder / maps.file_name(variable),
                "w",
                driver="GTiff",
                width=WIDTH,
                height=HEIGHT,
                count=1,
                dtype="float32",
                nodata=NODATA,
                crs="EPSG:4326",
                transform=from_origin(WEST, NORTH, RES, RES),
            ) as dst:
                dst.write(_depth(rp), 1)
    return folder


@pytest.fixture
def offline(monkeypatch: pytest.MonkeyPatch, maps_dir: Path) -> Path:
    monkeypatch.setattr(aqueduct, "BASE_URL", str(maps_dir))
    return maps_dir


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(manifest=tmp_path / "manifest.csv", data_dir=tmp_path / "data")


def _request(**extra) -> dict:
    return {
        "driver": "aqueduct",
        "dataset": RIVER,
        "variables": ["rp10", "rp100"],
        "geohash": LAND,
        "time": None,
        **extra,
    }


# -- dataset names --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dataset", "key"),
    [
        ("riverine/historical", "riverine/historical"),
        ("River/Baseline/", "riverine/historical"),
        ("riverine/rcp85/noresm1-m/2050", "riverine/rcp8p5/NorESM1-M/2050"),
        ("coastal/historical/nosub", "coastal/historical/nosub"),
        ("coast/hist/WTSUB/2080", "coastal/historical/wtsub/2080"),
        ("coastal/rcp4.5/wtsub/2030", "coastal/rcp4p5/wtsub/2030/p95"),
        ("coastal/rcp8p5/nosub/2050/p05", "coastal/rcp8p5/nosub/2050/p5"),
    ],
)
def test_parse_dataset(dataset: str, key: str) -> None:
    assert parse_dataset(dataset).key == key


@pytest.mark.parametrize(
    ("dataset", "message"),
    [
        ("pluvial/historical", "not an Aqueduct floods dataset"),
        ("riverine", "not an Aqueduct floods dataset"),
        ("riverine/historical/1980", "takes no model or year"),
        ("riverine/rcp8p5/2050", "riverine/rcp8p5/<GCM>/<year>"),
        ("riverine/rcp8p5/CESM/2050", "unknown GCM"),
        ("riverine/rcp8p5/NorESM1-M/2040", "2030, 2050, 2080"),
        ("coastal/rcp8p5/2050", "subsidence setting"),
        ("coastal/historical/nosub/2050", "has no year"),
        ("coastal/rcp8p5/wtsub", "coastal/rcp8p5/wtsub/<year>"),
        ("coastal/rcp8p5/wtsub/2050/p99", "percentile"),
    ],
)
def test_parse_dataset_refuses(dataset: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        parse_dataset(dataset)


@pytest.mark.parametrize(
    ("dataset", "variable", "file_name"),
    [
        ("riverine/historical", "rp2", "inunriver_historical_000000000WATCH_1980_rp00002.tif"),
        (
            "riverine/rcp4p5/MIROC-ESM-CHEM/2080",
            "rp1000",
            "inunriver_rcp4p5_MIROC-ESM-CHEM_2080_rp01000.tif",
        ),
        (RIVER, "rp100", "inunriver_rcp8p5_00000NorESM1-M_2050_rp00100.tif"),
        (COAST, "rp1_5", "inuncoast_historical_nosub_hist_rp0001_5.tif"),
        ("coastal/historical/wtsub/2030", "rp250", "inuncoast_historical_wtsub_2030_rp0250_0.tif"),
        ("coastal/rcp4p5/nosub/2050", "rp10", "inuncoast_rcp4p5_nosub_2050_rp0010_0.tif"),
        (
            "coastal/rcp8p5/wtsub/2080/p50",
            "rp500",
            "inuncoast_rcp8p5_wtsub_2080_rp0500_0_perc_50.tif",
        ),
        ("coastal/rcp8p5/wtsub/2080/p5", "rp2", "inuncoast_rcp8p5_wtsub_2080_rp0002_0_perc_05.tif"),
    ],
)
def test_file_names(dataset: str, variable: str, file_name: str) -> None:
    assert parse_dataset(dataset).file_name(variable) == file_name


def test_variables() -> None:
    assert parse_dataset(RIVER).variables[0] == "rp2"
    assert parse_dataset(COAST).variables[:2] == ["rp1_5", "rp2"]
    assert aqueduct.return_period("rp1_5") == 1.5
    with pytest.raises(ValueError, match="not a return period"):
        aqueduct.return_period("depth")


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ({"time": {"start": "2050-01-01", "end": "2050-12-31"}}, "time=null"),
        ({"variables": ["rp1_5"]}, "no return period"),  # coastal only
        ({"variables": ["rp20"]}, "no return period"),
        ({"variables": ["band_1"]}, "not a return period"),
        ({"options": {"percentile": "p50"}}, "options not supported"),
    ],
)
def test_validate_refuses(config: Config, extra: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        AqueductDriver(config).validate(Request(**_request(**extra)))


def test_file_slug_keeps_every_part(config: Config) -> None:
    driver = AqueductDriver(config)
    assert driver.file_slug(RIVER) == "riverine-rcp8p5-NorESM1-M-2050"


# -- grid -----------------------------------------------------------------------------------


def test_cell_grid_snaps_outwards_and_clips() -> None:
    transform = from_origin(WEST, NORTH, RES, RES)
    grid = aqueduct.cell_grid(
        gh.BBox(west=4.95, south=52.0, east=5.3, north=52.55), transform, WIDTH, HEIGHT, "EPSG:4326"
    )
    assert (grid.col0, grid.col1, grid.row0, grid.row1) == (49, 53, 24, 30)
    edge = aqueduct.cell_grid(
        gh.BBox(west=9.5, south=54.5, east=11, north=56), transform, WIDTH, HEIGHT, "EPSG:4326"
    )
    assert (edge.col0, edge.col1, edge.row0, edge.row1) == (95, 100, 0, 5)
    with pytest.raises(EmptyResultError):
        aqueduct.cell_grid(
            gh.BBox(west=20, south=0, east=21, north=1), transform, WIDTH, HEIGHT, "EPSG:4326"
        )


# -- check and run --------------------------------------------------------------------------


def test_check(config: Config, offline) -> None:
    report = cubesip.check(_request(), config)
    assert report.ok, report
    assert report.dataset.dataset == RIVER
    assert report.dataset.crs == "EPSG:4326"
    grid = AqueductDriver(config).grid(Request(**_request()))
    assert report.size.nbytes == grid.width * grid.height * 4 * 2


def test_run(config: Config, offline) -> None:
    result = cubesip.run(_request(), config)
    ds = result.dataset.load()
    assert list(ds.data_vars) == ["rp10", "rp100"]
    assert ds["rp100"].dtype == np.float32
    box = gh.bbox(LAND)
    assert ds.lon.min() - RES / 2 <= box.west and ds.lon.max() + RES / 2 >= box.east
    assert ds.lat.min() - RES / 2 <= box.south and ds.lat.max() + RES / 2 >= box.north
    columns = np.round((ds.lon.values - WEST) / RES - 0.5).astype(int)
    assert np.allclose(ds["rp100"].isel(lat=0), 1 + 0.001 * columns)
    assert np.allclose(ds["rp10"].isel(lat=0), 0.1 + 0.001 * columns)
    assert ds["rp100"].attrs["units"] == "m"
    assert ds["rp100"].attrs["return_period_years"] == 100
    assert cubesip.spatial.native_crs(ds) == "EPSG:4326"
    assert result.path.name.startswith(f"aqueduct_riverine-rcp8p5-NorESM1-M-2050_{LAND}_static_")
    attrs = xr.open_dataset(result.path).attrs
    assert attrs["cubesip_dataset"] == RIVER
    assert attrs["source_files"].splitlines() == [
        f"{offline}/inunriver_rcp8p5_00000NorESM1-M_2050_rp00010.tif",
        f"{offline}/inunriver_rcp8p5_00000NorESM1-M_2050_rp00100.tif",
    ]
    result.dataset.close()

    again = cubesip.run(_request(geohash=LAND + "b", variables=["rp100"]), config)
    assert again.from_cache and again.path == result.path
    again.dataset.close()


def test_dry_land_is_zero_and_sea_is_nan(config: Config, offline) -> None:
    # SEA is a level-4 cell around 0.5 E, all west of 2 E: an all-NaN cell raises.
    with pytest.raises(EmptyResultError, match="no data"):
        cubesip.run(_request(geohash=SEA), config)
    # a cell straddling 2 E and 54 N has sea, dry land and flooded pixels
    coast = gh.encode(54.0, 2.0, precision=3)
    depth = cubesip.run(_request(geohash=coast, dataset=COAST, variables=["rp1_5"]), config)
    values = depth.dataset["rp1_5"].load()
    sea, dry = values.lon < 2, values.lat > 54
    assert values.where(sea, drop=True).isnull().all()
    assert (values.where(~sea & dry, drop=True) == 0).all()
    assert (values.where(~sea & ~dry, drop=True) > 0).all()
    depth.dataset.close()


def test_missing_map(config: Config, offline) -> None:
    report = cubesip.check(_request(dataset="riverine/historical"), config)
    assert not report.ok
    assert "cannot open Aqueduct map" in report.error


# -- over HTTP ------------------------------------------------------------------------------


@pytest.fixture
def served(maps_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """The maps folder served over HTTP with range requests, in its own process."""
    server = subprocess.Popen(
        [sys.executable, str(Path(__file__).with_name("range_server.py")), str(maps_dir)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        url = f"http://127.0.0.1:{int(server.stdout.readline())}"
        monkeypatch.setattr(aqueduct, "BASE_URL", url)
        yield url
    finally:
        server.kill()
        server.wait()


def test_run_over_http(config: Config, served: str) -> None:
    result = cubesip.run(_request(variables=["rp1000"]), config)
    assert float(result.dataset["rp1000"].min()) > 10
    assert xr.open_dataset(result.path).attrs["cubesip_backend"] == served
    result.dataset.close()
    with pytest.raises(DatasetNotFoundError):
        AqueductDriver(config).header("inunriver_historical_000000000WATCH_1980_rp00002.tif")
