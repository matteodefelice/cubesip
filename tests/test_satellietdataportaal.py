"""Satellietdataportaal driver, offline: a fake STAC search returns items shaped like the
portal's (WMTS links per scene), and a fake WMTS serves RGBA tiles computed from the tile
grid, so the tests can check where every pixel lands.
"""

from __future__ import annotations

import io
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import rasterio
from pydantic import SecretStr

import cubesip
from cubesip import api, checker
from cubesip.config import Config, SatellietdataportaalConfig
from cubesip.drivers import DatasetNotFoundError
from cubesip.drivers import satellietdataportaal as sdp
from cubesip.spatial import native_crs

GEOHASH = "u178kdc"  # Utrecht centre, x 136756-136851 m in RD
SPLIT = 136800.0  # scene "a" only has data west of this RD x
SERVICE = "https://wmts.satellietdataportaal.nl/wmts/SuperView-NEO-2025-5-{}/service"


def _item(item_id: str, when: str, gsd: float = 0.3, products=("RGB", "IRG")) -> dict:
    """A STAC item as the portal sends it: zip assets and one WMTS link per product."""
    names = {"RGB": "RGB", "IRG": "NRG"}
    links = [
        {
            "rel": "wmts",
            "type": "image/png",
            "href": SERVICE.format(p),
            "title": f"{item_id} in {p} visualization",
            "wmts:layer": f"{item_id}_30cm_RD_8bit_{names[p]}_Utrecht",
        }
        for p in products
    ]
    return {
        "id": item_id,
        "properties": {"datetime": when},
        "links": [{"rel": "self", "href": "http://api.satellietdataportaal.nl/v2/stac//x"}, *links],
        "assets": {
            "30cm_BGRN_11bit_SVNEO": {"type": "application/zip", "gsd": gsd},
            "120cm_BGRN_11bit_SVNEO": {"type": "application/zip", "gsd": 4 * gsd},
        },
    }


ITEMS = [
    _item("a", "2025-05-31 10:15:00.000Z"),
    _item("b", "2025-05-31 10:16:00.000Z"),
    _item("c", "2025-06-10 10:00:00.000Z"),
    _item("rgb_only", "2025-06-20 10:00:00.000Z", products=("RGB",)),
]
# Band values per scene: RGB tiles hold (column code, row code, 10*scene); IRG tiles hold
# (100 + scene, column code, row code). Codes are the global tile-grid pixel index mod 251.
SCENE_NO = {"a": 1, "b": 2, "c": 3, "rgb_only": 4}


def fake_tile(layer: sdp.Layer, level: int, row: int, col: int) -> np.ndarray:
    """An RGBA tile computed from the tile grid; scene "a" is transparent east of SPLIT."""
    scene = layer.name.split("_30cm")[0]
    no = SCENE_NO[scene]
    res = sdp.level_resolution(level)
    px = col * 256 + np.arange(256)[None, :].repeat(256, 0)
    py = row * 256 + np.arange(256)[:, None].repeat(256, 1)
    alpha = np.full((256, 256), 255, "uint8")
    if scene == "a":
        x = sdp.TILE_ORIGIN[0] + (px + 0.5) * res
        alpha[x >= SPLIT] = 0
    if "_RGB_" in layer.name:
        bands = [px % 251, py % 251, np.full((256, 256), 10 * no)]
    else:
        bands = [np.full((256, 256), 100 + no), px % 251, py % 251]
    return np.stack([*(b.astype("uint8") for b in bands), alpha])


@pytest.fixture
def driver(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> sdp.SatellietdataportaalDriver:
    config = Config(
        manifest=tmp_path / "manifest.csv",
        data_dir=tmp_path / "data",
        satellietdataportaal=SatellietdataportaalConfig(username="u", password=SecretStr("p")),
    )
    drv = sdp.SatellietdataportaalDriver(config)

    def fake_search(collection: str, box, start: date, end: date) -> list[dict]:
        if collection != "SuperView-NEO_Nederland":
            raise DatasetNotFoundError(f"no collection {collection}")
        return [
            i for i in ITEMS if start <= date.fromisoformat(i["properties"]["datetime"][:10]) <= end
        ]

    drv.tiles_read = []  # type: ignore[attr-defined]

    def counting_tile(layer, level, row, col):
        drv.tiles_read.append((layer.name, level, row, col))  # type: ignore[attr-defined]
        return fake_tile(layer, level, row, col)

    monkeypatch.setattr(drv, "search_items", fake_search)
    monkeypatch.setattr(drv, "get_tile", counting_tile)
    monkeypatch.setattr(api, "get_driver", lambda name, cfg: drv)
    monkeypatch.setattr(checker, "get_driver", lambda name, cfg: drv)
    return drv


def _request(tmp_path: Path, **extra) -> dict:
    return {
        "driver": "satellietdataportaal",
        "dataset": "SuperView-NEO_Nederland",
        "variables": ["red", "green", "blue", "nir"],
        "geohash": GEOHASH,
        "time": {"start": "2025-05-01", "end": "2025-06-15"},
        "target_dir": str(tmp_path / "out"),
        **extra,
    }


def _codes(coord: np.ndarray, origin: float, res: float, sign: int) -> np.ndarray:
    """The global tile-grid pixel index of pixel centres, mod 251 (as fake_tile encodes it)."""
    return (np.round(sign * (coord - origin) / res - 0.5).astype(int)) % 251


def test_check_run_and_cache(driver, tmp_path: Path) -> None:
    report = cubesip.check(_request(tmp_path), driver.config)
    assert report.ok, report.summary()
    assert report.dataset.crs == "EPSG:28992"
    assert any("level 14" in w for w in report.warnings)  # 30 cm -> 0.21 m tiles

    result = cubesip.run(_request(tmp_path), driver.config)
    ds = result.dataset
    assert set(ds.data_vars) == {"red", "green", "blue", "nir"}
    assert ds["red"].dims == ("time", "y", "x") and ds["red"].dtype == "uint8"
    assert native_crs(ds) == "EPSG:28992"
    assert [str(t)[:10] for t in ds["time"].values] == ["2025-05-31", "2025-06-10"]
    res = sdp.level_resolution(14)
    assert np.allclose(np.diff(ds["x"].values), res) and np.allclose(np.diff(ds["y"].values), -res)
    assert report.size.nbytes == 4 * ds["red"].size

    # Every pixel holds the values of its own tile-grid position: tiles are placed exactly.
    cols = _codes(ds["x"].values, sdp.TILE_ORIGIN[0], res, 1)
    rows = _codes(ds["y"].values, sdp.TILE_ORIGIN[1], res, -1)
    june = ds.isel(time=1)
    assert (june["red"].values == cols[None, :]).all()
    assert (june["green"].values == rows[:, None]).all()
    assert (june["blue"].values == 30).all() and (june["nir"].values == 103).all()

    # 31 May: scene a (west of SPLIT) wins over b where both have data
    may = ds.isel(time=0)
    west = ds["x"].values < SPLIT
    assert (may["blue"].values[:, west] == 10).all() and (may["blue"].values[:, ~west] == 20).all()
    assert (may["nir"].values[:, west] == 101).all() and (may["nir"].values[:, ~west] == 102).all()
    assert ds.attrs["source_items"].split() == ["a", "b", "c"]
    assert "Netherlands" in ds.attrs["license"]

    child = cubesip.run(_request(tmp_path, geohash=GEOHASH + "k"), driver.config)
    assert child.from_cache and child.path == result.path


def test_reads_only_the_layers_needed(driver, tmp_path: Path) -> None:
    req = _request(tmp_path, variables=["nir", "red"], options={"level": 12})
    ds = cubesip.run(req, driver.config).dataset
    assert {name.split("_8bit_")[1][:3] for name, *_ in driver.tiles_read} == {"NRG"}
    assert {level for _, level, *_ in driver.tiles_read} == {12}
    # red comes from the IRG tiles here (band 2: the column code)
    res = sdp.level_resolution(12)
    cols = _codes(ds["x"].values, sdp.TILE_ORIGIN[0], res, 1)
    assert (ds["red"].isel(time=1).values == cols[None, :]).all()
    # the geohash (about 100 m) fits in one or two 256 px tiles at 0.84 m
    assert len(driver.tiles_read) <= 2 * 3  # at most 2 tiles for each of the 3 scenes


def test_scene_without_irg_layer_skipped(driver, tmp_path: Path) -> None:
    req = _request(tmp_path, variables=["nir"], time={"start": "2025-06-01", "end": "2025-06-30"})
    report = cubesip.check(req, driver.config)
    assert report.ok and any("1 scene(s) skipped" in w for w in report.warnings)
    ds = cubesip.run(req, driver.config).dataset
    assert ds.sizes["time"] == 1


def test_default_level() -> None:
    drv = sdp.SatellietdataportaalDriver(Config(manifest=Path("m.csv")))
    req = cubesip.Request.from_json(_request(Path(".")))

    def level(gsd):
        return drv.level(req, [sdp.Scene("s", date(2025, 1, 1), gsd, {})])

    assert (level(0.3), level(0.5), level(1.2), level(None)) == (14, 13, 12, 14)
    assert sdp.level_resolution(14) == pytest.approx(0.21)


def test_errors(driver, tmp_path: Path) -> None:
    assert not cubesip.check(_request(tmp_path, dataset="nope"), driver.config).ok
    report = cubesip.check(
        _request(tmp_path, time={"start": "2024-01-01", "end": "2024-12-31"}), driver.config
    )
    assert not report.ok and "no SuperView-NEO_Nederland scenes" in report.error
    for bad in (
        {"variables": ["swir"]},
        {"time": None},
        {"options": {"level": 17}},
        {"options": {"level": 13.5}},
        {"options": {"asset": "x"}},
    ):
        assert not cubesip.check(_request(tmp_path, **bad), driver.config).ok


def test_parse_portal_item() -> None:
    """The links of a real item, as printed by the catalogue script."""
    item = {
        "id": "20230707_105751_SVNEO-02",
        "properties": {"datetime": "2023-07-07 10:57:51.000Z"},
        "links": [
            {
                "rel": "xyz",
                "href": "https://tiles1.geoserve.eu/tileserver/SuperView-NEO/x/{z}/{x}/{y}",
            },
            {
                "rel": "wmts",
                "type": "image/png",
                "href": "https://wmts.satellietdataportaal.nl/wmts/SuperView-NEO-2023-7-IRG/service",
                "title": "20230707_105751_SVNEO-02 in IRG visualization",
                "wmts:layer": "20230707_105751_SVNEO-02_30cm_RD_8bit_NRG_Mantgum",
            },
            {
                "rel": "wmts",
                "type": "image/png",
                "href": "https://wmts.satellietdataportaal.nl/wmts/SuperView-NEO-2023-7-RGB/service",
                "title": "20230707_105751_SVNEO-02 in RGB visualization",
                "wmts:layer": "20230707_105751_SVNEO-02_30cm_RD_8bit_RGB_Mantgum",
            },
        ],
        "assets": {"30cm_RGB_8bit_SVNEO": {"gsd": 0.3}, "120cm_BGRN_11bit_SVNEO": {"gsd": 1.2}},
    }
    scene = sdp.parse_item(item)
    assert scene.day == date(2023, 7, 7) and scene.gsd == 0.3
    assert scene.layers["IRG"].name.endswith("_NRG_Mantgum")
    assert scene.layers["RGB"].service.endswith("SuperView-NEO-2023-7-RGB/service")
    assert sdp.parse_item({**item, "links": item["links"][:1]}) is None


def test_get_tile_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """GetTile is sent without a login, with the zero-padded level and the RD matrix set."""
    png = io.BytesIO()
    data = np.zeros((4, 256, 256), "uint8")
    data[:, :10] = 7
    with rasterio.MemoryFile() as mem:
        with mem.open(driver="PNG", width=256, height=256, count=4, dtype="uint8") as dst:
            dst.write(data)
        png.write(mem.read())
    calls = []

    class Response:
        status_code = 200
        headers = {"Content-Type": "image/png"}
        content = png.getvalue()

        def raise_for_status(self) -> None:
            pass

    def fake_get(url, params=None, **kwargs):
        calls.append((url, params, kwargs))
        return Response()

    monkeypatch.setattr(sdp.requests, "get", fake_get)
    drv = sdp.SatellietdataportaalDriver(Config(manifest=Path("m.csv")))
    tile = drv.get_tile(sdp.Layer("http://wmts.example/service", "L"), 9, 3, 4)
    assert tile.shape == (4, 256, 256) and tile[3, 0, 0] == 7 and tile[3, 20, 0] == 0
    url, params, kwargs = calls[0]
    assert url == "https://wmts.example/service" and "auth" not in kwargs
    assert params["TILEMATRIX"] == "09" and params["TILEMATRIXSET"] == "EPSG:28992"
    assert (params["TILEROW"], params["TILECOL"], params["LAYER"]) == (3, 4, "L")


def test_decode_rgb_png_gets_alpha() -> None:
    with rasterio.MemoryFile() as mem:
        with mem.open(driver="PNG", width=4, height=4, count=3, dtype="uint8") as dst:
            dst.write(np.full((3, 4, 4), 5, "uint8"))
        tile = sdp.decode_png(mem.read())
    assert tile.shape == (4, 4, 4) and (tile[3] == 255).all() and (tile[0] == 5).all()


def test_login_only_over_https_to_the_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    drv = sdp.SatellietdataportaalDriver(
        Config(
            manifest=tmp_path / "m.csv",
            satellietdataportaal=SatellietdataportaalConfig(
                username="u", password=SecretStr("test-pw-123")
            ),
        )
    )
    sent = []

    class Response:
        def __init__(self, status: int) -> None:
            self.status_code = status

        def raise_for_status(self) -> None:
            pass

        def json(self):
            return {"collections": []}

    status = [200]
    monkeypatch.setattr(
        drv.session(),
        "request",
        lambda method, url, **k: sent.append(url) or Response(status[0]),
    )
    drv._send("GET", "http://api.satellietdataportaal.nl/v2/stac//collections")
    assert sent == ["https://api.satellietdataportaal.nl/v2/stac//collections"]
    with pytest.raises(ValueError, match="another host"):
        drv._send("GET", "https://evil.example/next")
    status[0] = 401
    with pytest.raises(PermissionError, match="refused the login") as exc:
        drv.list_collections()
    assert "test-pw-123" not in str(exc.value)
    status[0] = 403
    with pytest.raises(PermissionError, match="no access"):
        drv.list_collections()


def test_missing_login(tmp_path: Path) -> None:
    drv = sdp.SatellietdataportaalDriver(Config(manifest=tmp_path / "m.csv"))
    with pytest.raises(PermissionError, match="username"):
        drv.session()


@pytest.mark.parametrize("empty", [[], None, {"type": "FeatureCollection", "features": None}])
def test_search_without_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, empty) -> None:
    """A search with no results may come back as a list or null, not a FeatureCollection."""
    config = Config(
        manifest=tmp_path / "m.csv",
        satellietdataportaal=SatellietdataportaalConfig(username="u", password=SecretStr("p")),
    )
    drv = sdp.SatellietdataportaalDriver(config)
    monkeypatch.setattr(
        drv, "_send", lambda method, url, **kw: {"id": "c"} if method == "GET" else empty
    )
    monkeypatch.setattr(checker, "get_driver", lambda name, cfg: drv)
    box = cubesip.geohash.bbox(GEOHASH)
    assert drv.search_items("c", box, date(2025, 6, 1), date(2025, 6, 30)) == []
    report = cubesip.check(_request(tmp_path, dataset="c"), config)
    assert not report.ok and "no c scenes" in report.error
