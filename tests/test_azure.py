"""Writing outputs to Azure Blob Storage (target_dir: az://...), with an in-memory fake account."""

from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError
from test_api import FakeDriver, config, request_dict  # noqa: F401  (fixtures)

import cubesip
from cubesip import azure_storage
from cubesip.azure_storage import AzureStorage, join_uri, split_uri
from cubesip.config import AzureConfig, Config, load_config
from cubesip.manifest import Manifest
from cubesip.request import Request

TARGET = "az://test/my_folder"


class FakeBlob:
    def __init__(self, store: dict, container: str, name: str) -> None:
        self.store, self.key = store, (container, name)

    def upload_blob(self, data, overwrite: bool = False) -> None:
        assert overwrite
        self.store[self.key] = data.read()

    def exists(self) -> bool:
        return self.key in self.store

    def get_blob_properties(self) -> SimpleNamespace:
        return SimpleNamespace(size=len(self.store[self.key]))

    def download_blob(self) -> SimpleNamespace:
        self.store["downloads"] = self.store.get("downloads", 0) + 1
        return SimpleNamespace(readinto=lambda handle: handle.write(self.store[self.key]))


class FakeService:
    def __init__(self) -> None:
        self.store: dict = {}

    def get_blob_client(self, container: str, blob: str) -> FakeBlob:
        return FakeBlob(self.store, container, blob)


@pytest.fixture
def service(config: Config, monkeypatch: pytest.MonkeyPatch) -> FakeService:  # noqa: F811
    fake = FakeService()
    config.azure = AzureConfig(account="acct", key="c2VjcmV0")
    monkeypatch.setattr(azure_storage, "connect", lambda cfg: fake)
    return fake


def test_uri_helpers() -> None:
    assert split_uri("az://test/a/b/") == ("test", "a/b")
    assert split_uri("AZ://test") == ("test", "")
    assert join_uri("az://test", "x.nc") == "az://test/x.nc"
    assert join_uri("az://test/a/b", "x.nc") == "az://test/a/b/x.nc"
    with pytest.raises(ValueError, match="container"):
        split_uri("az:///folder")


def test_request_keeps_azure_target_as_text(request_dict: dict) -> None:  # noqa: F811
    req = Request.from_json({**request_dict, "target_dir": "az://test/my_folder/"})
    assert req.target_dir == TARGET
    assert isinstance(Request.from_json(request_dict).target_dir, Path)
    with pytest.raises(ValidationError, match="container"):
        Request.from_json({**request_dict, "target_dir": "az://"})


def test_run_uploads_then_serves_from_cache(
    config: Config,  # noqa: F811
    request_dict: dict,  # noqa: F811
    service: FakeService,
) -> None:
    req = {**request_dict, "target_dir": TARGET}
    first = cubesip.run(req, config)
    try:
        assert not first.from_cache
        assert first.uri.startswith(TARGET + "/") and first.uri.endswith(".nc")
        name = first.uri.rsplit("/", 1)[-1]
        assert ("test", f"my_folder/{name}") in service.store
        # local copy under <data_dir>/_azure, identical to the upload
        assert first.path == config.data_dir / "_azure" / "test" / "my_folder" / name
        assert first.path.read_bytes() == service.store[("test", f"my_folder/{name}")]
        assert {r["uri"] for r in first.manifest_rows} == {first.uri}
        assert set(first.dataset.data_vars) == {"t2m", "tp"}
    finally:
        first.dataset.close()

    report = cubesip.check(req, config)
    assert report.cache_hit is not None and report.cache_hit.uri == first.uri
    assert first.uri in str(report)

    first.path.unlink()  # as on another machine: no local copy yet
    again = cubesip.run(req, config)
    assert again.from_cache and again.uri == first.uri and again.path == first.path
    assert again.path.is_file() and service.store["downloads"] == 1
    again.dataset.close()

    third = cubesip.run(req, config)
    assert third.from_cache and service.store["downloads"] == 1  # the local copy is reused
    third.dataset.close()
    assert FakeDriver.fetches == 1


def test_deleted_blob_is_fetched_again(
    config: Config,  # noqa: F811
    request_dict: dict,  # noqa: F811
    service: FakeService,
) -> None:
    req = {**request_dict, "target_dir": TARGET}
    cubesip.run(req, config).dataset.close()
    service.store.clear()
    result = cubesip.run(req, config)
    assert not result.from_cache and FakeDriver.fetches == 2
    result.dataset.close()


def test_failed_fetch_uploads_nothing(
    config: Config,  # noqa: F811
    request_dict: dict,  # noqa: F811
    service: FakeService,
) -> None:
    FakeDriver.fail = True
    with pytest.raises(RuntimeError):
        cubesip.run({**request_dict, "target_dir": TARGET}, config)
    assert service.store == {}
    assert not config.manifest.exists()


def test_without_credentials_azure_rows_are_kept_not_reused(
    config: Config,  # noqa: F811
    request_dict: dict,  # noqa: F811
    service: FakeService,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cubesip.run({**request_dict, "target_dir": TARGET}, config).dataset.close()
    monkeypatch.delenv(azure_storage.ACCOUNT_ENV, raising=False)
    monkeypatch.delenv(azure_storage.KEY_ENV, raising=False)
    no_credentials = AzureStorage(AzureConfig(), config.data_dir / "_azure")
    manifest = Manifest(config.manifest, azure=no_credentials)
    assert manifest.find_missing().empty
    assert manifest.prune().empty and len(manifest.read()) == 2
    req = Request.from_json({**request_dict, "target_dir": TARGET})
    assert manifest.find_covering(req, "fake/era5") is None
    # with the storage reachable, a deleted blob is reported
    service.store.clear()
    with_credentials = Manifest(config.manifest, azure=AzureStorage.from_config(config))
    assert len(with_credentials.find_missing()) == 1


def test_missing_credentials_are_explained(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("azure.storage.blob")
    monkeypatch.delenv(azure_storage.ACCOUNT_ENV, raising=False)
    monkeypatch.delenv(azure_storage.KEY_ENV, raising=False)
    with pytest.raises(PermissionError, match="azure.account"):
        azure_storage.connect(AzureConfig())


def test_connects_with_config_or_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("azure.storage.blob")
    key = base64.b64encode(b"k" * 64).decode()
    client = azure_storage.connect(AzureConfig(account="fromconfig", key=key))
    assert client.account_name == "fromconfig"
    assert client.url == "https://fromconfig.blob.core.windows.net/"
    monkeypatch.setenv(azure_storage.ACCOUNT_ENV, "fromenv")
    monkeypatch.setenv(azure_storage.KEY_ENV, key)
    assert azure_storage.connect(AzureConfig()).account_name == "fromenv"


def test_azure_config_section(tmp_path: Path) -> None:
    (tmp_path / "cubesip.yaml").write_text(
        "manifest: m.csv\nazure:\n  account: acct\n  key: s3cret\n  cache_dir: ./azcache\n",
        encoding="utf-8",
    )
    cfg = load_config(tmp_path / "cubesip.yaml")
    assert cfg.azure.account == "acct" and cfg.azure.key.get_secret_value() == "s3cret"
    assert cfg.azure.cache_dir == (tmp_path / "azcache").resolve()
    assert "s3cret" not in repr(cfg)
    assert AzureStorage.from_config(cfg).cache_dir == cfg.azure.cache_dir
