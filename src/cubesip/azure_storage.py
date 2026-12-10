"""Azure Blob Storage as a place to write the NetCDF files.

A request whose ``target_dir`` is ``az://<container>/<folder>`` is written to a local temporary
file first (netCDF cannot be written to a blob directly), then uploaded with
``azure-storage-blob``; the manifest records it as ``az://<container>/<folder>/<file>.nc``.
One storage account is assumed: its name and key come from the ``azure`` section of the config,
or from $AZURE_STORAGE_ACCOUNT / $AZURE_STORAGE_KEY.

xarray opens local files, so each file written to or served from Azure also has a local copy
under ``azure.cache_dir`` (default ``<data_dir>/_azure``). A cache hit downloads the blob there
when the copy is missing or its size differs from the blob's.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from cubesip.config import AzureConfig, Config

SCHEME = "az://"
ACCOUNT_ENV = "AZURE_STORAGE_ACCOUNT"
KEY_ENV = "AZURE_STORAGE_KEY"


def is_azure_uri(location: object) -> bool:
    """True for an ``az://...`` address (a text value; paths are never Azure addresses)."""
    return isinstance(location, str) and location[: len(SCHEME)].lower() == SCHEME


def split_uri(uri: str) -> tuple[str, str]:
    """Split ``az://<container>/<path>`` into the container and the path inside it (which may be
    empty). Raises ValueError when the address names no container.
    """
    if not is_azure_uri(uri):
        raise ValueError(f"not an Azure address (az://<container>/<folder>): {uri!r}")
    container, _, blob = uri[len(SCHEME) :].partition("/")
    if not container:
        raise ValueError(f"Azure address without a container: {uri!r}")
    return container, blob.strip("/")


def join_uri(folder: str, name: str) -> str:
    """The address of file ``name`` inside the Azure folder ``folder``."""
    container, prefix = split_uri(folder)
    return f"{SCHEME}{container}/{prefix + '/' if prefix else ''}{name}"


def credentials(config: AzureConfig) -> tuple[str | None, str | None]:
    """The account name and key from the config, or else from the environment variables."""
    account = config.account or os.environ.get(ACCOUNT_ENV) or None
    key = config.key.get_secret_value() if config.key else os.environ.get(KEY_ENV) or None
    return account, key


def connect(config: AzureConfig) -> Any:
    """Open a ``BlobServiceClient`` for the configured account. Raises RuntimeError when
    azure-storage-blob is not installed and PermissionError when account or key are missing.
    """
    try:
        from azure.storage.blob import BlobServiceClient
    except ImportError as exc:
        raise RuntimeError(
            "writing to az:// needs the azure-storage-blob package: "
            "pip install 'cubesip[azure]' (or pip install azure-storage-blob)"
        ) from exc
    account, key = credentials(config)
    if not account or not key:
        raise PermissionError(
            "Azure Storage credentials missing: set azure.account and azure.key in cubesip.yaml, "
            f"or ${ACCOUNT_ENV} and ${KEY_ENV}"
        )
    connection_string = (
        "DefaultEndpointsProtocol=https;"
        f"AccountName={account};"
        f"AccountKey={key};"
        f"EndpointSuffix={config.endpoint_suffix}"
    )
    return BlobServiceClient.from_connection_string(connection_string)


class AzureStorage:
    """Upload, check and download the files of one Azure Storage account, keeping local copies
    in ``cache_dir``. The connection is opened on first use.
    """

    def __init__(self, config: AzureConfig, cache_dir: Path) -> None:
        self.config = config
        self.cache_dir = Path(cache_dir)
        self._service: Any = None

    @classmethod
    def from_config(cls, config: Config) -> AzureStorage:
        """The storage described by the ``azure`` section of a config."""
        cache_dir = config.azure.cache_dir or Path(config.data_dir) / "_azure"
        return cls(config.azure, cache_dir)

    @property
    def configured(self) -> bool:
        """True when an account name and key are available."""
        return all(credentials(self.config))

    @property
    def service(self) -> Any:
        if self._service is None:
            self._service = connect(self.config)
        return self._service

    def _blob(self, uri: str) -> Any:
        container, blob = split_uri(uri)
        if not blob:
            raise ValueError(f"{uri!r} names a container, not a file")
        return self.service.get_blob_client(container=container, blob=blob)

    def local_path(self, uri: str) -> Path:
        """Where the local copy of a blob lives: ``<cache_dir>/<container>/<path>``."""
        container, blob = split_uri(uri)
        return self.cache_dir.joinpath(container, *blob.split("/"))

    def exists(self, uri: str) -> bool:
        """True when the blob exists."""
        return bool(self._blob(uri).exists())

    def upload(self, local: Path, uri: str) -> Path:
        """Upload a local file to ``uri``, replacing any blob already there, and keep a copy of it
        in the cache folder. Returns the path of that copy.
        """
        with open(local, "rb") as handle:
            self._blob(uri).upload_blob(handle, overwrite=True)
        copy = self.local_path(uri)
        _replace_with(copy, lambda partial: shutil.copyfile(local, partial))
        return copy

    def local_copy(self, uri: str) -> Path:
        """The local copy of a blob, downloaded first when it is missing or its size differs from
        the blob's.
        """
        blob = self._blob(uri)
        path = self.local_path(uri)
        if path.is_file() and path.stat().st_size == blob.get_blob_properties().size:
            return path

        def download(partial: Path) -> None:
            with open(partial, "wb") as handle:
                blob.download_blob().readinto(handle)

        _replace_with(path, download)
        return path


def _replace_with(path: Path, write: Any) -> None:
    """Write ``path`` through a ``.partial`` file renamed into place at the end, so an interrupted
    copy never leaves a file that looks complete.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    try:
        write(partial)
        try:
            os.replace(partial, path)
        except PermissionError as exc:
            raise PermissionError(
                f"cannot replace {path}: it is open (e.g. an earlier Result.dataset); "
                "close it with result.dataset.close() and retry"
            ) from exc
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
