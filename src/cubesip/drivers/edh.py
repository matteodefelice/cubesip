"""Earth Data Hub driver: stream Zarr stores over HTTPS with xarray + zarr.

- dataset: path relative to ``earthdatahub.url`` (``era5/era5-single-levels-atmosphere-v0``,
  ``.zarr`` optional) or a full https URL; collections listed in
  ``earthdatahub.collection_urls`` (e.g. ``climate-dt-2`` on api.earthdatahub.destine.eu) are
  fetched from their own host
- auth: user ``edh`` + personal token, sent as an HTTP basic-auth header through fsspec
  ``storage_options`` so the token never appears in URLs, reprs or error messages
- opened lazily (``engine="zarr", chunks={}``); only the selected chunks are downloaded
- selection, exact size and NetCDF writing come from :class:`XarraySourceDriver`

Docs: https://earthdatahub.destine.eu/getting-started
"""

from __future__ import annotations

import base64

import xarray as xr

from cubesip.drivers.base import DatasetNotFoundError, XarraySourceDriver

USERNAME = "edh"


class EarthDataHubDriver(XarraySourceDriver):
    name = "edh"

    @property
    def base_url(self) -> str:
        """The Earth Data Hub address from the config, without a trailing '/'."""
        return self.config.earthdatahub.url.rstrip("/")

    @property
    def backend_url(self) -> str:
        """The service the data come from: the Earth Data Hub address."""
        return self.base_url

    def host_for(self, dataset_key: str) -> str:
        """The host serving a dataset: the one set for its collection (first path segment) in
        ``earthdatahub.collection_urls``, else ``earthdatahub.url``.
        """
        collection = dataset_key.strip("/").split("/", 1)[0]
        host = self.config.earthdatahub.collection_urls.get(collection)
        return host.rstrip("/") if host else self.base_url

    def dataset_key(self, dataset: str) -> str:
        """Give the dataset in a standard form: drop the hub address if it was included, and any
        trailing '/' or '.zarr', so different ways of writing the same dataset match.
        """
        value = dataset.strip()
        extra = self.config.earthdatahub.collection_urls.values()
        hosts = {self.base_url, *(h.rstrip("/") for h in extra)}
        for host in hosts:
            if value.startswith(host + "/"):
                rest = value[len(host) + 1 :]
                # Only shorten when the short form would be sent back to the same host.
                if self.host_for(rest) == host:
                    value = rest
                break
        value = value.rstrip("/")
        if value.endswith(".zarr"):
            value = value[: -len(".zarr")]
        return value if value.startswith(("http://", "https://")) else value.strip("/")

    def store_url(self, dataset_key: str) -> str:
        """Full web address of the dataset's Zarr store."""
        if dataset_key.startswith(("http://", "https://")):
            return f"{dataset_key}.zarr"
        return f"{self.host_for(dataset_key)}/{dataset_key}.zarr"

    def _storage_options(self) -> dict:
        """Build the login header from the Earth Data Hub token. Raises PermissionError if no token
        is set in the config.
        """
        token = self.config.earthdatahub.token
        if token is None or not token.get_secret_value():
            raise PermissionError(
                "Earth Data Hub token missing: set earthdatahub.token in cubesip.yaml"
            )
        # Session-level header: aiohttp drops Authorization on cross-origin redirects.
        credentials = base64.b64encode(f"{USERNAME}:{token.get_secret_value()}".encode()).decode()
        return {"client_kwargs": {"headers": {"Authorization": f"Basic {credentials}"}}}

    def _open(self, dataset_key: str) -> xr.Dataset:
        """Open the dataset's Zarr store over the internet, without downloading the data yet. A
        refused login becomes a PermissionError and a missing dataset a DatasetNotFoundError, each
        with a clear message.
        """
        import aiohttp

        url = self.store_url(dataset_key)
        try:
            return xr.open_dataset(
                url,
                engine="zarr",
                chunks={},
                decode_coords="all",
                storage_options=self._storage_options(),
            )
        except aiohttp.ClientResponseError as exc:
            if exc.status in (401, 403):
                raise PermissionError(
                    f"Earth Data Hub refused access to {url} (HTTP {exc.status}): "
                    "check earthdatahub.token and that your account can read this dataset"
                ) from None
            if exc.status == 404:
                raise DatasetNotFoundError(f"Earth Data Hub dataset not found: {url}") from None
            raise
        except (FileNotFoundError, KeyError) as exc:
            raise DatasetNotFoundError(f"Earth Data Hub dataset not found: {url}") from exc
        except Exception as exc:
            if type(exc).__name__.endswith("NotFoundError"):  # zarr.errors.*NotFoundError
                raise DatasetNotFoundError(f"Earth Data Hub dataset not found: {url}") from exc
            raise
