"""Output files: naming, NetCDF writing and reading."""

from __future__ import annotations

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import xarray as xr

from cubesip.azure_storage import is_azure_uri, join_uri
from cubesip.request import Request, canonical_json

_KEEP_ENCODING = ("grid_mapping", "coordinates")


def dataset_slug(dataset_key: str) -> str:
    """Make a short label for a dataset that is safe in a file name: the last part of its path
    (of the archive member, for ``<zip URL>!<member>``), without extension, with unusual
    characters replaced by '-'. When the last part is only a version (``v1.12``), the part
    before it is kept too: ``umd_tree_cover_loss/v1.12`` gives ``umd-tree-cover-loss-v1-12``.
    """
    parts = [part for part in re.split(r"[/\\!]", dataset_key) if part] or ["dataset"]
    if len(parts) > 1 and re.fullmatch(r"v\d+(\.\d+)*", parts[-1]):
        parts = [f"{parts[-2]}-{parts[-1]}"]
    stem = re.sub(r"\.(zarr|nc|nc4|netcdf|tif|tiff)$", "", parts[-1], flags=re.IGNORECASE)
    slug = re.sub(r"[^A-Za-z0-9-]+", "-", stem).strip("-")
    return slug[:40] or "dataset"


def output_path(
    request: Request,
    dataset_key: str,
    backend: str = "",
    default_dir: str | Path = "data",
    slug: str | None = None,
) -> Path | str:
    """Choose where to save the NetCDF file of a request: inside the request's ``target_dir``, or
    ``default_dir`` (the config's ``data_dir``) when the request gives none. The file name looks
    like ``{driver}_{slug}_{geohash}_{start}-{end}_{hash8}.nc``. An ``az://`` folder gives an
    ``az://`` address (text); a local folder gives an absolute path.

    ``hash8`` covers dataset, variables, options and back-end, so the same request sent to
    two back-ends gives two files instead of one overwriting the other. ``slug`` replaces the
    label made from the dataset key by :func:`dataset_slug` (a driver's ``file_slug``).
    """
    if request.time is None:
        period = "static"
    else:
        period = f"{request.time.start:%Y%m%d}-{request.time.end:%Y%m%d}"
    identity = {
        "dataset": dataset_key,
        "variables": sorted(request.variables),
        "options": request.options,
    }
    if backend:  # left out when empty so local file names stay as they were
        identity["backend"] = backend
    digest = hashlib.sha1(canonical_json(identity).encode()).hexdigest()[:8]
    label = slug or dataset_slug(dataset_key)
    name = f"{request.driver}_{label}_{request.geohash}_{period}_{digest}.nc"
    folder = request.target_dir if request.target_dir is not None else default_dir
    if is_azure_uri(folder):
        return join_uri(str(folder), name)
    return Path(folder).expanduser().resolve() / name


def provenance_attrs(request: Request, dataset_key: str, backend: str = "") -> dict[str, str]:
    """Build the metadata stored inside the NetCDF file to record where it came from: cubesip
    version, driver, dataset, back-end, geohash, options and dates.
    """
    from cubesip import __version__

    attrs = {
        "cubesip_version": __version__,
        "cubesip_driver": request.driver,
        "cubesip_dataset": dataset_key,
        "cubesip_geohash": request.geohash,
        "cubesip_options": request.options_key,
    }
    if backend:
        attrs["cubesip_backend"] = backend
    if request.time is not None:
        attrs["cubesip_time_start"] = request.time.start.isoformat()
        attrs["cubesip_time_end"] = request.time.end.isoformat()
    return attrs


def write_netcdf(ds: xr.Dataset, path: Path, attrs: dict[str, str] | None = None) -> Path:
    """Save a dataset to a compressed NetCDF file, adding the given metadata and a line to its
    history.

    Source encodings (zarr compressors, chunking, scale factors) are dropped so any input
    store can be written; attributes netCDF cannot hold are converted to strings.
    """
    out = ds.copy(deep=False)
    for variable in out.variables.values():
        variable.encoding = {k: v for k, v in variable.encoding.items() if k in _KEEP_ENCODING}
        variable.attrs = _sanitize_attrs(variable.attrs)
    out.attrs = _sanitize_attrs({**ds.attrs, **(attrs or {})})
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    history = f"{stamp} written by cubesip"
    previous = out.attrs.get("history")
    out.attrs["history"] = f"{previous}\n{history}" if previous else history

    # An explicit encoding replaces the variable's own, so carry the kept keys (grid_mapping,
    # which rioxarray stores there) along; otherwise the link to the CRS variable is lost.
    encoding = {
        name: {**var.encoding, "zlib": True, "complevel": 4}
        for name, var in out.data_vars.items()
        if var.ndim > 0 and var.dtype.kind in "biuf"
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_netcdf(path, engine="netcdf4", encoding=encoding)
    return path


def open_netcdf(path: Path) -> xr.Dataset:
    """Open a NetCDF file written by cubesip without loading its data into memory yet. The CRS
    information is recognised as a coordinate.
    """
    return xr.open_dataset(path, engine="netcdf4", chunks={}, decode_coords="all")


def _sanitize_attrs(attrs: dict) -> dict:
    """Make metadata safe to store in NetCDF: drop empty values, turn True/False into 1/0, keep
    numbers, text and lists of numbers, and turn anything else into JSON text.
    """
    clean = {}
    for key, value in attrs.items():
        if value is None:
            continue
        if isinstance(value, bool | np.bool_):
            clean[key] = int(value)
        elif isinstance(value, str | int | float | np.number | np.ndarray):
            clean[key] = value
        elif (
            isinstance(value, list | tuple)
            and value
            and all(
                isinstance(v, int | float | np.number) and not isinstance(v, bool) for v in value
            )
        ):
            clean[key] = list(value)
        else:
            clean[key] = json.dumps(value, default=str)
    return clean
