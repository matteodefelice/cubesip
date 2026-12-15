"""Databricks helpers: move files into Unity Catalog volumes.

xarray / netCDF4 cannot write directly to a ``/Volumes/...`` path, so when a request sets
``stage_locally`` the NetCDF file is first written to the local disk (e.g. ``/tmp``) and then
copied to its target with :func:`shutil.copy2`, which volumes accept.
"""

from __future__ import annotations

import shutil
from pathlib import Path


def move_to_target(local_path: Path, target_path: Path) -> None:
    """Move a file from the local disk to its target (e.g. a Unity Catalog volume): create the
    target folder, copy the file there, then delete the local file.
    """
    source = Path(local_path)
    destination = Path(target_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    source.unlink()
