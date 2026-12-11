"""Databricks helpers: move files into Unity Catalog volumes with ``dbutils``.

xarray / netCDF4 cannot write directly to a ``/Volumes/...`` path, so when a request sets
``stage_locally`` the NetCDF file is first written to the local disk (e.g. ``/tmp``) and then
moved to its target with ``dbutils.fs.mv``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import shutil

def get_dbutils() -> Any:
    """Return the Databricks ``dbutils`` object. Raises a RuntimeError outside Databricks."""
    try:
        from databricks.sdk.runtime import dbutils  # Databricks Runtime 13+

        return dbutils
    except ImportError:
        pass
    try:
        from pyspark.dbutils import DBUtils
        from pyspark.sql import SparkSession

        return DBUtils(SparkSession.builder.getOrCreate())
    except ImportError as exc:
        raise RuntimeError(
            "stage_locally=True needs Databricks dbutils, which could not be found; "
            "set stage_locally to false when not running on Databricks"
        ) from exc


def move_to_target(local_path: Path, target_path: Path) -> None:
    """Move a file from the local disk to its target (e.g. a Unity Catalog volume) with
    shutil, creating the target folder first.
    """
    source = Path(local_path)
    destination = Path(target_path)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    shutil.copy2(source, destination)

    source.unlink()
