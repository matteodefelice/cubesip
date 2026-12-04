# %%
# cubesip local driver example: population inside a polygon from a GeoTIFF on disk.
#
# The `local` driver reads Zarr stores, NetCDF files and GeoTIFFs from the local filesystem.
# Here it reads a global ~1 km population grid (people per pixel, EPSG:4326), keeps only the
# geohash cell that contains a polygon, and sums the population inside the polygon.
#
# The file is split into "# %%" cells: run them one at a time in VS Code, or run the whole
# file from the repository root:
#
#     uv run --group examples python examples/local_population.py
#
# Set POP_TIF (environment variable) to point to your own copy of the population raster.

import os
from pathlib import Path

import matplotlib.pyplot as plt
import shapely

import cubesip
from cubesip.processing import containing_geohash, mask_to_polygon

if Path.cwd().name == "examples":
    os.chdir(Path.cwd().parent)

POP_TIF = os.environ.get(
    "POP_TIF", r"C:\Users\matte\data\global_pop_2025_CN_1km_R2025A_UA_v1.tif"
)

# An irregular polygon over the centre of Milan (WKT, EPSG:4326, longitude first).
POLYGON = (
    "POLYGON ((9.12 45.43, 9.21 45.42, 9.26 45.46, 9.23 45.51, "
    "9.16 45.52, 9.11 45.49, 9.12 45.43))"
)

# %%
# The smallest geohash cell containing the polygon decides which part of the raster is read.
cell = containing_geohash(POLYGON, max_precision=6)
print("geohash:", cell, cubesip.geohash.bbox(cell))

result = cubesip.run(
    {
        "driver": "local",
        "dataset": POP_TIF,
        "variables": ["band_1"],  # single-band GeoTIFF without a band description
        "geohash": cell,
        "time": None,  # static dataset
        "target_dir": "data",
    }
)
print(result.path.name, "(cache)" if result.from_cache else "")
pop = result.dataset["band_1"].load()
print(pop)

# %%
# Keep the pixels whose centre is inside the polygon and add them up.
inside = mask_to_polygon(pop, POLYGON)
total = float(inside.sum())
n_pixels = int(inside.notnull().sum())
print(f"pixels inside: {n_pixels}")
print(f"population inside the polygon: {total:,.0f}")
print(f"population in the whole cell {cell}: {float(pop.sum()):,.0f}")

# %%
fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
pop.plot(ax=ax, cmap="magma", robust=True, cbar_kwargs={"label": "people per pixel"})
x, y = shapely.from_wkt(POLYGON).exterior.xy
ax.plot(x, y, "c-", lw=2)
ax.set_title(f"Population 2025, geohash {cell}\n{total:,.0f} people inside the polygon")
out = Path("data") / f"local_population_{cell}.png"
fig.savefig(out, dpi=120)
print("saved", out)
plt.show()
