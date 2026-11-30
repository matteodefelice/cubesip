# %%
# cubesip Aqueduct example: flood depth-frequency curves from the WRI Aqueduct Floods hazard
# maps (https://datasets.wri.org/datasets/aqueduct-floods-hazard-maps), today and in the
# future, for two Dutch sites, with the `aqueduct` driver.
#
# - Coastal floods around Rotterdam: today's sea level against 2080 under RCP 8.5, at the
#   5th, 50th and 95th percentile of the sea-level rise projection, with land subsidence.
# - River floods between the Waal and the Maas near Nijmegen: the baseline against 2050 under
#   RCP 8.5, one curve per climate model (GCM).
#
# One request names one scenario (`dataset`) and asks for several return periods
# (`variables`); cubesip reads only the rows of the global ~1 km GeoTIFFs that cross the
# geohash cell and writes them to one small NetCDF per scenario.
#
# The file is split into "# %%" cells: run them one at a time in VS Code (or any editor that
# understands the cell markers), or run the whole file from the repository root:
#
#     uv run --group examples python examples/aqueduct_floods.py
#
# No account is needed. The first run reads about 100 maps and takes a minute or two; the
# NetCDFs written to data/ are a few kB each, and later runs read them from the cache.

import os
from pathlib import Path

import matplotlib.pyplot as plt
import xarray as xr

import cubesip
from cubesip.drivers.aqueduct import GCMS

# cubesip.yaml and data/ are in the repository root; editors often start the cells in the
# file's own folder, so move up from examples/.
if Path.cwd().name == "examples":
    os.chdir(Path.cwd().parent)

PERIODS = ["rp2", "rp5", "rp10", "rp25", "rp50", "rp100", "rp250", "rp500", "rp1000"]
YEARS = [int(v[2:]) for v in PERIODS]
# The riverine maps put a few centimetres on many pixels; count a pixel as flooded from 10 cm.
THRESHOLD_M = 0.1


def curves(dataset: str, geohash: str) -> xr.Dataset:
    """Depth maps of every return period of one Aqueduct scenario, for one geohash cell."""
    result = cubesip.run(
        {
            "driver": "aqueduct",
            "dataset": dataset,
            "variables": PERIODS,
            "geohash": geohash,
            "time": None,  # the year is part of the dataset
            "target_dir": "data",
        }
    )
    print(f"{dataset:<38} {result.path.name}", "(cache)" if result.from_cache else "")
    return result.dataset.load()


def flooded_share(ds: xr.Dataset) -> list[float]:
    """Share (%) of the land pixels flooded deeper than the threshold, per return period. Sea
    pixels are NaN and left out.
    """
    return [float((ds[v] > THRESHOLD_M).where(ds[v].notnull()).mean()) * 100 for v in PERIODS]


# %%
# Coastal floods. The level-4 cell (~40 x 20 km) runs from the Maasvlakte to Rotterdam.
coast_site = cubesip.geohash.encode(51.95, 4.30, precision=4)
print(coast_site, cubesip.geohash.bbox(coast_site))

coastal = {"today": curves("coastal/historical/wtsub", coast_site)}
for percentile in ("p5", "p50", "p95"):
    coastal[f"2080 RCP 8.5, {percentile}"] = curves(
        f"coastal/rcp8p5/wtsub/2080/{percentile}", coast_site
    )
for name, ds in coastal.items():
    share = flooded_share(ds)
    print(f"{name:<22} 100-year: {share[PERIODS.index('rp100')]:5.1f}% of the land flooded")

# %%
# River floods: the same cell as in hazard_maps.py, between the Waal and the Maas. The
# baseline uses observed weather (WATCH); each GCM gives its own 2050 projection, and their
# spread is part of the uncertainty.
river_site = cubesip.geohash.encode(51.80, 5.86, precision=4)
riverine = {"baseline": curves("riverine/historical", river_site)}
for gcm in GCMS:
    riverine[gcm] = curves(f"riverine/rcp8p5/{gcm}/2050", river_site)
for name, ds in riverine.items():
    share = flooded_share(ds)
    print(f"{name:<15} 100-year: {share[PERIODS.index('rp100')]:5.1f}% of the land flooded")

# %%
# Plot: the 100-year coastal flood depth in 2080 (95th percentile), and the two sets of
# curves.
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5), layout="constrained")

d100 = coastal["2080 RCP 8.5, p95"]["rp100"]
d100.where(d100 > 0).plot(ax=axes[0], cmap="Blues", vmin=0, cbar_kwargs={"label": "depth (m)"})
axes[0].set_title(f"Coastal 100-year depth, 2080 RCP 8.5 p95, {coast_site}")

for name, ds in coastal.items():
    style = "k-o" if name == "today" else "--s"
    axes[1].plot(YEARS, flooded_share(ds), style, label=name)
axes[1].set_title("Coastal floods, Rotterdam (with subsidence)")

for name, ds in riverine.items():
    style = "k-o" if name == "baseline" else "--"
    axes[2].plot(YEARS, flooded_share(ds), style, label=name)
axes[2].set_title(f"River floods, Waal-Maas ({river_site}), 2050 RCP 8.5")

for ax in axes[1:]:
    ax.set_xscale("log")
    ax.set_xlabel("return period (years)")
    ax.set_ylabel(f"land flooded > {THRESHOLD_M} m (%)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

out = Path("data") / f"aqueduct_floods_{coast_site}_{river_site}.png"
fig.savefig(out, dpi=120)
print("saved", out)
plt.show()

# %%
# What the curves are, and are not: Aqueduct models floods without any protection, so in
# the diked Netherlands they show where water would go if the defences were not there, not
# how often it actually does. Their value here is the comparison: how much more land the same
# return period reaches as sea level rises, and how far apart the climate models are.
#
# The riverine curves start at 0 because Aqueduct takes the 2-year flood as bankfull: it stays
# in the river channel. Along the coast, rising seas flood more land at every return period:
# in 2080 (p50 and p95) the 2-year flood already reaches more land than today's 1000-year one.
