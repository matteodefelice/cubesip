# %%
# cubesip Global Forest Watch example: tree cover loss per year since 2001 and the recent
# deforestation alerts for one site in the Brazilian Amazon, with the `gfw` driver.
#
# Three GFW layers, read from the 10 x 10 degree GeoTIFF tiles behind the GFW Data API:
#
# - umd_tree_cover_density_2000, "percent": tree canopy cover in 2000 (0-100 %), 30 m.
# - umd_tree_cover_loss, "year": the year a 30 m pixel lost its tree cover (2001 onwards).
# - gfw_integrated_alerts, "date_conf": GLAD-L, GLAD-S2 and RADD deforestation alerts merged,
#   10 m, updated daily; each value packs the alert date and its confidence.
#
# The site is a level-5 geohash cell (~4.9 x 4.9 km) east of Porto Velho, Rondonia, on the
# "arc of deforestation"; pass another one in SITE below.
#
# The file is split into "# %%" cells: run them one at a time in VS Code (or any editor that
# understands the cell markers), or run the whole file from the repository root:
#
#     uv run --group examples python examples/forest_loss.py
#
# Downloading tiles needs a free GFW API key, set as gfw.api_key in cubesip.yaml or as the
# GFW_API_KEY environment variable (see docs/drivers.md, "Global Forest Watch"). The NetCDFs
# are under 1 MB together, and later runs read them from the cache.

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import cubesip
from cubesip.drivers.gfw import ALERT_CONFIDENCE, decode_date_conf

# cubesip.yaml and data/ are in the repository root; editors often start the cells in the
# file's own folder, so move up from examples/.
if Path.cwd().name == "examples":
    os.chdir(Path.cwd().parent)

SITE = cubesip.geohash.encode(-9.20, -63.20, precision=5)
TREE_COVER_THRESHOLD = 30  # %: GFW's default definition of "tree cover"
print(SITE, cubesip.geohash.bbox(SITE))


def gfw_request(dataset: str, variable: str) -> dict:
    """A request for one GFW layer over the site. GFW layers are static maps: dates such as
    the loss year are pixel values, so time is null.
    """
    return {"driver": "gfw", "dataset": dataset, "variables": [variable], "geohash": SITE}


# %%
# Check before downloading: the dataset id without a version means the latest one, which is
# resolved here (e.g. umd_tree_cover_loss/v1.13). Nothing is downloaded yet, and no key is
# needed for this step.
requests_ = {
    "density": gfw_request("umd_tree_cover_density_2000", "percent"),
    "loss": gfw_request("umd_tree_cover_loss", "year"),
    "alerts": gfw_request("gfw_integrated_alerts", "date_conf"),
}
for request in requests_.values():
    print(cubesip.check(request))

# %%
# Download (or read from the cache). Loss year is decoded with the layer's value table:
# 0 = no loss, else the calendar year. Density and loss share the same 30 m grid, so they
# line up pixel by pixel.
density = cubesip.run(requests_["density"]).dataset["percent"].load()
loss_year = cubesip.run(requests_["loss"]).dataset["year"].load()
alerts = cubesip.run(requests_["alerts"]).dataset["date_conf"].load()
print(density.shape, loss_year.shape, alerts.shape)

# %%
# Yearly tree cover loss: pixels that were tree cover in 2000 (density >= 30 %) and lost it,
# counted per year and turned into hectares. Pixels of 0.00025 degrees are ~28 x 27 m here
# (narrower in longitude away from the equator).
res = abs(float(loss_year.lon[1] - loss_year.lon[0]))
lat = np.deg2rad(loss_year.lat.values)[:, None]
pixel_ha = (res * 111_320) ** 2 * np.cos(lat) / 10_000 * np.ones(loss_year.shape)

forest_2000 = density.values >= TREE_COVER_THRESHOLD
lost = forest_2000 & (loss_year.values > 0)
per_year = (
    pd.DataFrame({"year": loss_year.values[lost], "ha": pixel_ha[lost]})
    .groupby("year")["ha"]
    .sum()
    .reindex(range(2001, int(loss_year.max()) + 1), fill_value=0)
)
forest_ha = pixel_ha[forest_2000].sum()
print(f"tree cover in 2000: {forest_ha:,.0f} ha; lost since: {per_year.sum():,.0f} ha")
print(per_year.round(0).to_string())

# %%
# Recent alerts: split date_conf into the alert date and its confidence (2 low, 3 high,
# 4 highest, when several alert systems agree), then count alerts per month and confidence
# over the last two years. One 10 m pixel is 0.01 ha.
alert_date, confidence = decode_date_conf(alerts)
since = pd.Timestamp.today().normalize() - pd.DateOffset(years=2)
table = pd.DataFrame(
    {"date": alert_date.values.ravel(), "confidence": confidence.values.ravel()}
).dropna()
table = table[table["date"] >= since]
monthly = (
    table.assign(month=table["date"].dt.to_period("M"))
    .groupby(["month", "confidence"])
    .size()
    .unstack(fill_value=0)
    .rename(columns=ALERT_CONFIDENCE)
)
print(monthly.tail(12))

# %%
# One figure: map of the loss year, yearly loss, and monthly alerts.
fig, axes = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw={"width_ratios": [1.1, 1, 1]})

shown = loss_year.where(loss_year > 0)
mesh = shown.plot(ax=axes[0], cmap="plasma", add_colorbar=False)
fig.colorbar(mesh, ax=axes[0], label="year of tree cover loss")
axes[0].set_title(f"Tree cover loss, geohash {SITE}")
axes[0].set_aspect("equal")

axes[1].bar(per_year.index, per_year.values, color="#b3412c")
axes[1].set_title(f"Yearly loss of tree cover (>= {TREE_COVER_THRESHOLD} % in 2000)")
axes[1].set_ylabel("ha")

if monthly.empty:
    axes[2].text(
        0.5, 0.5, "no alerts in the last two years", ha="center", transform=axes[2].transAxes
    )
else:
    monthly.index = monthly.index.to_timestamp()
    monthly.plot.area(ax=axes[2], stacked=True, linewidth=0, cmap="YlOrRd")
    axes[2].set_ylabel("alerts (10 m pixels)")
axes[2].set_title("Integrated deforestation alerts per month")

fig.suptitle("Global Forest Watch via cubesip")
fig.tight_layout()
out = Path("data") / f"forest_loss_{SITE}.png"
out.parent.mkdir(exist_ok=True)
fig.savefig(out, dpi=120)
print(f"saved {out}")
plt.show()
