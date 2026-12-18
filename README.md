# cubesip

Retrieve remote sensing and climate data for a site or region, addressed by a
[geohash](https://en.wikipedia.org/wiki/Geohash), from openEO back-ends, any STAC catalogue,
Earth Data Hub, TESSERA embeddings, Dutch 8 cm aerial orthophotos, Global Forest Watch
layers, WRI Aqueduct flood hazard maps, Copernicus Global Flood Monitoring, CLMS products on
Sentinel Hub (e.g. global 1 km daily soil moisture), single files on a web server (e.g. global hazard maps) or local Zarr/NetCDF/GeoTIFF,
with a shared CSV manifest that avoids downloading the same data twice.

See [plan.MD](plan.MD) for the goals and [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) for
the design decisions and milestone status.

## Setup

```bash
uv sync
cp cubesip.example.yaml cubesip.yaml   # then add your credentials (git-ignored)
uv run pytest
```

The `tessera` driver needs the optional `tessera` extra (geotessera, Python 3.12+):
`uv sync --extra tessera`, or `pip install 'cubesip[tessera]'`. Writing to Azure Blob
Storage needs the `azure` extra (`pip install 'cubesip[azure]'`, see
[Azure Blob Storage](#azure-blob-storage)).

If the project folder is synced (OneDrive, Dropbox...), keep the virtual environment outside
it, e.g. `export UV_PROJECT_ENVIRONMENT=~/.venvs/cubesip` before `uv sync`.

## Usage

```python
import cubesip

# Find the geohash of a site (precision 6 is ~1.2 x 0.6 km)
cubesip.geohash.encode(lat=45.30, lon=-3.70, precision=6)

req = cubesip.Request.from_json("examples/request_s2_ndvi.json")
print(cubesip.check(req))  # cached? dataset and bands found? estimated size?
result = cubesip.run(req)  # downloads, writes NetCDF, appends to the manifest

result.path  # NetCDF file (or the cached file it was cut from)
result.from_cache  # True when served from an existing file
ds = result.dataset  # lazy xarray.Dataset, subset to the request

ndvi = (ds["B08"] - ds["B04"]) / (ds["B08"] + ds["B04"])
```

`check` and `run` read the config from `./cubesip.yaml` (or `$CUBESIP_CONFIG`); pass a path
or a `cubesip.Config` as the second argument to use another one. `run(req, force=True)`
ignores the cache. NetCDF files go to the request's `target_dir`, or to `data_dir` from the
config (default `./data` next to `cubesip.yaml`) when the request leaves it out.

Band values are returned as the provider stores them; cubesip does not apply scale factors.
Convert to physical units before computing indices, using the `scale`/`offset` listed in the
collection's STAC `raster:bands` metadata. For example, Landsat Collection 2 Level-2 surface
reflectance is `DN * 2.75e-5 - 0.2`; with a non-zero offset, an NDVI computed on raw values
is wrong.

### Examples

[examples/quickstart.py](examples/quickstart.py) is the shortest start: one request for a
month of ERA5 2 m temperature, then the result printed and plotted with xarray. It is split
into `# %%` cells to run one at a time in VS Code, or as a whole:

```bash
uv run --group examples python examples/quickstart.py
```

[examples/split_request.py](examples/split_request.py) shows what to do when a request is too
big for one download: `cubesip.split()` turns it into 32 requests, one per child geohash cell,
that are run and cached one by one and joined back into a single map. Same cell style as the
quickstart; it needs a Copernicus Data Space account for openEO.

[examples/aerial_photo_nl.py](examples/aerial_photo_nl.py) does the same for the 8 cm spring
aerial photo of a polder in the Netherlands (`beeldmateriaal` driver, no account needed): it
retrieves the red, green, blue and near-infrared bands of a level-7 geohash and plots them as
true colour, false colour and NDVI side by side.

```bash
uv run --group examples python examples/aerial_photo_nl.py
```

[examples/hazard_maps.py](examples/hazard_maps.py) reads two global climate hazard maps
listed in the [Climate Risk STAC](https://climate-risk-data.github.io/climate-risk-stac/)
with the `url` driver, straight from the zips their publishers serve: JRC river flood depth
for return periods of 10 to 500 years around Nijmegen (Netherlands), and STORM tropical
cyclone wind speeds for 10 to 10,000 years at Manila. It turns them into return-period
curves and saves a chart to `data/`. No account is needed; the first run takes about a
minute.

```bash
uv run --group examples python examples/hazard_maps.py
```

[examples/aqueduct_floods.py](examples/aqueduct_floods.py) uses the `aqueduct` driver to
compare WRI Aqueduct flood depth-frequency curves, today and in the future: coastal floods
around Rotterdam in 2080 under RCP 8.5 (5th, 50th and 95th percentile of sea-level rise), and
river floods near Nijmegen in 2050 for each of five climate models. No account is needed; the
first run takes about a minute.

```bash
uv run --group examples python examples/aqueduct_floods.py
```

[examples/gfm_valencia_floods_2024.ipynb](examples/gfm_valencia_floods_2024.ipynb) uses the
`gfm` driver to follow the October 2024 floods south of Valencia in Copernicus Global Flood
Monitoring: flooded area per Sentinel-1 pass, the largest flood and how often each pixel was
flooded. No account is needed; the first run takes under a minute.

[examples/ssm_polygon_monthly_mean.ipynb](examples/ssm_polygon_monthly_mean.ipynb) uses the
`sentinelhub` driver to compute the mean surface soil moisture of a polygon over one month,
from the CLMS global 1 km daily product (Sentinel-1): stored values to % of saturation,
the days with observations, a map of the monthly mean per pixel and how many days each rests
on, then the area-weighted polygon mean. It needs a Copernicus Data Space account (the
`openeo` login is reused); the download is under 1 MB.

[examples/forest_loss.py](examples/forest_loss.py) reads three Global Forest Watch layers
with the `gfw` driver for a 5 x 5 km cell in Rondonia (Brazil): tree cover density in 2000,
the year of tree cover loss and the integrated deforestation alerts. It sums the loss in
hectares per year since 2001, counts the alerts per month and confidence, and saves a chart
to `data/`. It needs a free GFW API key (see [docs/drivers.md](docs/drivers.md)).

```bash
uv run --group examples python examples/forest_loss.py
```

Two scripts in [examples/](examples/) compute a yearly metric for one site. Both make one
cubesip request per year, write a PNG chart and a CSV table to `data/`, and read the cached
files instead of downloading when run again. Both default to the same cropland cell in the
Beauce plain (France); pass `--latlon LAT LON` or `--geohash` for your own site.

[examples/ndvi_yearly.py](examples/ndvi_yearly.py): yearly mean NDVI from Sentinel-2 (openEO).
Clouds, shadows and snow are masked with the scene classification band; the yearly value is
the mean of monthly means, so summer's many clear scenes don't outweigh the winter.

```bash
uv run --group examples python examples/ndvi_yearly.py
uv run --group examples python examples/ndvi_yearly.py --latlon 45.30 9.50 --years 2020 2024
```

[examples/precip_p90_yearly.py](examples/precip_p90_yearly.py): yearly 90th percentile of
daily precipitation from ERA5 (Earth Data Hub). Hourly `tp` is summed into daily totals
(each value is the hour ending at its timestamp) and the percentile is taken over wet days
(>= 1 mm; `--wet-day-threshold 0` uses every day).

```bash
uv run --group examples python examples/precip_p90_yearly.py
uv run --group examples python examples/precip_p90_yearly.py --years 1995 2024 --percentile 95
```

[examples/polygon_ndvi_lst_soil_moisture.ipynb](examples/polygon_ndvi_lst_soil_moisture.ipynb)
is a guided tour of the package. Starting from a polygon given as WKT, it fetches a year of
Sentinel-2 NDVI (10 m), Landsat 8/9 land-surface temperature (30 m, via Planetary
Computer STAC) and CLMS Sentinel-1 surface soil moisture (1 km). It then maps the annual
means inside the polygon and plots the polygon-averaged time series. Along the way it uses
`containing_geohash`, `check`, `run`, `regrid` and `mask_to_polygon`. Open it in Jupyter or
VS Code with the `examples` group installed (`uv sync --group examples`); the first run
downloads about 150 MB from the Copernicus Data Space Ecosystem.

[examples/tessera_lst_model.ipynb](examples/tessera_lst_model.ipynb) is a small machine
learning exercise. It fetches TESSERA embeddings and summer Landsat land-surface
temperature for two neighbouring polygons in Seville, trains a ridge regression and a
random forest on one polygon, and predicts the temperature of the other. It also compares
the scores from a random pixel split, a block split and the unseen polygon, to show why
random splits overstate accuracy for gridded data. It needs the `tessera` extra and the
`examples` group (`uv sync --extra tessera --group examples`); the first run downloads
about 160 MB.

[examples/fields_precip_delta_2024_2025.ipynb](examples/fields_precip_delta_2024_2025.ipynb)
starts from a GeoParquet of 60,558 field boundaries in the Western Australia wheatbelt and
maps the change in annual precipitation per field between 2024 and 2025 as a choropleth.
The ERA5 `tp` downloads are addressed by the two level-3 geohash cells that cover all the
fields — two requests of ~3 MB instead of one per field — and each field takes the annual
totals and the delta of the 0.25° ERA5 cell it falls in. It needs the `examples` group and
an Earth Data Hub token.

[examples/fields_ndvi_delta_2024_2025.ipynb](examples/fields_ndvi_delta_2024_2025.ipynb) is
the Sentinel-2 counterpart of the field choropleth: mean NDVI over March–June per field,
2025 vs 2024, at 10 m with clouds masked by SCL. That resolution changes the geohash
trade-off — one of the level-3 cells above would be ~50 GB of Sentinel-2 per season — so the
notebook works on the fields of a single level-5 cell (~4 x 5 km, ~50 MB per season), chosen
for its large paddocks, and each field is averaged over its own 10 m pixels. It needs the
`examples` group and an openEO login.

### Drivers

A request names one driver, which decides what `dataset` means and where the data come
from: `openeo` and `cdse_federation` (openEO collections), `stac` (any STAC collection, via
openEO), `edh` (Earth Data Hub), `tessera` (TESSERA embeddings), `beeldmateriaal` (8 or 25 cm
RGB and near-infrared aerial orthophotos of the Netherlands, as in PDOK Luchtfoto), `gfw`
(Global Forest Watch raster layers), `aqueduct` (WRI Aqueduct Floods riverine and coastal
flood depth per return period, today and under RCP 4.5 / 8.5), `gfm` (Copernicus Global
Flood Monitoring: Sentinel-1 flood extent per pass), `sentinelhub` (Sentinel Hub BYOC
collections on CDSE, such as the CLMS global 1 km daily surface soil moisture), `url`
(one GeoTIFF, NetCDF or Zarr on a web server, also a GeoTIFF inside a remote zip) and
`local` (Zarr, NetCDF, GeoTIFF). See [docs/drivers.md](docs/drivers.md) for what each one
needs, how to filter scenes, and which filter operators the back-ends accept.

### Requests

Request documents follow [schemas/request.schema.json](schemas/request.schema.json); see
[examples/](examples/).

| Field | Meaning |
|---|---|
| `driver` | `openeo`, `cdse_federation`, `stac`, `edh`, `tessera`, `beeldmateriaal`, `gfw`, `aqueduct`, `gfm`, `sentinelhub`, `url` or `local` (see [docs/drivers.md](docs/drivers.md)) |
| `dataset` | openEO collection id (`openeo`, `cdse_federation`); STAC collection URL (`stac`); EDH dataset path (`era5/era5-single-levels-atmosphere-v0`); TESSERA store version (`v1.1`); `ortho_hr` (8 cm) or `ortho_lr` (25 cm) (`beeldmateriaal`); BYOC collection id or `ssm_global_1km_daily_v2` (`sentinelhub`); file URL, or `<zip URL>!<GeoTIFF inside>` (`url`); local path |
| `variables` | bands / variables to retrieve |
| `geohash` | area of interest (the geohash cell) |
| `time` | `{"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}`, both days included; `null` for static data |
| `target_dir` | optional: where the NetCDF is written, a local folder or `az://<container>/<folder>` (see [Azure Blob Storage](#azure-blob-storage)); when left out, `data_dir` from `cubesip.yaml` is used |
| `stage_locally` | optional, default `false`. On Databricks, set it to `true` when the target is a Unity Catalog volume (`/Volumes/...`): the NetCDF is written to a local temporary directory (e.g. `/tmp`) and then copied to the target (and the local file deleted), since xarray cannot write to volumes directly |
| `options` | `openeo`, `cdse_federation`, `stac`: `max_cloud_cover`, `properties` (`{"platform": {"eq": "landsat-9"}}`; CDSE accepts only `eq`, `lte` and `gte`, see [docs/drivers.md](docs/drivers.md#which-operators-work)); `tessera`: `bands`, `depth`; `beeldmateriaal`: `resolution` |

### Cache

Every downloaded file adds one row per variable to the CSV manifest set in `cubesip.yaml`.
A later request is served from an existing file, without downloading, when the file has the
same driver, dataset, back-end and options, covers the request's period and variables, and
its geohash is the same cell or a parent cell (`qem` covers `qem7`). Outputs keep the
source's native CRS (UTM for Sentinel-2, lat/lon for ERA5).

The back-end is the service the data came from: the openEO back-end URL (`openeo.url`,
`cdse_federation.url`, or the one `stac.backend` names) or `earthdatahub.url`; empty for
`local`. Pointing `openeo.url` at another back-end therefore downloads again instead of
reusing files from the old one. Rows written before cubesip recorded the back-end have it
empty; they are still reused, and `check()` warns that their back-end is assumed. A
manifest from an older version gets the new `backend` column the next time a row is added.

### Azure Blob Storage

A request can write its NetCDF to Azure Blob Storage instead of a local folder:

```json
"target_dir": "az://test/my_folder"
```

The file is written to a local temporary folder, uploaded to container `test` as
`my_folder/<file>.nc` (replacing a blob of the same name), and recorded in the manifest as
`az://test/my_folder/<file>.nc`. One storage account is assumed: set `azure.account` and
`azure.key` in `cubesip.yaml` (or `$AZURE_STORAGE_ACCOUNT` / `$AZURE_STORAGE_KEY`), and
install the extra with `pip install 'cubesip[azure]'`.

xarray opens local files, so a local copy of every file written to or served from Azure is
kept in `azure.cache_dir` (default `<data_dir>/_azure/<container>/<folder>/`);
`result.path` is that copy and `result.uri` the `az://` address. A cache hit checks that the
blob still exists and downloads it when the local copy is missing or has a different size.
The manifest itself stays a local file. Without Azure credentials, `az://` files in the
manifest are not reused, and `find_missing()` / `prune()` leave them alone. `stage_locally` is
not needed for `az://` targets.

### Managing the manifest

`cubesip.manifest.Manifest` has helpers for looking after the manifest set in `cubesip.yaml`:

```python
from cubesip import load_config
from cubesip.manifest import Manifest

manifest = Manifest.from_config(load_config())  # also checks az:// files on Azure
summary = manifest.summarize()  # dict: rows, files, total and missing size, variables,
                                # geohashes, period, and a `by_dataset` DataFrame
missing = manifest.find_missing()  # DataFrame: one row per recorded file that is gone
removed = manifest.prune()  # drop those rows (locked, atomic rewrite); returns them
```

`summarize()` returns plain data for programmatic use: scalar counts, sorted lists of
drivers/users/hosts, and a `by_dataset` DataFrame (files, variables, cells, size and period
per driver/dataset/back-end). A file counts as missing when its path no longer exists, its
blob is gone from Azure (checked only with Azure credentials), or its address is neither a
`file://` nor an `az://` URI; `prune()` rewrites the CSV under the same lock as normal
appends, keeps every remaining row (including columns written by other versions) and writes
nothing when there is nothing to remove.

### Processing

`cubesip.processing` holds helpers that work on requests and results.

`containing_geohash` gives the smallest geohash cell that fully contains a geometry, given as
WKT in EPSG:4326 (longitude first). Use it to request data for a field or a region:

```python
from cubesip.processing import containing_geohash, regrid

containing_geohash("POLYGON ((-3.71 45.29, -3.69 45.29, -3.69 45.31, -3.71 45.31, -3.71 45.29))")
# 'gbj3'
containing_geohash("POINT (-3.7 45.3)", max_precision=6)  # a point gets a 12-character cell
```

Geohash cells nest inside 45 x 45 degree level-1 cells, so a geometry crossing the equator,
the prime meridian or another multiple of 45 degrees is in no cell and raises `ValueError`.

`regrid` resamples one or more results onto the grid of a reference result (its CRS and
cells), with rasterio/GDAL:

```python
s2 = cubesip.run(s2_request)  # Sentinel-2 for a geohash (UTM, 10 m)
era5 = cubesip.run(era5_request)  # ERA5 for the same geohash (lat/lon, 0.25 deg)
tessera = cubesip.run(tessera_request)  # TESSERA embeddings (UTM, 10 m)

t2m = regrid(era5, s2)  # ERA5 on the Sentinel-2 grid
t2m, emb = regrid([era5, tessera], s2)  # a list gives a list
```

- Inputs are `Result` objects, Datasets or DataArrays; a DataArray (e.g. an NDVI you
  computed) comes back as a DataArray.
- `method` is a rasterio resampling name: `nearest` (default, right for classes and masks
  such as `SCL`), `bilinear` or `cubic` to interpolate onto a finer grid, `average`, `min`,
  `max`, `med`, `mode` or `sum` to aggregate onto a coarser one.
- Only x/y change: time, band and other dimensions are kept as they are, not aligned with
  the reference's.
- Values come back as floats (integer bands are converted), NaN where the source has no
  data. The result is lazy when the source is.
- A source with a single cell along x or y, such as ERA5 for a level-6 geohash, has no cell
  size, so that cell is taken to cover the whole reference. That is right when the reference
  is for the same geohash or one inside it: cubesip only returns one cell when the request
  area lies inside it. The reference itself needs at least two cells along x and y.

`mask_to_polygon` blanks out the cells of a result outside a polygon, such as a field
boundary, given as WKT in EPSG:4326 (longitude first):

```python
from cubesip.processing import mask_to_polygon

field = "POLYGON ((-3.705 45.298, -3.695 45.298, -3.695 45.304, -3.705 45.304, -3.705 45.298))"
s2_field = mask_to_polygon(s2, field)  # NaN outside the field
s2_field = mask_to_polygon(s2, field, fill=0)  # 0 instead, keeping integer bands as integers
era5_field = mask_to_polygon(era5, field, all_touched=True)  # keep the cells the field touches
```

- The polygon (POLYGON or MULTIPOLYGON) is projected onto the result's grid, so it works for
  UTM and lat/lon results alike, including 0..360 longitudes.
- A cell is kept when its centre is inside the polygon. `all_touched=True` keeps every cell
  the polygon touches: use it for polygons not much bigger than a cell, such as a field in
  ERA5, whose single cell (no known size) is then kept when the polygon is inside the result.
- Every variable on the x/y grid is masked; the grid itself is not cropped. With the default
  NaN fill, integer bands become floats. The result is lazy when the source is, and a
  DataArray comes back as a DataArray.
- A warning is issued when no cell is kept, which usually means latitude and longitude are
  swapped in the WKT.

## Tests

```bash
uv run pytest              # offline suite
uv run pytest -m live      # real openEO / STAC / Earth Data Hub calls, needs cubesip.yaml
```
