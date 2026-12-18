# Drivers

A request names one driver. The driver decides what `dataset` means and where the data come
from. To add a new source, see [writing-a-driver.md](writing-a-driver.md).

| Driver | `dataset` | Data come from | Config section |
|---|---|---|---|
| `openeo` | openEO collection id, e.g. `SENTINEL2_L2A` | the openEO back-end at `openeo.url`: any back-end listed on the [openEO Hub](https://hub.openeo.org); default Copernicus Data Space Ecosystem (CDSE) | `openeo` |
| `cdse_federation` | openEO collection id, e.g. `TERRASCOPE_S2_NDVI_V2`, `AGERA5` | the [CDSE openEO Federation](https://documentation.dataspace.copernicus.eu/APIs/openEO/federation/openeo_federation.html) (`openeofed.dataspace.copernicus.eu`), which routes each request to CDSE or Terrascope, so it has the CDSE collections plus Terrascope's | `cdse_federation` |
| `stac` | STAC collection URL, e.g. Planetary Computer `.../collections/landsat-c2-l2` | any STAC catalogue, read by openEO `load_stac` on the back-end named in `stac.backend` (`openeo` or `cdse_federation`) | `stac` |
| `edh` | Earth Data Hub dataset path, e.g. `era5/era5-single-levels-atmosphere-v0` | Earth Data Hub Zarr, streamed with xarray | `earthdatahub` |
| `tessera` | TESSERA store version, e.g. `v1.1` (or a store URL) | [TESSERA](https://github.com/ucam-eo/tessera) embeddings, read with [geotessera](https://github.com/ucam-eo/geotessera)'s Zarr API from the public Source Cooperative stores | none |
| `beeldmateriaal` | `ortho_hr` (8 cm, spring) or `ortho_lr` (25 cm, summer) | [Beeldmateriaal Nederland](https://www.beeldmateriaal.nl/dataroom) aerial orthophotos of the Netherlands (RGB and near-infrared), the open-data GeoTIFF tiles behind PDOK Luchtfoto RGB / CIR, read window by window over HTTP | none |
| `gfw` | GFW Data API dataset id, optionally with a version, e.g. `umd_tree_cover_loss` or `umd_tree_cover_loss/v1.12` | [Global Forest Watch](https://www.globalforestwatch.org) raster layers (tree cover loss, tree cover density, integrated deforestation alerts, primary forests, forest carbon...), read window by window from the 10° GeoTIFF tiles behind the [GFW Data API](https://data-api.globalforestwatch.org) | `gfw` (API key) |
| `aqueduct` | flood type and scenario, e.g. `riverine/rcp8p5/NorESM1-M/2050` or `coastal/historical/nosub` | [WRI Aqueduct Floods hazard maps](https://datasets.wri.org/datasets/aqueduct-floods-hazard-maps) v2: global riverine and coastal inundation depth (~1 km) per return period, read window by window from the GeoTIFFs on `aqueduct.wridata.org` | none |
| `gfm` | `GFM` | [Copernicus Global Flood Monitoring](https://global-flood.emergency.copernicus.eu/): Sentinel-1 flood and water extent, likelihood, exclusion mask and advisory flags at 20 m, one time step per Sentinel-1 pass, read window by window from the cloud-optimised GeoTIFFs listed in [EODC's public STAC catalogue](https://stac.eodc.eu/api/v1/collections/GFM) | none |
| `sentinelhub` | Sentinel Hub BYOC collection id, `byoc-<uuid>` or `<uuid>`, or a known name: `ssm_global_1km_daily_v2` | [Sentinel Hub](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub.html) on CDSE: BYOC collections, such as the CLMS products that CDSE serves only there (e.g. the global 1 km daily surface soil moisture), read with the Process API on their native grid | `sentinelhub` (optional: reuses the `openeo` CDSE login) |
| `url` | `http(s)` URL of a GeoTIFF/COG, NetCDF or Zarr store, or `<zip URL>!<GeoTIFF inside the zip>` | one file on a web server, read with HTTP range requests (GDAL `/vsicurl/` and `/vsizip/`, netCDF-C byte-range mode, Zarr over HTTP); meant for global hazard and exposure maps such as those in the [Climate Risk STAC](https://climate-risk-data.github.io/climate-risk-stac/) | none |
| `local` | path to a Zarr store, NetCDF or GeoTIFF | the local file system, read with xarray | none |

## openEO-based drivers: `openeo`, `cdse_federation`, `stac`

The three openEO-based drivers log in with their section's `auth` and download
synchronously. A collection id given to `stac`, or a URL given to `openeo` /
`cdse_federation`, is refused with a message naming the right driver. The federation uses
the same CDSE account but its own login client, so the first `cdse_federation` download asks
for a device-code login once; the refresh token is then stored. When no pixel in the area
and period is valid (e.g. a single fully cloudy scene), the federation returns an empty
file; cubesip raises `EmptyResultError` and records nothing.

### Filtering scenes: `max_cloud_cover` and `properties`

Two request options select which scenes (STAC items) the back-end loads, based on their
metadata:

- `max_cloud_cover`: a number, the highest scene cloud cover (%) to keep. It filters whole
  scenes; clouds in the scenes that are kept still have to be masked pixel by pixel (with
  `SCL` for Sentinel-2, `qa_pixel` for Landsat).
- `properties`: one condition per property, written `{"<property>": {"<operator>": value}}`,
  e.g. `{"platform": {"eq": "landsat-9"}}` or `{"eo:cloud_cover": {"lte": 20}}`.

```python
{
    "driver": "stac",
    "dataset": "https://planetarycomputer.microsoft.com/api/stac/v1/collections/landsat-c2-l2",
    "variables": ["lwir11", "qa_pixel"],
    "geohash": "u094v",
    "time": {"start": "2024-01-01", "end": "2024-12-31"},
    "target_dir": "./data",
    "options": {"max_cloud_cover": 80, "properties": {"platform": {"eq": "landsat-9"}}},
}
```

#### Which operators work

cubesip accepts six operators in `properties`: `eq`, `neq`, `lt`, `lte`, `gt` and `gte`. It
checks only that the operator is one of these, then hands the condition to the back-end,
**and the back-end decides what it supports.** On the Copernicus Data Space Ecosystem (the
default back-end) only three of the six work:

| Operator | Meaning | `openeo` driver on CDSE | `stac` driver on CDSE |
|---|---|---|---|
| `eq` | equal to | works | works |
| `lte` | at most | works | works |
| `gte` | at least | works | works |
| `neq` | not equal to | refused | refused |
| `lt` | less than | refused | refused |
| `gt` | greater than | refused | refused |

Tested on 2026-11-20 with Sentinel-2 L2A (`openeo`) and Planetary Computer Landsat C2 L2
(`stac`). Both drivers behave alike because CDSE runs `load_collection` through `load_stac`
internally. The `cdse_federation` driver and other openEO back-ends set with `openeo.url`
have not been tested and may accept a different set. The CDSE error message also lists
`array_contains`, which cubesip does not offer.

A refused operator fails **when `cubesip.run` sends the job, not before**: `cubesip.check`
reports the request as ready to download, because it does not ask the back-end about
operators. The error comes back from the back-end as:

```
openeo.rest.OpenEoApiError: [400] PropertyConditionInvalid: Property filtering only
supports ['eq', 'lte', 'gte', 'array_contains'], not 'neq'.
```

Nothing is written to disk or to the manifest when this happens.

How to get the same selection with the operators that work:

- **`lt` / `gt`** on a number: use `lte` / `gte` with a value just inside the bound, e.g.
  `{"eo:cloud_cover": {"lte": 19.99}}` instead of `{"lt": 20}`.
- **`neq`**: name the value you want with `eq` instead of the one you don't, e.g.
  `{"platform": {"eq": "landsat-9"}}` instead of `{"platform": {"neq": "landsat-8"}}`. If you
  want several values, make one request per value: each is cached separately.

Only one condition per property is allowed, so a range (`gte` and `lte` on the same
property) cannot be written as two conditions; filter on one bound and drop the rest after
loading.

## TESSERA embeddings

[TESSERA](https://github.com/ucam-eo/tessera) is a foundation model that compresses a year of
Sentinel-1 and Sentinel-2 observations into a 128-channel embedding for each 10 m pixel
(global, 2017-2025 for v1.1). The `tessera` driver reads them with geotessera; the stores are
public, so no credentials are needed.

The driver needs the optional `tessera` extra (geotessera, Python 3.12+):
`uv sync --extra tessera`, or `pip install 'cubesip[tessera]'`.

```python
result = cubesip.run(
    {
        "driver": "tessera",
        "dataset": "v1.1",  # store version; v1, v2 or a store URL also work
        "variables": ["embedding"],
        "geohash": "u094v8",
        "time": {"start": "2024-01-01", "end": "2024-12-31"},  # whole calendar years
        "target_dir": "./data",
        "options": {"bands": [0, 1, 2]},  # optional: keep these channels (zero-based)
    }
)
emb = result.dataset["embedding"]  # float32 (time, band, y, x), native UTM, 10 m
```

- `variables` is always `["embedding"]`; values are dequantised floats, NaN where there is no
  embedding (open water, outside coverage). A cell with no embedding at all raises
  `EmptyResultError`.
- `time` must be whole calendar years, one step per year stamped on 1 January: an embedding
  summarises the whole year, and a cached annual file could not serve a partial period.
- `options`: `bands` (channels to keep, in order) and `depth` (a published embedding prefix
  of v2 stores, e.g. 16).
- The grid is the UTM zone of the geohash centre (TESSERA uses the northern UTM CRS,
  EPSG:326NN, everywhere). The manifest's dataset is the resolved store URL, so `v1.1` today
  and a future default store are cached separately.
- The whole cube is read into memory before writing: about 2.6 MB per year for a level-6
  geohash, but about 2.7 GB per year for a level-4 cell at mid-latitudes; `check()` warns
  above 2 GB.

## Beeldmateriaal orthophotos (PDOK Luchtfoto)

Beeldmateriaal Nederland flies the whole of the Netherlands twice a year and publishes the
orthophoto mosaics as open data (CC BY 4.0), as GeoTIFF tiles in RD New (EPSG:28992). Each
mosaic comes in two products: RGB and colour-infrared (CIR, bands near-infrared, red, green).
The request's `dataset` picks the mosaic, and with it the resolution and the season:

| `dataset` | Resolution | Flight | Tiles | RGB | Near-infrared (CIR) |
|---|---|---|---|---|---|
| `ortho_hr` | 8 cm (5 cm in some areas) | spring, leafless | 1 x 1 km | 2021 onwards | 2025 onwards |
| `ortho_lr` | 25 cm | summer, leaves on | 4 x 4 km | 2022 onwards | 2022 onwards |

PDOK's *Luchtfoto RGB* and *Luchtfoto CIR* WMS/WMTS services show the same imagery, but they
only serve JPEG renderings, at most 2500 x 2500 px per request. The `beeldmateriaal` driver
reads the GeoTIFF tiles themselves, and only the part of each tile that the geohash covers.
No account is needed.

```python
result = cubesip.run(
    {
        "driver": "beeldmateriaal",
        "dataset": "ortho_hr",  # 8 cm; "ortho_lr" for 25 cm
        "variables": ["red", "nir"],  # any of red, green, blue, nir
        "geohash": "u178kdc",  # Utrecht, ~150 x 150 m
        "time": {"start": "2025-01-01", "end": "2025-12-31"},  # whole calendar years
        "options": {"resolution": 0.08},  # optional, metres; default the mosaic's own
    }
)
ds = result.dataset  # uint8 (time, y, x) per variable, RD New, 8 cm
ndvi = (ds["nir"].astype("float32") - ds["red"]) / (ds["nir"].astype("float32") + ds["red"])
```

- `variables`: `red`, `green`, `blue` come from the RGB tiles, `nir` from the CIR tiles. Red
  and green are in both, so `["nir", "red"]` reads only the CIR tiles. Values are 8-bit
  digital numbers as published (JPEG-compressed at quality 95), not reflectances, so an
  NDVI computed from them is a relative index. It is useful within one image, less so
  between years.
- `time`: whole calendar years, one step per year stamped on 1 January. A year or product
  without tiles is refused with the years that exist (see the table); for near-infrared
  before 2025, use `ortho_lr`. Older 25 cm years (2016-2020) are only published as
  nationwide ECW mosaics of 100-250 GB in the dataroom, which the driver does not read. The tiles of the
  current year are delivered over several months; `check()` warns about the share of the
  area without tiles, and those pixels are 0.
- `options.resolution`: output pixel size in metres, by default the mosaic's own (0.08 or
  0.25). It must divide 1 km into whole pixels (0.05, 0.08, 0.1, 0.25, 0.5, 1, ...). At the
  tile's own resolution, pixels are copied untouched; otherwise they are averaged (5 cm
  tiles at the default 0.08). The whole tile window is still read at full resolution, since
  the tiles have no overviews.
- Grid: RD New, with pixel edges on multiples of the resolution, so cells and years line up
  exactly and a child geohash is cut from the cached file.
- Size: 8 cm is fine-grained. A level-7 geohash (~150 m) is about 2.3 MB per variable per
  year at 8 cm and 0.23 MB at 25 cm; a level-6 one (~1.2 x 0.6 km) about 110 MB at 8 cm and
  12 MB at 25 cm. The cube is held in memory before writing, and `check()` warns above
  2 GB. For larger areas use `ortho_lr`, a coarser `resolution` or `cubesip.split()`.
- Tiles are found through the GeoJSON indexes that the [download
  portal](https://basisdata.nl/hwh-portal/download/index.html) loads, one per mosaic, year
  and product. They list the same tile URLs as the portal's download-as-text option (e.g.
  `.../hwh-ortho/2024/Ortho/1/09/beelden_tif_tegels/2024_122000_517000_RGB_hrl.tif`). The
  8 cm indexes are 20-55 MB, the 25 cm ones about 2 MB. Each is downloaded once and kept as
  a small CSV in `<data_dir>/_index/`; those of the last two years are refreshed after a
  week. About 2% of the 8 cm tiles are listed twice (two neighbouring flight blocks); the
  most recently modified file is used. The URLs of the tiles read are stored in the NetCDF
  attribute `source_tiles`.

## Global Forest Watch: `gfw`

[Global Forest Watch](https://www.globalforestwatch.org) (GFW) publishes its global forest
layers through the [GFW Data API](https://data-api.globalforestwatch.org). Each dataset
version holds *raster tile sets*: GeoTIFF tiles of 10 x 10 degrees, one set per **pixel
meaning** (what a value stands for) and per **grid** (`10/40000` is 40000 pixels per tile,
about 30 m; `10/100000` about 10 m). The `gfw` driver finds the tiles the geohash touches,
asks the API for each one and reads only the pixels over the cell, with HTTP range requests.

```python
result = cubesip.run(
    {
        "driver": "gfw",
        "dataset": "umd_tree_cover_loss",  # latest version; or "umd_tree_cover_loss/v1.12"
        "variables": ["year"],  # pixel meanings
        "geohash": "6w759",  # Rondonia, Brazil, ~4.9 x 4.9 km
        "time": None,  # GFW layers are static maps
    }
)
loss_year = result.dataset["year"]  # uint16 (lat, lon): 0 = no loss, else 2001..2025
```

Some useful datasets and their pixel meanings (`cubesip.check` lists the ones a version
has; the full catalogue is at `https://data-api.globalforestwatch.org/datasets`):

| `dataset` | `variables` | What |
|---|---|---|
| `umd_tree_cover_loss` | `year`; `year__tcd30_2000` (only where tree cover was >= 30 % in 2000; also tcd10...tcd75) | year of tree cover loss, 30 m, annual (Hansen/UMD) |
| `umd_tree_cover_density_2000` | `percent`, `threshold` | tree canopy cover in 2000, 30 m |
| `gfw_integrated_alerts` | `date_conf` | GLAD-L + GLAD-S2 + RADD deforestation alerts, 10 m, daily |
| `umd_glad_dist_alerts` | `date_conf` and others | DIST-ALERT vegetation disturbance, 30 m |
| `gfw_primary_forests` | `primary_forest` | humid tropical primary forest 2001 |
| `gfw_forest_carbon_gross_emissions`, `..._gross_removals`, `..._net_flux` | see `check` | forest carbon flux, 30 m |

- **API key**: listing datasets, versions and tiles needs no account, but downloading tiles
  needs a GFW API key, set as `gfw.api_key` in `cubesip.yaml` or as `$GFW_API_KEY`. Keys
  are free: sign up with `POST /auth/sign-up`, get a token with `POST /auth/token`, then
  create a key with `POST /auth/apikey` (see the
  [authentication docs](https://data-api.globalforestwatch.org/#tag/Authentication)). Keys
  expire after a year; a key restricted to some domains is refused elsewhere.
- **Versions**: a dataset without a version (or with `latest`) is resolved to the concrete
  version before the cache is looked up, and that is what the manifest records
  (`umd_tree_cover_loss/v1.13`). A new yearly release is therefore downloaded again, never
  mixed with the old one. Alerts get a new version every day (`v20261130`), so each day's
  request is a new download; pin a version to reuse a file. Resolving `latest` needs the
  network, also for a cached request.
- **`time`** must be `null`: dates are pixel values (loss year, alert date), not a time
  dimension. Select years or dates after loading, e.g. `loss_year.where(loss_year >= 2020)`.
- **`options.grid`**: the grid to read. The default is `10/40000` (GFW's native 30 m grid)
  when it has every requested variable, otherwise the finest grid that has them all (e.g.
  `10/100000` for the 10 m alerts). 30 m layers are also published on `10/100000`,
  resampled to match the alerts: ask for it only to stack them pixel by pixel with alerts.
- **`options.decode`** (default `true`): when the layer's metadata has a value table whose
  meanings are numbers, the values are replaced by them (loss year 1..25 becomes
  2001..2025, as `uint16`, 0 where there is no loss). With `false`, values are kept as
  published, with the nodata value in the `gfw_nodata` attribute.
- **Integrated alerts** pack two things into `date_conf`: `10000 * confidence + days since
  2014-12-31` (confidence 2 low, 3 high, 4 highest). `cubesip.drivers.gfw.decode_date_conf`
  splits them into `alert_date` (datetime64, NaT where there is no alert) and
  `alert_confidence`.
- **Output**: lat/lon (EPSG:4326) on the layer's own pixel grid, so cells and layers on the
  same grid line up exactly and a child geohash is cut from the cached file. Where no tile
  exists (sea, outside the tropics for the alerts) values are the layer's nodata (0);
  `check()` reports the share of the area without tiles. Size is small at 30 m: a level-5
  cell is about 180 x 180 pixels, a level-4 cell about 1400 x 700. The cube is held in
  memory before writing, and `check()` warns above 2 GB.
- Tile lists come from each tile set's public `tiles.geojson` and are kept as small CSVs in
  `<data_dir>/_index/`. The tiles read are listed in the NetCDF attribute `source_tiles`.

[examples/forest_loss.py](../examples/forest_loss.py) combines the three main layers for a
site in the Brazilian Amazon: yearly tree cover loss in hectares (where tree cover was
>= 30 % in 2000), a map of the loss year, and monthly alerts per confidence.

## WRI Aqueduct Floods: `aqueduct`

[Aqueduct Floods](https://www.wri.org/applications/aqueduct/floods/) (WRI, version 2, 2020)
models river and coastal flooding worldwide, today and in 2030, 2050 and 2080 under RCP 4.5
and RCP 8.5. WRI publishes the results as 689 global GeoTIFFs at
[aqueduct.wridata.org/AqueductFloods20](https://aqueduct.wridata.org/AqueductFloods20/index.html):
inundation depth in metres, 30 arc seconds (~1 km), EPSG:4326, one file per flood type,
scenario, climate model or subsidence setting, year and return period. Licence CC BY 4.0;
no account is needed.

The driver groups the files that differ only in return period: `dataset` names the scenario,
`variables` the return periods, so one request gives the whole depth-frequency curve of a cell
in one NetCDF.

```python
result = cubesip.run(
    {
        "driver": "aqueduct",
        "dataset": "riverine/rcp8p5/NorESM1-M/2050",
        "variables": ["rp10", "rp100", "rp1000"],
        "geohash": "u173",
        "time": None,  # the year is part of the dataset
        "target_dir": "./data",
    }
)
depth = result.dataset["rp100"]  # float32 (lat, lon), metres
```

| `dataset` | Maps |
|---|---|
| `riverine/historical` | river floods, baseline climate (1960-1999, WATCH forcing) |
| `riverine/<rcp4p5\|rcp8p5>/<GCM>/<2030\|2050\|2080>` | river floods projected with one of the GCMs `NorESM1-M`, `GFDL-ESM2M`, `HadGEM2-ES`, `IPSL-CM5A-LR`, `MIROC-ESM-CHEM` |
| `coastal/historical/<nosub\|wtsub>` | coastal floods, today's sea level, without or with land subsidence |
| `coastal/historical/wtsub/<2030\|2050\|2080>` | today's sea level with the subsidence expected by then |
| `coastal/<rcp4p5\|rcp8p5>/<nosub\|wtsub>/<2030\|2050\|2080>[/<p5\|p50\|p95>]` | projected sea-level rise, at its 5th, 50th or 95th percentile (p95, WRI's default, when left out) |

- **Spelling**: case does not matter, and `river`/`coast`, `baseline`, `rcp45`/`rcp4.5` and
  `rcp85`/`rcp8.5` are accepted. The manifest and file names use the canonical form, e.g.
  `coastal/rcp8p5/wtsub/2050/p95` and `aqueduct_coastal-rcp8p5-wtsub-2050-p95_<geohash>_...`.
- **variables**: `rp2`, `rp5`, `rp10`, `rp25`, `rp50`, `rp100`, `rp250`, `rp500`, `rp1000`
  (years); coastal maps also have `rp1_5`. `time` must be `null`; there are no options.
- **Values**: depth in metres, 0 on dry land, NaN where the map has no data (sea, outside
  the model domain). A cell that is NaN everywhere raises `EmptyResultError`. The maps assume
  **no flood protection** (dikes, levees), so in a protected delta they show where water
  would go, not how often it does. In the riverine maps many pixels carry a few centimetres:
  pick a depth threshold before counting a pixel as flooded.
- **Output**: lat/lon on the maps' own pixel grid, every pixel touching the geohash cell, so
  a child geohash is cut from the cached file. The files read are listed in the NetCDF
  attribute `source_files`; `source`, `license` and `references` say where they come from.
- **Speed**: the GeoTIFFs are not cloud-optimised (strips one row high), so a read transfers
  whole rows of the global map, about 4 kB per row. A level-4 cell takes a few seconds per
  return period (they are read in parallel); a level-2 cell reads about 1000 rows per map.

[examples/aqueduct_floods.py](../examples/aqueduct_floods.py) compares depth-frequency curves
for two Dutch sites: coastal floods around Rotterdam today and in 2080 under RCP 8.5 (at three
sea-level rise percentiles), and river floods near Nijmegen at baseline and in 2050 for each
of the five GCMs.

## Copernicus Global Flood Monitoring: `gfm`

The [Global Flood Monitoring](https://global-flood.emergency.copernicus.eu/) (GFM) service of
the Copernicus Emergency Management Service maps floods worldwide from every Sentinel-1 IW
GRD acquisition, in near real time and back to 2015, as the ensemble of three algorithms
(DLR, LIST and TU Wien). EODC publishes the outputs in its public STAC catalogue, collection
[`GFM`](https://stac.eodc.eu/api/v1/collections/GFM): one item per Sentinel-1 scene and
Equi7Grid tile (300 x 300 km), with one cloud-optimised GeoTIFF per layer. No account is
needed. The driver searches the items over the geohash and the period, and reads only the
cell's window of each GeoTIFF.

```python
result = cubesip.run(
    {
        "driver": "gfm",
        "dataset": "GFM",
        "variables": ["ensemble_flood_extent", "exclusion_mask", "reference_water_mask"],
        "geohash": "ezp8",  # south of Valencia
        "time": {"start": "2024-10-20", "end": "2024-11-17"},
        "target_dir": "./data",
    }
)
flood = result.dataset["ensemble_flood_extent"]  # uint8 (time, y, x): 0 no, 1 flood, 255 nodata
```

| Variable | What it is | Values |
|---|---|---|
| `ensemble_flood_extent` | observed flood extent (water that is not normally there) | 0 no, 1 yes |
| `ensemble_water_extent` | all observed water, including normal water | 0 no, 1 yes |
| `ensemble_likelihood` | likelihood of the flood classification | 0-100 |
| `exclusion_mask` | where floods cannot be detected (radar shadow, steep slopes, dense urban areas...) | 0 no, 1 excluded |
| `advisory_flags` | conditions that make the result less reliable | 0 none |
| `reference_water_mask` | normal water, from Sentinel-1 2017-2021; no time dimension | 0, 1, 2 seen |
| `dlr_*`, `list_*`, `tuw_*` (`flood_extent`, `likelihood`) | each algorithm's own output | as above |

- **Time steps**: one per Sentinel-1 pass over the cell. The scenes of one pass (about 25 s
  apart) are merged, and the step is stamped with the first acquisition time (UTC). Passes
  whose scenes only touch the Equi7 tile, with no valid pixel in the cell, are dropped, so
  `check` gives an upper bound on size. When no pass has valid pixels, `run` raises
  `EmptyResultError`.
- **Static mask**: `reference_water_mask` is written without a time dimension. Asked for
  alone, it takes `time: null`.
- **Values** are kept as published, `uint8`, with 255 for nodata (not observed in that
  pass, or sea). 255 is recorded in the attribute `gfm_nodata`, not as `_FillValue`, so the
  layers stay integers when read back. Where `exclusion_mask` is 1, a 0 in the flood extent
  means *unknown*, not *dry*. The meaning of the likelihood, advisory-flag and
  reference-water codes is in the [GFM product documentation](https://extwiki.eodc.eu/en/GFM).
  The values shown above were checked on the data; the codes of the flags and the reference
  water mask were not.
- **Grid**: the Equi7Grid of the continent (an azimuthal equidistant projection, e.g.
  Europe, EPSG:27704), 20 m pixels aligned with the tiles. When a cell lies on the border of
  two continental grids, the one whose tiles cover most of it is used, and `check` names the
  other. The items read are listed in the NetCDF attribute `source_items`.
- **Size**: a level-4 cell (~39 x 20 km) is about 1750 x 1430 pixels, 2.5 MB per layer and
  pass before compression; four weeks over Valencia (9 passes with data, 3 layers) gave a
  2 MB NetCDF in under a minute.

[examples/gfm_valencia_floods_2024.ipynb](../examples/gfm_valencia_floods_2024.ipynb) maps
the October 2024 floods south of Valencia: flooded area per pass, the largest flood and how
often each pixel was flooded.

## Sentinel Hub BYOC collections (CLMS): `sentinelhub`

CDSE serves many [Copernicus Land Monitoring Service](https://land.copernicus.eu/) (CLMS)
products as Sentinel Hub "Bring Your Own COG" (BYOC) collections. Some are also openEO
collections (e.g. `CLMS_SSM_EUROPE_1KM_DAILY_V1`, for the `openeo` driver), but others are
only on Sentinel Hub. One of these is the global 1 km daily
[surface soil moisture v2](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/clms/bio-geophysical-parameters/soil-moisture/surface-soil-moisture/ssm_global_1km_daily_v2.html)
(SSM, from Sentinel-1, 2015 to present). The `sentinelhub` driver reads them with the
[Process API](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Process.html):
it lists the days with data in the catalogue, then fetches every day of the period over the
cell in one call (several for long periods), with an evalscript that returns the raw values.

```python
result = cubesip.run(
    {
        "driver": "sentinelhub",
        "dataset": "ssm_global_1km_daily_v2",  # or byoc-870b5ab7-e33d-4cf8-a30a-bab11d3c8101
        "variables": ["SSM"],
        "geohash": "u094",  # Beauce, France
        "time": {"start": "2024-05-01", "end": "2024-06-30"},
        "target_dir": "./data",
    }
)
ssm = result.dataset["SSM"]  # uint8 (time, lat, lon): % saturation x 2, 255 nodata
ssm_percent = ssm.where(ssm <= 200) * 0.5
```

- **Datasets**: a BYOC collection id, written `byoc-<uuid>` or `<uuid>`. Each CLMS product
  page under [Sentinel Hub > Data > CLMS](https://documentation.dataspace.copernicus.eu/APIs/SentinelHub/Data/clms.html)
  gives its id. cubesip knows the grid of `ssm_global_1km_daily_v2`, which can be named that
  way. For any other collection, give its native pixel size in degrees as
  `options.resolution` (e.g. `0.0089285714`, 1/112, for the CLMS 1 km global grid,
  `0.0029761905`, 1/336, for 300 m). Pixels are aligned on whole multiples of it from
  -180 / 90, as in the CLMS global products, so no value is resampled. Set it wrong and the
  data are resampled (nearest neighbour) to that grid.
- **Variables** are the band names in the catalogue's `eo:bands` (`check` lists them). The
  SSM product page also lists an uncertainty band `UNC`, but the collection on CDSE has only
  `SSM` (checked December 2026).
- **Time steps**: one per day with data in the collection. SSM has a value only where
  Sentinel-1 passed that day, about every 1-3 days in Europe; the other days are kept, all
  nodata. When every value is nodata (e.g. a cell at sea), `run` raises `EmptyResultError`.
- **Values** are returned as stored (`units: DN` in the evalscript), with the collection's
  data type: SSM is `uint8`, 0-200 for 0-100 % of saturation (scale 0.5), 255 nodata. The
  nodata value is in the attribute `nodata` (not `_FillValue`, so integers stay integers);
  for known collections, `comment` gives the scale.
- **Grid**: EPSG:4326, edges snapped outwards to the native pixels. The Process API returns
  at most 2500 x 2500 pixels per call, so at 1 km a level-1 cell is refused (use
  `cubesip.split`). A level-4 cell (~39 x 20 km) is 40 x 21 pixels at 1 km, about 300 KB per
  year of SSM.
- **Login**: with no `sentinelhub` section, the driver reuses the `openeo` login when that
  points at CDSE (the CDSE openEO login is a Sentinel Hub client). For runs without a browser,
  create an OAuth client in the
  [Sentinel Hub dashboard](https://shapps.dataspace.copernicus.eu/dashboard) and set
  `sentinelhub.client_id` / `client_secret`.
- **Cost**: each call uses Sentinel Hub processing units from the monthly quota of the CDSE
  account; the small 1 km cubes cubesip asks for use very few.

[examples/ssm_polygon_monthly_mean.ipynb](../examples/ssm_polygon_monthly_mean.ipynb)
computes the monthly mean soil moisture of a polygon on the northern Spanish plateau.

## Files on a web server: `url`

The `url` driver reads one file that a server publishes as is, without downloading it whole.
It is the `local` driver for files on the web: a GeoTIFF becomes one variable per band, a
NetCDF or Zarr store keeps its variable names, and only the pixels of the geohash cell are
transferred. No account is needed; only public files can be read.

It was written for the global hazard and exposure maps that the [Climate Risk
STAC](https://climate-risk-data.github.io/climate-risk-stac/) lists. That catalogue
describes datasets but does not serve them: it has no search API, and its items point to
whole-world files, zip archives or landing pages. So the `url` driver reads the file an item
points to, not the catalogue itself. The catalogue is still the place to find the file and
read the dataset's licence.

| `dataset` written as | Read with | Example |
|---|---|---|
| `https://.../map.tif` | GDAL `/vsicurl/` | a Cloud Optimized GeoTIFF |
| `https://.../maps.zip!folder/map.tif` | GDAL `/vsizip/` over `/vsicurl/` | JRC flood depth, STORM wind speeds |
| `https://.../data.nc` | netCDF-C byte-range mode (`#mode=bytes`) | SPEIbase |
| `https://.../store.zarr` | xarray + zarr over HTTP | any public Zarr |

Two global hazard maps, both checked live on 2026-11-28:

```python
# JRC river flood depth (m) for the 100-year return period, 30 arc seconds (~1 km)
jrc = cubesip.run(
    {
        "driver": "url",
        "dataset": "https://cidportal.jrc.ec.europa.eu/ftp/jrc-opendata/FLOODS/GlobalMaps/"
        "floodMapGL_rp100y.zip!floodMapGL_rp100y.tif",
        "variables": ["band_1"],
        "geohash": "u173",  # around Amsterdam
        "time": None,
    }
)

# STORM 100-year tropical cyclone wind speed (m/s), western Pacific, present climate, 0.1 deg.
# The archive URL on 4TU.ResearchData has no extension; the "!" still names the member.
storm = cubesip.run(
    {
        "driver": "url",
        "dataset": "https://data.4tu.nl/file/0ea98bdd-5772-4da8-ae97-99735e891aff/"
        "0b98c6f5-c7af-45bb-bb6e-dac53e1b8d55!STORM_FIXED_RETURN_PERIODS_WP_100_YR_RP.tif",
        "variables": ["band_1"],
        "geohash": "wdw5",  # Manila
        "time": None,
    }
)
```

- `dataset`: the format comes from the URL's extension. A URL without one (data
  repositories often have none) is recognised from its first bytes. A zip archive needs the
  member named after `!`, and only GeoTIFF members can be read. To list the members of an
  archive: `zipfile.ZipFile(fsspec.open(url).open()).namelist()` reads only its directory.
- `variables`: `band_1`, `band_2`... for GeoTIFFs whose bands have no descriptions (most
  hazard maps), otherwise the descriptions. NetCDF and Zarr use their own variable names.
- `time`: `null` for layers without a time dimension, which most hazard maps are. Each return
  period or scenario is usually a separate file, so it is a separate `dataset` and its own
  manifest row.
- No-data pixels become NaN, as with `local` GeoTIFFs. A cell where the map has no value
  (e.g. no flood) is written as all NaN, not refused.
- The server must answer HTTP range requests (most do). A member of a compressed zip is
  decompressed from its start, so its first read takes a few seconds for a large map (about
  3 s for the 37 MB JRC member).
- Coarse maps and small cells: every pixel that touches the cell is kept, so a level-7
  geohash still gets the one ~1 km pixel that contains it, and child cells are cut from the
  cached file.
- What it does not cover: datasets that are only on the Copernicus Climate Data Store (most
  of the catalogue's derived climate indices) need a queued CDS API request and are not
  supported; vector, event and table data (CEMS rapid mapping, storm tracks) do not fit
  cubesip's gridded model; files behind a login (NASA Earthdata, for GEHE) cannot be read
  and fail as not found or refused.
