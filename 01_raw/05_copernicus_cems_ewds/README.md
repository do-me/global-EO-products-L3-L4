# `05_copernicus_cems_ewds` — Copernicus Emergency Management Service (CEMS) Early Warning Data Store (EWDS) CADS STAC API

## Overview
- **Source ID**: `05_copernicus_cems_ewds`
- **Authoritative Endpoints**:
  - `GET https://ewds.climate.copernicus.eu/api/catalogue/v1/datasets?limit=500`
  - `GET https://ewds.climate.copernicus.eu/api/catalogue/v1/collections/{id}` -> `rel="layout"` `layout_*.json`
- **Output Directory**: `./data/`
- **Provenance & Checksum Log**: `./last_access.txt`

## How to Run
From inside this folder (or from the repository root):
```bash
uv run mine.py
```

## Particularities & Technical Notes
Queries the ECMWF-hosted Early Warning Data Store (EWDS) CADS v1 STAC REST API (13 collections: 12 listed active collections plus 1 carry-forward deprecated collection `cems-glofas-seasonal-reforecast` fetched directly via `collections/{id}`, covering GloFAS hydrological river discharge reanalysis/forecasts/sub-seasonal/seasonal, EFAS European floods, and CEMS Fire Danger Indices). After paginated collection listing, concurrently resolves each collection's `collections/{id}` detail endpoint and linked `layout_*.json` document to extract the structured `data_description` table into `_cads_data_description` (`horizontal_resolution`, `temporal_resolution`, `update_frequency`, etc.). Note: JRC/EODC-hosted CEMS pillars (GFM, GHSL, EDO/GDO, EFFIS/GWIS) are mined in sources 06, 07, and 08.
