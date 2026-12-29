# `04_copernicus_cams_ads` — Copernicus Atmosphere Monitoring Service (CAMS) Atmosphere Data Store (ADS) CADS STAC API

## Overview
- **Source ID**: `04_copernicus_cams_ads`
- **Authoritative Endpoints**:
  - `GET https://ads.atmosphere.copernicus.eu/api/catalogue/v1/datasets?limit=500`
  - `GET https://ads.atmosphere.copernicus.eu/api/catalogue/v1/collections/{id}` -> `rel="layout"` `layout_*.json`
- **Output Directory**: `./data/`
- **Provenance & Checksum Log**: `./last_access.txt`

## How to Run
From inside this folder (or from the repository root):
```bash
uv run mine.py
```

## Particularities & Technical Notes
Queries the official ECMWF CADS v1 STAC REST API for CAMS ADS directly, avoiding Next.js build-hash breakage. After paginated collection listing, concurrently resolves each collection's `collections/{id}` detail endpoint and linked `layout_*.json` document to extract the structured `data_description` table into `_cads_data_description` (`horizontal_resolution`, `temporal_resolution`, `update_frequency`, etc.).
