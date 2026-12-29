# `03_copernicus_c3s_cds` — Copernicus Climate Change Service (C3S) Climate Data Store (CDS) CADS STAC API

## Overview
- **Source ID**: `03_copernicus_c3s_cds`
- **Authoritative Endpoints**:
  - `GET https://cds.climate.copernicus.eu/api/catalogue/v1/datasets?limit=500`
  - `GET https://cds.climate.copernicus.eu/api/catalogue/v1/collections/{id}` -> `rel="layout"` `layout_*.json`
- **Output Directory**: `./data/`
- **Provenance & Checksum Log**: `./last_access.txt`

## How to Run
From inside this folder (or from the repository root):
```bash
uv run mine.py
```

## Particularities & Technical Notes
Queries the official ECMWF CADS v1 STAC REST API directly instead of brittle Next.js `_next/data/<build_id>` frontend URLs. After paginated collection listing, concurrently resolves each collection's `collections/{id}` detail endpoint and linked `layout_*.json` document to extract the structured `data_description` table (including multi-product overview accordions) into `_cads_data_description` (`horizontal_resolution`, `temporal_resolution`, `update_frequency`, etc.), alongside STAC extents, licences, DOIs, and keywords.
