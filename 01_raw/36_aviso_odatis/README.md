# `36_aviso_odatis` - CNES / CLS AVISO+ & ODATIS Ocean Altimetry and Climate Indicators

## Overview
- **Source ID**: `36_aviso_odatis`
- **Authoritative Endpoints**:
  - `GET https://api.datacite.org/dois` (`prefix=10.24400`, `doi:10.24400/527896/*` excluding `ConferencePaper`)
  - `GET https://tds-odatis.aviso.altimetry.fr/thredds/catalog/catalog.xml` (`L3`, `L4`, `L4P`, `INDICATOR` branches)
- **Output Directory**: `./data/`
- **Provenance & Checksum Log**: `./last_access.txt`

## How to Run
From inside this folder (or from the repository root):
```bash
uv run mine.py
```

## Particularities & Technical Notes
Harvests two authoritative CNES / CLS AVISO+ (Data Terra ODATIS) feeds:
1. All `105` non-conference DataCite DOIs under `10.24400/527896/*` (omitting `a03-*` OSTST/SWOT conference abstracts while retaining all Dataset, Text, Report, Image, and Book records). Pagination uses `page[size]=25`, `disable-facets=true`, and per-page shard-completeness checks so DataCite Elasticsearch timeouts cannot silently truncate results.
2. The AVISO+ ODATIS THREDDS catalog strictly across `L3/L3.xml`, `L4/L4.xml`, `L4P/L4P.xml`, and `INDICATOR/INDICATOR.xml` (`55` suites), stopping at `<property name="DatasetScan" value="true" />` and skipping `L2/`, `L2P/`, `SAR-S1-images/`, and `auxiliary/`.

In `02_preparation/prepare_all.py`, every emitted record is 100% DataCite DOI-backed (`105` harvested DOIs -> `58` kept L3/L4/Indicator DOIs + `47` excluded). The THREDDS catalog is used purely for processing-level enrichment (`49/55` matched suites cross-linked onto DataCite DOIs); the 4 un-DOI'd experimental THREDDS suites and 2 discontinued 2019 views (`NRT-MWind`, `NRT-MSWH`) are not emitted. Native `spatial_resolution_raw`, `temporal_start_raw`, `temporal_end_raw`, and `platform_sensor_raw` are never fabricated from free-text descriptions. Lower-level L2/L2P/GDR/IGDR/OGDR/SGDR products, synthetic OSSE simulations (`NATL60`, simulated SWOT), Corsica tide gauge records, altimeter auxiliary corrections, Sentinel-1 ML training imagettes, non-dataset publications, and duplicate alias/sub-snapshot DOIs (`47` DOIs total) are excluded deterministically and logged in `02_preparation/data/excluded_records_log.parquet`.
