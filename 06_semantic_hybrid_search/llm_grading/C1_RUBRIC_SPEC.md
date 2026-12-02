# Thematic-Fit Grading Rubric (`C1_RUBRIC_SPEC_v1`)

## Scope Boundary

`C1` grades **only thematic/biophysical deliverable fit** between a candidate Earth Observation (EO) product and an EO information need (`requested_eo_output`, plus optional `application_need`, `indicator`, `policy_target`, `evidence_requirement`, and `monitoring_category`).

- **Do not penalize `C1`** for operational metadata attributes handled separately via search filters: spatial grid resolution, update cadence, archive start/end years or single-epoch span, regional vs. global geographic extent, or research/completed maturity and licensing.
- **Grade `C1` strictly** on whether the product delivers the requested biophysical variable and thematic output form:
  1. **Single-event disaster activations** (e.g., `EMSR*` local incidents) score **`1`** when systematic monitoring or baseline mapping is requested. *(Exception: when event-based post-disaster physical damage grading is explicitly requested, grade normally on `1–4`.)*
  2. **Non-EO contextual / administrative / tabular layers** (`product_ontology_class == "non_eo_contextual"`, operating-coverage footprint masks, administrative polygons, or country statistical tables without spatial EO mapping) score **`1`**.
  3. **Future climate projections / short-range forecasts** score **`1`** when observed physical state is requested (historical reanalyses observing past state may score `2–4`).
  4. **Wrong physical quantity, chemical species, or Earth domain** scores **`1`**.
  5. **Upstream input / raw-vs-anomaly / cover-vs-condition boundaries:**
     - Column concentration for surface flux, tree cover for carbon sequestration, or generic NDVI/land cover for ecological condition/vulnerability → **`2`** (substantive modelling/integration required).
     - Gridded absolute observations when a precomputed anomaly/standardized index is requested → **`3`** (routine climatological differencing yields the anomaly; only precomputed anomalies score `4`).
     - Unclassified L1/L2 imagery when a thematic variable is requested → **`2`** (or `1` if wrong modality).

## 4-Point Scale

- **`4` — Direct delivery:** Delivers the exact requested biophysical variable and thematic form (routine clipping, reprojection, unit conversion, or epoch differencing of that exact variable allowed).
- **`3` — Routine adaptation or strong direct proxy:** Delivers the variable via fixed routine reclassification/aggregation (e.g., general multi-class land cover containing the requested class), gridded raw observations needing routine climatology differencing for anomaly, dedicated model reanalysis when satellite retrievals with uncertainty are requested, or a documented strong direct biophysical proxy.
- **`2` — Indispensable input or partial component:** Necessary EO input or partial component requiring substantive downstream modelling, attribution, or multi-source fusion (e.g., static baseline stock when flux is requested, narrow sub-variable such as reflectance alone, or sparse in-situ/airborne profiles of the target variable).
- **`1` — Unrelated or unusable:** Wrong variable/gas/domain, geographic coverage mask, non-EO contextual layer or country statistical table, future forecast on an observation need, or one-off disaster activation on a systematic monitoring need.
