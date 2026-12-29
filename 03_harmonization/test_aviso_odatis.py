#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "geonamescache>=2.0.0",
#   "pandas>=2.2.0",
#   "pyarrow>=15.0.0",
#   "pycountry>=24.0.0",
#   "requests>=2.31.0",
#   "urllib3>=2.0.0",
# ]
# ///
"""Offline unit tests for 36_aviso_odatis harvesting, filtering, geo parsing, and harmonization."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

HARM_DIR = Path(__file__).resolve().parent
REPO_ROOT = HARM_DIR.parent
sys.path.insert(0, str(HARM_DIR))
sys.path.insert(0, str(REPO_ROOT / "02_preparation"))

from harmonize_catalogue import (
    classify_geographic_coverage,
    classify_level_and_ontology,
    classify_producer_and_pool,
    detect_sentinel_usage,
)
from prepare_all import (
    classify_aviso_odatis_exclusion,
    crosslink_aviso_thredds,
    parse_36_aviso_odatis,
    parse_aviso_geolocation,
)


def _load_miner():
    p = REPO_ROOT / "01_raw/36_aviso_odatis/mine.py"
    spec = importlib.util.spec_from_file_location("aviso_mine", p)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _dc(
    doi: str,
    title: str,
    rtg: str = "Dataset",
    rts: str | None = "Dataset",
    desc: str = "",
    rel: list[dict[str, str]] | None = None,
) -> dict:
    return {
        "id": doi,
        "attributes": {
            "titles": [{"title": title}],
            "types": {"resourceTypeGeneral": rtg, "resourceType": rts},
            "url": "https://www.aviso.altimetry.fr/en/data/products/example.html",
            "descriptions": [{"description": desc}] if desc else [],
            "relatedIdentifiers": rel or [],
        },
    }


class TestAvisoOdatis(unittest.TestCase):
    def test_thredds_dataset_scan_guard_and_skips(self) -> None:
        m = _load_miner()
        for h in ("L2/L2.xml", "L2P/L2P.xml", "SAR-S1-images/x.xml", "auxiliary/a.xml"):
            self.assertTrue(m.is_skipped_thredds_href(h))
        for h in ("L3/L3.xml", "L4/L4.xml", "L4P/L4P.xml", "INDICATOR/INDICATOR.xml"):
            self.assertFalse(m.is_skipped_thredds_href(h))

        xml = (
            b'<catalog xmlns="http://www.unidata.ucar.edu/namespaces/thredds/InvCatalog/v1.0"'
            b' xmlns:xlink="http://www.w3.org/1999/xlink">'
            b'<dataset name="L4"><catalogRef xlink:href="L2P/L2P.xml" xlink:title="L2P"/>'
            b'<catalogRef xlink:href="auxiliary/a.xml" xlink:title="AUX"/>'
            b'<catalogRef xlink:href="sub/c.xml" xlink:title="Child"/>'
            b'<catalogRef xlink:href="/thredds/catalog/s/catalog.xml" xlink:title="scan-suite">'
            b'<property name="DatasetScan" value="true"/></catalogRef>'
            b'<dataset name="view-suite" ID="view-suite" urlPath="view-suite"/>'
            b"</dataset></catalog>"
        )
        base = "https://tds-odatis.aviso.altimetry.fr/thredds/catalog/L4/L4.xml"
        suites, nxt = m.parse_thredds_catalog(xml, base, "L4", ["L4"])
        self.assertEqual([u for u, _ in nxt], [base.replace("L4.xml", "sub/c.xml")])
        self.assertEqual([s["suite_id"] for s in suites], ["scan-suite", "view-suite"])
        keys = {"suite_id", "level", "suite_title", "trail", "catalog_url"}
        self.assertEqual(set(suites[0]), keys)

    def test_datacite_exclusion_and_osse_filters(self) -> None:
        known = {
            "10.24400/527896/a01-2024.006",
            "10.24400/527896/a01-2022.005",
        }
        p = "10.24400/527896"
        ident = [{"relationType": "IsIdenticalTo", "relatedIdentifier": f"{p}/a01-2024.006"}]
        excl_cases = [
            (_dc(f"{p}/a02-2023.001", "CFOSAT", "Report", "Doc"), "non_dataset_resource_type:Report"),
            (_dc(f"{p}/2024.006", "APACHE", rel=ident), "duplicate_doi_alias"),
            (_dc(f"{p}/a1-2024.006", "APACHE"), "duplicate_doi_alias"),
            (_dc(f"{p}/a01-2022.005.210802", "META3.2"), "duplicate_snapshot_subdoi"),
            (_dc(f"{p}/a01-2025.003", "Tide gauge Senetosa"), "pure_insitu_discrete_stations"),
            (_dc(f"{p}/a01-2020.002", "NATL60", desc="OSSE framework"), "aviso_synthetic_osse_simulation"),
            (_dc(f"{p}/a01-2023.009", "SWOT GDR", rts="Geophysical Data Records"), "aviso_l1_l2_gdr_or_l2p_product"),
            (_dc(f"{p}/aviso-2026.007", "Level-2P Along-track SLA"), "aviso_l1_l2_gdr_or_l2p_product"),
            (_dc(f"{p}/a01-2022.001", "Dynamic Atmospheric Correction"), "aviso_auxiliary_correction_or_ml_imagettes"),
        ]
        for item, want in excl_cases:
            self.assertEqual(classify_aviso_odatis_exclusion(item, known), want)

        keep_cases = [
            _dc(f"{p}/a01-2023.017", "SWOT Level-3 KaRIn SSH", desc="From L2_LR_SSH"),
            _dc(f"{p}/a01-2021.005", "SSH mapping OSE", desc="Real nadir altimeters"),
            _dc(f"{p}/a01-2020.001", "Arctic Ocean gridded SLA", "Text", "Dataset"),
            _dc(f"{p}/a01-2022.017", "CNES_CLS 2022 MSS", rts="Auxiliary product"),
        ]
        for item in keep_cases:
            self.assertIsNone(classify_aviso_odatis_exclusion(item, known))

    def test_geolocation_repair_and_no_fabrication(self) -> None:
        ta_box = {
            "westBoundLongitude": 100.0,
            "southBoundLatitude": -5.0,
            "eastBoundLongitude": 15.0,
            "northBoundLatitude": 30.0,
        }
        gs_box = {
            "westBoundLongitude": "65.0",
            "southBoundLatitude": "33.0",
            "eastBoundLongitude": "55.0",
            "northBoundLatitude": "43.0",
        }
        self.assertEqual(
            parse_aviso_geolocation([{"geoLocationBox": ta_box, "geoLocationPlace": "Tropical Atlantic"}]),
            ([-100.0, -5.0, 15.0, 30.0], "Tropical Atlantic"),
        )
        self.assertEqual(
            parse_aviso_geolocation([{"geoLocationBox": gs_box, "geoLocationPlace": "Gulf Stream"}]),
            ([-65.0, 33.0, -55.0, 43.0], "Gulf Stream"),
        )
        slash = [{"geoLocationPlace": "-100??W/13??E/-5??S/30??N"}]
        self.assertEqual(parse_aviso_geolocation(slash)[0], [-100.0, -5.0, 13.0, 30.0])
        carib = [{"geoLocationPlace": "coastal waters from 11°N to 22°N, 89°W to 57.5°W"}]
        self.assertEqual(parse_aviso_geolocation(carib)[0], [-89.0, 11.0, -57.5, 22.0])
        self.assertEqual(parse_aviso_geolocation([{"geoLocationPlace": "Global"}]), (None, "Global"))

    def test_prepared_invariants_and_harmonization(self) -> None:
        rows = parse_36_aviso_odatis()
        by_id = {r["raw_id"]: r for r in rows}
        # D5(b): 100% DataCite-backed (105 DOIs -> 58 kept + 47 excluded, zero THREDDS-only rows)
        self.assertEqual(len(rows), 105)
        self.assertTrue(all(str(r["raw_id"]).startswith("DATACITE:") for r in rows))
        self.assertEqual(sum(1 for r in rows if r["_exclusion_override"] is None), 58)
        self.assertEqual(sum(1 for r in rows if r["_exclusion_override"] is not None), 47)

        # D5(a): zero synthetic aviso_url_scope keyword; access_url drives global scope with coastal title guard
        self.assertTrue(all("aviso_url_scope" not in (r["keywords_raw"] or "") for r in rows))
        r_hr = by_id["DATACITE:10.24400/527896/aviso-2026.012"]
        geo_hr = classify_geographic_coverage(
            None, r_hr["title"], None, r_hr["raw_id"], "36_aviso_odatis",
            kw_raw=r_hr["keywords_raw"], access_url=r_hr["landing_url_raw"],
        )
        self.assertIsNone(geo_hr[4])
        r_lr = by_id["DATACITE:10.24400/527896/a01-2023.017"]
        geo_lr = classify_geographic_coverage(
            None, r_lr["title"], None, r_lr["raw_id"], "36_aviso_odatis",
            kw_raw=r_lr["keywords_raw"], access_url=r_lr["landing_url_raw"],
        )
        self.assertEqual(geo_lr[4:7], ("global", "global_landing_url_declared", "upstream_landing_url_scope"))

        # B4: synthetic NATL60 OSSE excluded; real-altimeter OSE kept
        self.assertEqual(by_id["DATACITE:10.24400/527896/a01-2020.002"]["_exclusion_override"], "aviso_synthetic_osse_simulation")
        self.assertIsNone(by_id["DATACITE:10.24400/527896/a01-2021.005"]["_exclusion_override"])

        # B5: Prose-Separation Invariant & no false explicit_non_sentinel
        self.assertIsNone(by_id["DATACITE:10.24400/527896/a01-2022.002"]["spatial_resolution_raw"])
        r_sw4 = by_id["DATACITE:10.24400/527896/a01-2024.007"]
        self.assertIsNone(r_sw4["platform_sensor_raw"])
        sent = detect_sentinel_usage(r_sw4["raw_id"], r_sw4["title"], None, None, None)
        self.assertEqual(sent[2], "unassessed_no_platform_metadata")

        # B6: upstream accented co-authors preserved verbatim
        self.assertIn("Busch??", by_id["DATACITE:10.24400/527896/a01-2022.005"]["producing_org_raw"])

        # D4 & S5: FES2022 model ontology; Copernicus Marine co-produced DOIs -> CMEMS, others -> eu_non_copernicus
        ont = classify_level_and_ontology("36_aviso_odatis", "DATACITE:10.24400/527896/a01-2024.004", "FES2022 Ocean Tide", "is a tidal model", None, None)
        self.assertEqual(ont[2], "eo_reanalysis_or_model")
        pool_cmems = classify_producer_and_pool("36_aviso_odatis", "DATACITE:10.24400/527896/a01-2024.010", "2022 Hybrid MDT CNES-CLS22-CMEMS2020", None, "CLS; Copernicus Marine Service", None, None)
        self.assertEqual(pool_cmems[1:6], ("CNES / CLS AVISO+ (ODATIS)", "copernicus_services", "CMEMS", False, "copernicus_service"))
        pool_wave = classify_producer_and_pool("36_aviso_odatis", "DATACITE:10.24400/527896/a01-2022.013", "Wave experimental products: along-track significant wave height 5Hz", None, "Copernicus Marine Service/Centre National D'Etudes Spatiales/Collecte Localisation Satellite", None, None)
        self.assertEqual(pool_wave[1:6], ("CNES / CLS AVISO+ (ODATIS)", "copernicus_services", "CMEMS", False, "copernicus_service"))
        pool_eu = classify_producer_and_pool("36_aviso_odatis", "DATACITE:10.24400/527896/a01-2023.017", "SWOT Level-3 KaRIn Low Rate SSH Basic", None, "CNES; CLS", None, None)
        self.assertEqual(pool_eu[1:6], ("CNES / CLS AVISO+ (ODATIS)", "eu_non_copernicus", None, False, "eu27_national_or_eu_agency"))

        by_doi, unm = crosslink_aviso_thredds(
            [{"suite_id": "dataset-sargassum-legos-venus-caribbean-hr-v1_0-martiniq", "level": "L4P"}, {"suite_id": "dataset-l4-altimetry-seaice-ctoh", "level": "L4"}],
            {"10.24400/527896/a01-2025.011"},
        )
        self.assertIn("10.24400/527896/a01-2025.011", by_doi)
        self.assertEqual([u["suite_id"] for u in unm], ["dataset-l4-altimetry-seaice-ctoh"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
