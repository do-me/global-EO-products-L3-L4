#!/usr/bin/env -S uv run
# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "geonamescache>=2.0.0",
#   "pycountry>=24.0.0",
# ]
# ///
"""Offline unit test suite for `03_harmonization/geo_scope_geonames.py`."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geo_scope_geonames import classify_country_geonames_scope  # noqa: E402

CLOSED_ENUM = {None, "global", "quasi_global", "hemispheric_or_pantropical", "europe_regional", "regional_or_local"}


class TestGeoScopeGeonames(unittest.TestCase):
    def test_true_global_agencies_and_exclusions_not_downgraded(self) -> None:
        cases = [
            (
                "GDO Indicator SPI-1 based on the forecast of Meteo France (version 3.0.0)",
                "Provides early warning over the world derived from Météo France.",
                "global",
                [-180, -90, 180, 90],
                "upstream_bbox",
            ),
            (
                "GCOM-C/SGLI L3 Binned Reflectance (8-Days)",
                "Produced by the Japan Aerospace Exploration Agency (JAXA).",
                "global",
                [-180, -90, 180, 90],
                "upstream_bbox",
            ),
            (
                "UK Natural Environment Research Council (NERC) GloboLakes LSWT v4.0",
                "Global lake surface water temperature dataset.",
                "global",
                [-180, -90, 180, 90],
                "upstream_bbox",
            ),
            (
                "East India Company Logbooks - Images",
                "Global ocean meteorological voyages.",
                "global",
                [-180, -90, 180, 90],
                "upstream_bbox",
            ),
            (
                "Observations assembled by Fisheries and Oceans Canada (DFO) for Global Programme",
                "Global ocean profiles.",
                "global",
                [-180, -90, 180, 90],
                "upstream_bbox",
            ),
            (
                "United States Air Force 14th Weather Squadron Surface Observations",
                "Worldwide station weather feed.",
                "global",
                [-180, -90, 180, 90],
                "upstream_bbox",
            ),
            (
                "Tree Cover Loss",
                "Measures tree cover loss across all global land (except Antarctica).",
                None,
                None,
                "unassessed_no_spatial_extent",
            ),
            (
                "Gridded Gross Domestic Product",
                "Global GDP measurements in U.S. dollars at 30 arc-second resolution.",
                None,
                None,
                "unassessed_no_spatial_extent",
            ),
        ]
        for ttl, desc, cur, bbox, prov in cases:
            res = classify_country_geonames_scope(ttl, desc, cur, bbox, prov)
            self.assertFalse(res.overrides_global, msg=f"False override on: {ttl}")
            self.assertEqual(res.geonames_scope_class, "not_country_restricted", msg=f"False sub-global on: {ttl}")
            self.assertEqual(res.recommended_geo_class, cur, msg=f"Changed geo class on: {ttl}")

    def test_fake_global_country_slices_and_dummy_bbox_corrected(self) -> None:
        cases = [
            ("Global Google Microsoft Combined Building Footprints VIDA: Barbados", "", "global", None, "explicit_title_or_abstract_scope", ("BB",)),
            ("Global Human Settlement - Open Buildings Attribute Table (GHS-OBAT) Poland (POL)", "", "global", None, "explicit_title_or_abstract_scope", ("PL",)),
            ("Global Human Settlement - Open Buildings Attribute Table (GHS-OBAT) Pitcairn Islands (PCN)", "", "global", None, "explicit_title_or_abstract_scope", ("PN",)),
            ("GLObal Building heights for Urban Studies (UT-GLOBUS): SINGAPORE", "", "global", None, "explicit_title_or_abstract_scope", ("SG",)),
            ("Humanitarian crisis in West Darfur, Sudan (2021-12-20)", "", "global", [-180, -90, 180, 90], "upstream_bbox", ("SD",)),
            ("Nation-wide asset mapping for Austria based on BEAM (2022-02-11)", "", "global", [-180, -90, 180, 90], "upstream_bbox", ("AT",)),
        ]
        for ttl, desc, cur, bbox, prov, exp_iso in cases:
            res = classify_country_geonames_scope(ttl, desc, cur, bbox, prov)
            self.assertTrue(res.overrides_global, msg=f"Missed fake-global override: {ttl}")
            self.assertEqual(res.countries_iso2, exp_iso)
            self.assertEqual(res.recommended_geo_class, "regional_or_local")
            self.assertIn(res.recommended_geo_class, CLOSED_ENUM)

    def test_geometric_and_context_disambiguation(self) -> None:
        # US State of Georgia (via NHD context without bbox AND via US bbox)
        r_nhd = classify_country_geonames_scope(
            "National Hydrography Dataset(NHD) Georgia : NHDArea",
            "Tags: Hydrography, United States, USGS, NHD",
            None,
            None,
        )
        self.assertEqual(r_nhd.countries_iso2, ("US",))
        self.assertEqual(r_nhd.recommended_geo_class, "regional_or_local")

        r_ga_bbox = classify_country_geonames_scope(
            "Coastal Survey off Georgia",
            "",
            "regional_or_local",
            [-82.0, 30.5, -80.5, 32.0],
        )
        self.assertEqual(r_ga_bbox.countries_iso2, ("US",))

        # Caucasus country Georgia (GE)
        r_ge = classify_country_geonames_scope(
            "Landslide in Racha region, Georgia (2023-08-21)",
            "",
            "global",
            [-180, -90, 180, 90],
            "upstream_bbox",
        )
        self.assertEqual(r_ge.countries_iso2, ("GE",))
        self.assertEqual(r_ge.recommended_geo_class, "regional_or_local")

        # Prince of Wales Island, Alaska must NOT match Wales (GB)
        r_pow = classify_country_geonames_scope(
            "Lidar DEM of Prince of Wales Island, Alaska",
            "",
            "regional_or_local",
            [-134.0, 54.5, -132.0, 56.5],
        )
        self.assertNotIn("GB", r_pow.countries_iso2)

        # Broad CMEMS IBI European bbox must NOT narrow to single country IE
        r_ibi = classify_country_geonames_scope(
            "Atlantic - Iberian Biscay Irish - Ocean Physics Analysis",
            "",
            "europe_regional",
            [-19.0, 26.0, 5.0, 56.0],
        )
        self.assertEqual(r_ibi.geonames_scope_class, "not_country_restricted")
        self.assertEqual(r_ibi.recommended_geo_class, "europe_regional")

        # USVI & DRC aliases
        r_vi = classify_country_geonames_scope("St. John, USVI Benthic Composition", "", "regional_or_local", [-64.8, 18.2, -64.6, 18.4])
        self.assertEqual(r_vi.countries_iso2, ("VI",))
        r_cd = classify_country_geonames_scope("Forest Cover in Democratic Republic of Congo", "", None, None)
        self.assertEqual(r_cd.countries_iso2, ("CD",))

    def test_bibliography_stripping_and_abbreviations(self) -> None:
        r_bib = classify_country_geonames_scope(
            "Solar Generation Time Series",
            "High-resolution solar output.\n\nReferences:\nSmith et al. (2020) Wind energy in Spain.",
            None,
            None,
        )
        self.assertEqual(r_bib.geonames_scope_class, "not_country_restricted")
        self.assertIsNone(r_bib.recommended_geo_class)

        r_tags = classify_country_geonames_scope(
            "Brazilian Daily Weather Gridded Data (BR-DWGD): ET",
            "Thematic group: Weather. Tags: Brazil, evapotranspiration, precipitation",
            None,
            None,
        )
        self.assertEqual(r_tags.countries_iso2, ("BR",))
        self.assertEqual(r_tags.match_source, "description_tags")
        self.assertEqual(r_tags.recommended_geo_class, "regional_or_local")

    def test_multi_country_and_closed_enum(self) -> None:
        r_mc = classify_country_geonames_scope(
            "Agriculture Drought Stress in Maize - Austria & Canada",
            "",
            "global",
            [-180, -90, 180, 90],
            "upstream_bbox",
        )
        self.assertEqual(r_mc.geonames_scope_class, "multi_country_regional")
        self.assertEqual(r_mc.countries_iso2, ("AT", "CA"))
        self.assertEqual(r_mc.recommended_geo_class, "regional_or_local")
        self.assertIn(r_mc.recommended_geo_class, CLOSED_ENUM)


if __name__ == "__main__":
    unittest.main(verbosity=2)
