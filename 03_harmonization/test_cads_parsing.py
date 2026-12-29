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
"""Offline unit test suite for CADS layout extraction, cleaning, resolution, cadence, and maturity parsing."""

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
    classify_cadence,
    classify_operational_maturity,
    extract_temporal_output_details,
    parse_resolution_meters,
)
from prepare_all import _clean_cads_dd_value


def _load_c3s_miner():
    spec = importlib.util.spec_from_file_location(
        "c3s_mine", REPO_ROOT / "01_raw/03_copernicus_c3s_cds/mine.py"
    )
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestCadsParsing(unittest.TestCase):
    def test_spatial_resolution_cads_edge_cases(self) -> None:
        cases = [
            ("0.1\u02da x 0.1\u02da", 11132.0),
            (
                "0.25\u02da x 0.25\u02da for atmospheric variables, 0.5\u02da x 0.5\u02da for ocean wave variables",
                27830.0,
            ),
            ("0.1° x 0.1°; Native resolution is 9 km.", 11132.0),
            (
                "ERA5: 0.25° x 0.25°; E-OBS: 0.1° x 0.1°; ERA5-2km: 0.02° x 0.02°; ECA&D: 0.1° x 0.1°",
                2226.4,
            ),
            (
                "Coastal grid points: 2°; Ocean grid points: 2° within 100 km, 500 km, and >500 km of the coastline",
                222640.0,
            ),
            ("0.75°x0.75°", 83490.0),
            ("1x1 arcminute for version 5.0, 5x5km for older versions/.", 1855.3),
            (
                "25 km grid resolution (true spatial resolution: 1-10 km); 12.5 km",
                12500.0,
            ),
            (
                "25 km grid resolution (true spatial resolution as resolved by sensor: 15-25 km)",
                25000.0,
            ),
            (
                "0.1°x 0.1° and 0.25°x 0.25° for the gridded product; Point data (based on 1km observations) for the summary product",
                11132.0,
            ),
            (
                "Shapefile vector outlines, mostly derived from 30 m resolution satellite data.; Raster product: 1° and 0.1°",
                11132.0,
            ),
            (
                "SCIAMACHY (L2): 30x60 km2; TANSO (L2): 10 km (diameter); IASI (L2): 12 km (diameter); XCO2 (L3): 1° x 1°",
                111320.0,
            ),
            (
                "Approximately 0.25° x 0.25° (around 25 km in the tropics and 9 km in the Arctic)",
                27830.0,
            ),
        ]
        for raw, expected in cases:
            self.assertEqual(
                parse_resolution_meters(raw), expected, msg=f"Failed on: {raw!r}"
            )

    def test_spatial_resolution_non_numeric_stays_null(self) -> None:
        for raw in (
            "Irregular",
            "Varies between models",
            "NUTS-3 regions",
            "One time series per basin",
            "One value per lake per timestep",
            "Global mean (single value per indicator)",
            "Interpolated to the point of interest from various input data spatial resolutions",
            "Depends on the model: 0.1 x 0.1, 0.25 x 0.25, 1 x 1 and Horizontal average.",
        ):
            self.assertIsNone(
                parse_resolution_meters(raw), msg=f"Should be None: {raw!r}"
            )

    def test_cadence_cads_edge_cases(self) -> None:
        cases = [
            (
                "15-minute",
                "CAMS gridded solar radiation",
                "sub_daily_or_daily",
                "sub_daily_or_daily",
            ),
            (
                "Day",
                "Bias-corrected CMIP5 dataset",
                "sub_daily_or_daily",
                "sub_daily_or_daily",
            ),
            (
                "monthly files containing 1-hourly analyses",
                "CAMS European air quality reanalyses",
                "sub_daily_or_daily",
                "sub_daily_or_daily",
            ),
            (
                "Daily, in monthly files",
                "CAMS radiative forcing auxiliary variables",
                "sub_daily_or_daily",
                "sub_daily_or_daily",
            ),
            (
                "Analyses are available each day at 00, 06, 12 and 18 UTC.",
                "UERRA regional reanalysis",
                "sub_daily_or_daily",
                "sub_daily_or_daily",
            ),
            (
                "Analysis are availabe each day at 00, 06, 12 and 18 UTC.; Forecasts up to 30 hours initialised from the analyses at 00 and 12 UTC.",
                "UERRA complete",
                "sub_daily_or_daily",
                "sub_daily_or_daily",
            ),
            (
                "24-hourly steps from 24 h to 360 h (15 days); one forecast issued per day (00 UTC run)",
                "River discharge forecasted data",
                "sub_daily_or_daily",
                "sub_daily_or_daily",
            ),
            (
                "Reforecasts are initialised at 00 UTC twice weekly with a 6-hour time step and 46-day lead time",
                "EFAS reforecasts",
                "sub_daily_or_daily",
                "sub_daily_or_daily",
            ),
            (
                "Forecasts are initialized the first of each month at 00 UTC with a 24-hour time step and lead time of 215 days.",
                "Seasonal forecasts of river discharge by EFAS",
                "sub_daily_or_daily",
                "sub_daily_or_daily",
            ),
            (
                "Daily",
                "Seasonal forecast of fire danger indices",
                "sub_daily_or_daily",
                "sub_daily_or_daily",
            ),
            (
                "Daily (a version containing the monthly and 10-daily averages from the daily CDR and ICDR is available)",
                "C3S SM v202012 COMBINED DAILY",
                "sub_daily_or_daily",
                "sub_daily_or_daily",
            ),
            (
                "Greenland: 5-year model or 3-year model, applied at monthly intervals",
                "Ice sheet elevation change",
                "monthly_or_seasonal",
                "monthly_or_seasonal",
            ),
            (
                "Snapshot (single time slice)",
                "Glaciers extent",
                "static_or_single_epoch",
                "static_or_single_epoch",
            ),
            (
                "20-year average",
                "Biodiversity indicators",
                "multi_year_periodic",
                "multi_year_periodic",
            ),
            ("Year (season average)", "Heat waves and cold spells", "annual", "annual"),
            (
                "72 hours, centred on the time of the maximum vorticity at 850 hPa along the storm track",
                "Synthetic windstorm events",
                None,
                None,
            ),
            (
                "Annual data: yearly; Climatology: 20-30 year aggregation",
                "Tourism snow indicators",
                None,
                "multi_year_periodic; annual",
            ),
            (
                "Annual and 30-year periods (1951-1980, 1985-2014 and 2021-2050)",
                "Water level change indicators",
                None,
                "multi_year_periodic; annual",
            ),
            (
                "Monthly or annual",
                "Gridded monthly climate projection dataset underpinning the IPCC AR6 Interactive Atlas",
                None,
                "monthly_or_seasonal; annual",
            ),
            (
                "Between 1 to 27 days",
                "Lake water level",
                None,
                "multi_day_or_dekadal; sub_daily_or_daily",
            ),
            (
                "Monthly means stored in yearly files; 6-hourly stored in monthly files",
                "Water vapour ocean",
                None,
                "sub_daily_or_daily; monthly_or_seasonal",
            ),
            (
                "Daily and monthly",
                "Ocean colour daily and monthly data",
                None,
                "sub_daily_or_daily; monthly_or_seasonal",
            ),
            (
                "Season or year, that represents the 30-yr smoothed average around that particular season or year.",
                "Climatic suitability for the presence and seasonal activity of mosquito",
                None,
                "monthly_or_seasonal; annual",
            ),
        ]
        for tr, title, exp_cls, exp_out in cases:
            cls = classify_cadence(tr, None, title, None, None)
            out, _ = extract_temporal_output_details("test-id", title, None, tr, cls)
            self.assertEqual(
                cls, exp_cls, msg=f"Class mismatch on tr={tr!r}, title={title!r}"
            )
            self.assertEqual(
                out, exp_out, msg=f"Output mismatch on tr={tr!r}, title={title!r}"
            )

    def test_title_arcminute_not_classified_as_temporal_minutes(self) -> None:
        title = "LBA-ECO LC-04 Satellite/Census-Based 5-Minute Land Use Data, Amazonia: 1980 and 1995"
        self.assertIsNone(classify_cadence(None, None, title, 1980, 1995))
        self.assertEqual(
            classify_cadence(
                "10-daily; Daily",
                None,
                "Land Surface Temperature Daily Cycle 2018-present (raster 3km), global, 10-daily - version 3",
                2018,
                None,
            ),
            "multi_day_or_dekadal",
        )

    def test_periodic_once_phrases_preserve_ongoing_maturity(self) -> None:
        mat_seas, ong_seas = classify_operational_maturity(
            "03_copernicus_c3s_cds",
            "seasonal-monthly-single-levels",
            "Seasonal forecast monthly statistics on single levels",
            "Real-time forecasts are released once per month on the 6th at 12UTC.",
            "monthly_or_seasonal",
            1981,
            None,
            None,
            None,
            None,
        )
        self.assertEqual((mat_seas, ong_seas), ("operational_ongoing_series", True))

        mat_cams, ong_cams = classify_operational_maturity(
            "04_copernicus_cams_ads",
            "cams-global-atmospheric-composition-forecasts",
            "CAMS global atmospheric composition forecasts",
            "New 00UTC and 12UTC forecasts added each day. Model upgrades made approximately once a year",
            "sub_daily_or_daily",
            2015,
            None,
            None,
            None,
            None,
        )
        self.assertEqual((mat_cams, ong_cams), ("operational_ongoing_series", True))

        mat_static, ong_static = classify_operational_maturity(
            "23_wri_gfw_and_resourcewatch",
            "RW:0b9f0100",
            "Static global map",
            "Once",
            "static_or_single_epoch",
            2015,
            2015,
            "2015-12-31",
            None,
            None,
        )
        self.assertEqual(
            (mat_static, ong_static), ("completed_or_mission_bounded_release", False)
        )
        self.assertEqual(
            classify_cadence(None, "Once", "Static global map", 2015, 2015),
            "static_or_single_epoch",
        )
        self.assertIsNone(
            classify_cadence(None, "Released once per month", "Forecasts", 2015, 2015)
        )

    def test_dated_parenthetical_deprecation_vs_bare_deprecated(self) -> None:
        mat_dated, ong_dated = classify_operational_maturity(
            "05_copernicus_cems_ewds",
            "cems-glofas-seasonal-reforecast",
            "Seasonal reforecasts of river discharge and related data from the Global Flood Awareness System (Deprecated 2026-12-10)",
            None,
            "sub_daily_or_daily",
            1981,
            2023,
            "2023-07-01",
            None,
            None,
        )
        self.assertEqual((mat_dated, ong_dated), ("deprecated_or_superseded", False))

        mat_bare, ong_bare = classify_operational_maturity(
            "23_wri_gfw_and_resourcewatch",
            "RW:03f8de86-6e2f-4047-9826-8051b6111447",
            "Tree cover gain (v202210)(DEPRECATED)",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        self.assertNotEqual(mat_bare, "deprecated_or_superseded")
        self.assertEqual((mat_bare, ong_bare), ("unknown", None))

        mat_bracket, ong_bracket = classify_operational_maturity(
            "23_wri_gfw_and_resourcewatch",
            "RW:101fb2b9-5a0a-4ec4-9f86-96c0819b97cd",
            "Land rights (LM v3) [DEPRECATED]",
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )
        self.assertEqual((mat_bracket, ong_bracket), ("deprecated_or_superseded", False))

    def test_clean_cads_dd_value_and_layout_extraction(self) -> None:
        self.assertEqual(
            _clean_cads_dd_value(
                "4km x 4km<br>\n\n[See docs](https://example.org) 30x60 km<sup>2</sup>"
            ),
            "4km x 4km; See docs 30x60 km2",
        )
        self.assertIsNone(_clean_cads_dd_value("  \n  "))

        miner = _load_c3s_miner()
        layout = {
            "body": {
                "main": {
                    "sections": [
                        {
                            "id": "overview",
                            "blocks": [
                                {
                                    "type": "accordion",
                                    "blocks": [
                                        {
                                            "type": "table",
                                            "id": "data_description",
                                            "content": [
                                                {
                                                    "horizontal_resolution": "0.25° x 0.25°",
                                                    "temporal_resolution": "Daily",
                                                },
                                                {
                                                    "horizontal_resolution": "0.5° x 0.5°",
                                                    "temporal_resolution": "Monthly",
                                                },
                                            ],
                                        },
                                        {
                                            "type": "table",
                                            "caption": "Data description",
                                            "content": [
                                                {
                                                    "horizontal_resolution": "0.25° x 0.25°",
                                                    "update_frequency": "Annual",
                                                }
                                            ],
                                        },
                                    ],
                                }
                            ],
                        }
                    ]
                }
            }
        }
        self.assertEqual(
            miner.extract_data_description(layout),
            {
                "horizontal_resolution": "0.25° x 0.25°; 0.5° x 0.5°",
                "temporal_resolution": "Daily; Monthly",
                "update_frequency": "Annual",
            },
        )
        self.assertIsNone(miner.extract_data_description({"body": {}}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
