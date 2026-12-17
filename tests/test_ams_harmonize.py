"""Unit tests for design-neutral USDA AMS harmonization helpers."""

from __future__ import annotations

import math

import polars as pl

from h2a.ams import (
    attach_parsed_prices,
    normalize_grade_expr,
    normalize_organic_expr,
    normalize_unit_sales_expr,
    parse_ams_origin_geo,
)


def test_parse_ams_origin_geo():
    cases = [
        # Port-of-entry import strings must never map to U.S. state production.
        (
            None,
            "MEXICO CROSSINGS THROUGH NOGALES ARIZONA",
            "I (import)",
            ("foreign_import", None, "", "Mexico", True),
        ),
        (
            None,
            "MEXICO CROSSINGS THROUGH ARIZONA, CALIFORNIA AND TEXAS",
            "N/A",
            ("foreign_import", None, "", "Mexico", True),
        ),
        (
            None,
            "CHILE IMPORTS - PORT OF ENTRY PHILADELPHIA AREA",
            "I (import)",
            ("foreign_import", None, "", "Chile", True),
        ),
        (
            None,
            "BRITISH COLUMBIA CANADA  CROSSINGS THROUGH NORTHWEST WASHINGTON",
            "N/A",
            ("foreign_import", None, "", "Canada", True),
        ),
        # Mixed domestic + Mexico crossing districts stay explicitly quarantined.
        (
            None,
            "SOUTH DISTRICT CALIFORNIA AND MEXICO CROSSINGS THROUGH OTAY MESA CALIFORNIA",
            "I (import)",
            ("mixed_us_import", None, "06", "US+Mexico", None),
        ),
        (
            None,
            "IMPERIAL/COACHELLA/PALO VERDE VALLEYS CA, CENTRAL/W AZ, MX CROSSINGS THROUGH SOUTHERN CA/SAN LUIS AZ",
            "I (import)",
            ("mixed_us_import", None, "04|06", "US+Mexico", None),
        ),
        # Single-state domestic cases including observed AMS typos and sub-state regions.
        ("Lousiana", None, None, ("us_single_state", "22", "22", "US", False)),
        ("ME", None, None, ("us_single_state", "23", "23", "US", False)),
        ("Long Island", None, None, ("us_single_state", "36", "36", "US", False)),
        (
            "California-Imperial Val",
            None,
            None,
            ("us_single_state", "06", "06", "US", False),
        ),
        (
            None,
            "VIDALIA DISTRICT",
            "D (domestic)",
            ("us_single_state", "13", "13", "US", False),
        ),
        (
            None,
            "STOCKTON DELTA DISTRICT",
            "D (domestic)",
            ("us_single_state", "06", "06", "US", False),
        ),
        (
            None,
            "ARKANSAS VALLEY COLORADO",
            "D (domestic)",
            ("us_single_state", "08", "08", "US", False),
        ),
        (
            None,
            "KANSAS - REPACKED AT SAN LUIS VALLEY COLORADO SHIPPING POINT",
            "D (domestic)",
            ("us_single_state", "20", "20", "US", False),
        ),
        # Multi-state domestic origins and districts retain sorted canonical FIPS lists.
        (
            "Arizona-California",
            None,
            None,
            ("us_multi_state", None, "04|06", "US", False),
        ),
        (
            None,
            "APPALACHIAN DISTRICT (MD, PA, VA, WV)",
            "D (domestic)",
            ("us_multi_state", None, "24|42|51|54", "US", False),
        ),
        (
            None,
            "SOUTHEAST (GA, NC)",
            "D (domestic)",
            ("us_multi_state", None, "13|37", "US", False),
        ),
        # Foreign Terminal/Movement origins.
        ("Mexico", None, None, ("foreign_import", None, "", "Mexico", True)),
        ("Chile", None, None, ("foreign_import", None, "", "Chile", True)),
        ("N/A", None, None, ("unknown", None, "", None, None)),
    ]
    for origin, district, ie_flag, expected in cases:
        got = parse_ams_origin_geo(origin, district, ie_flag)
        actual = (
            got["origin_geo_type"],
            got["state_fips"],
            got["state_fips_list"],
            got["origin_country"],
            got["is_import"],
        )
        assert actual == expected, (
            f"Mismatch for {(origin, district, ie_flag)}: got {actual}, "
            f"expected {expected}"
        )


def test_price_and_unit_normalization():
    df = pl.DataFrame(
        {
            "unit_sales": ["N/A", "CENTS PER POUND", "PER LB", "N/A"],
            "grade": ["No Grade Marks", "No Grade Marked", "U.S. One", ""],
            "organic": ["Y", "no", "N/A", ""],
            "low_price": ["10.00", "50", "2.00", ""],
            "high_price": ["14.00", "70", "", ""],
            "mostly_low_price": ["11.00", "", "", ""],
            "mostly_high_price": ["13.00", "", "", ""],
        }
    )
    unit_norm, scale = normalize_unit_sales_expr("unit_sales")
    out = attach_parsed_prices(
        df.with_columns(
            unit_norm,
            scale,
            normalize_grade_expr("grade"),
            normalize_organic_expr("organic"),
        )
    )
    assert out["unit_sales_norm"].to_list() == [
        "PER_PACKAGE",
        "PER LB",
        "PER LB",
        "PER_PACKAGE",
    ]
    assert out["grade_norm"].to_list() == [
        "NO GRADE MARKED",
        "NO GRADE MARKED",
        "U.S. ONE",
        "N/A",
    ]
    assert out["organic_norm"].to_list() == ["Y", "N", "N/A", "N/A"]
    assert out["price_basis"].to_list() == [
        "mostly_mid",
        "range_mid",
        "low_only",
        "missing",
    ]
    assert math.isclose(out["price_mid"][0], 12.0)
    assert math.isclose(out["price_mid"][1], 0.60)
    assert math.isclose(out["price_mid"][2], 2.0)
    assert out["price_mid"][3] is None
    assert out["has_valid_price"].to_list() == [True, True, True, False]


if __name__ == "__main__":
    test_parse_ams_origin_geo()
    test_price_and_unit_normalization()
    print("tests/test_ams_harmonize.py passed!")
