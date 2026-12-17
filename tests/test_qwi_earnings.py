"""Schema checks for the unified QWI employment/earnings payload parser."""

import polars as pl

from h2a.qwi import QWI_DEMOGRAPHICS_FIELDS, parse_qwi_demographics_payload

HEADER = [*QWI_DEMOGRAPHICS_FIELDS, "time", "state", "county"]


def test_published_and_suppressed_cells_keep_values_and_status():
    payload = [
        HEADER,
        ["2500", "30", "2400", "40", "10", "5", "1", "1", "1", "1", "2010-Q3", "1", "1"],
        [None, None, None, None, None, None, "5", "5", "5", "5", "2010-Q4", "46", "102"],
    ]
    frame = parse_qwi_demographics_payload(payload, "111", "all", "all")
    assert frame["county_fips"].to_list() == ["01001", "46113"]
    assert frame["state_fips"].to_list() == ["01", "46"]
    assert frame.schema["county_fips"] == pl.String
    assert frame["year"].to_list() == [2010, 2010]
    assert frame["qtr"].to_list() == [3, 4]
    assert frame["industry_code"].to_list() == ["111", "111"]
    assert frame["slice_value"].to_list() == ["all", "all"]
    assert frame["qwi_stable_monthly_earnings"].to_list() == [2500.0, None]
    assert frame["qwi_stable_monthly_earnings_status"].to_list() == [1, 5]
    assert frame["qwi_beg_employment"].to_list() == [40.0, None]
    assert frame["qwi_stable_employment"].to_list() == [30.0, None]


def rejection_message(payload):
    try:
        parse_qwi_demographics_payload(payload, "111", "all", "all")
    except ValueError as error:
        return str(error)
    raise AssertionError("The payload was accepted")


def test_missing_field_and_empty_payload_are_rejected():
    without_earnings = [field for field in HEADER if field != "EarnS"]
    assert "missing fields: EarnS" in rejection_message(
        [without_earnings, ["1"] * len(without_earnings)]
    )
    assert "header and at least one row" in rejection_message([HEADER])
