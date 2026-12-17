"""QWI response parsing shared by the unified 04_06 extractor and its schema test."""

from __future__ import annotations

from typing import Any

import polars as pl

from h2a.geography import geo_expr

QWI_DEMOGRAPHICS_FIELDS = (
    "EarnS",
    "EmpS",
    "EarnBeg",
    "Emp",
    "HirA",
    "Sep",
    "sEarnS",
    "sEmpS",
    "sEarnBeg",
    "sEmp",
)
REQUIRED_DEMOGRAPHICS_FIELDS = {
    "time",
    "state",
    "county",
    *QWI_DEMOGRAPHICS_FIELDS,
}


def parse_qwi_demographics_payload(
    payload: list[list[Any]],
    industry: str,
    slice_type: str,
    slice_value: str,
) -> pl.DataFrame:
    """Parse one nonempty Census QWI payload into the unified 04_06 schema.

    Each value keeps its QWI status flag in a ``*_status`` column; a flag of 1
    marks a published value, while 5 and -1 mark suppressed or unavailable
    cells whose values are null.
    """
    if len(payload) < 2:
        raise ValueError("QWI payload must contain a header and at least one row")

    header = [str(value) for value in payload[0]]
    rows = payload[1:]
    frame = pl.DataFrame(rows, schema=header, orient="row")

    missing_fields = REQUIRED_DEMOGRAPHICS_FIELDS.difference(frame.columns)
    if missing_fields:
        missing = ", ".join(sorted(missing_fields))
        raise ValueError(f"QWI response is missing fields: {missing}")

    return (
        frame.select(
            (
                pl.col("state").cast(pl.String).str.zfill(2)
                + pl.col("county").cast(pl.String).str.zfill(3)
            ).alias("_raw_fips"),
            pl.col("time").cast(pl.String).str.slice(0, 4).cast(pl.Int32).alias("year"),
            pl.col("time").cast(pl.String).str.slice(6, 1).cast(pl.Int32).alias("qtr"),
            pl.lit(industry).alias("industry_code"),
            pl.lit(slice_type).alias("slice_type"),
            pl.lit(slice_value).alias("slice_value"),
            pl.col("EarnS").cast(pl.Float64, strict=False).alias("qwi_stable_monthly_earnings"),
            pl.col("EmpS").cast(pl.Float64, strict=False).alias("qwi_stable_employment"),
            pl.col("EarnBeg").cast(pl.Float64, strict=False).alias("qwi_beg_monthly_earnings"),
            pl.col("Emp").cast(pl.Float64, strict=False).alias("qwi_beg_employment"),
            pl.col("HirA").cast(pl.Float64, strict=False).alias("qwi_hires_all"),
            pl.col("Sep").cast(pl.Float64, strict=False).alias("qwi_separations"),
            pl.col("sEarnS").cast(pl.Int32, strict=False).alias("qwi_stable_monthly_earnings_status"),
            pl.col("sEmpS").cast(pl.Int32, strict=False).alias("qwi_stable_employment_status"),
            pl.col("sEarnBeg").cast(pl.Int32, strict=False).alias("qwi_beg_monthly_earnings_status"),
            pl.col("sEmp").cast(pl.Int32, strict=False).alias("qwi_beg_employment_status"),
        )
        .with_columns(geo_expr("_raw_fips", "county_fips", vintage_2010=True))
        .with_columns(pl.col("county_fips").str.slice(0, 2).alias("state_fips"))
        .drop("_raw_fips")
    )
