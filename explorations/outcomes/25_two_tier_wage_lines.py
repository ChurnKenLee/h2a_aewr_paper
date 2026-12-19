# Purpose: Exploratory, post-inspection. Find job orders whose Addendum A lists
# a separate hourly wage for H-2A workers below the main-form wage (the
# October 2, 2025 rule set a lower AEWR for H-2A workers than for U.S. workers
# in the same job), and tabulate how common that is. No network.
# Inputs (read only): data/intermediate/outcomes/oflc_addendum_a.parquet,
#   data/intermediate/outcomes/job_order_terms.parquet,
#   data/intermediate/aewr_occupation_skill_rates.parquet,
#   data/intermediate/state_real_minwages.parquet,
#   data/processed/county_year_panel.parquet (state abbreviations).
# Outputs: data/intermediate/outcomes/two_tier_case.parquet (one row per
#   fiscal year and case number, FY2023-FY2026),
#   explorations/outcomes/two_tier_summary.csv,
#   explorations/outcomes/two_tier_by_state.csv,
#   explorations/outcomes/two_tier_checks.csv (text mentions and how often a
#   labeled line equals the published H-2A rate),
#   explorations/outcomes/main_wage_position.csv (which published rate the
#   main-form wage sits at, post-rule field occupations).
# A line is H-2A-specific or domestic-specific only when its label says so;
# unlabeled lower lines are mostly piece rates entered as hourly and are not
# counted.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import datetime as dt

    import polars as pl

    from h2a.geography import assert_geo_columns
    from h2a.paths import INTERMEDIATE, PROCESSED, ROOT

    return INTERMEDIATE, PROCESSED, ROOT, assert_geo_columns, dt, pl


@app.cell
def _(INTERMEDIATE, pl):
    # Labels as employers wrote them, lower-cased with whitespace collapsed.
    h2a_pattern = r"h-?\s?2-?\s?a|\bh2\b|foreign|visa"
    domestic_pattern = (
        r"domestic|u\.?s\.? ?work|us work|u\.s\.|corresponding|local work|non-?\s?h-?2"
    )
    # A wage line counts as an hourly wage only in this range.
    min_hourly, max_hourly = 7.25, 100.0
    # A two-tier gap larger than this is treated as a data-entry problem.
    max_gap = 5.0

    lines = (
        pl.read_parquet(INTERMEDIATE / "outcomes" / "oflc_addendum_a.parquet")
        .filter(pl.col("fiscal_year") >= 2023)
        .with_columns(
            pl.col("crop_agricultural_activity")
            .str.to_lowercase()
            .str.replace_all(r"\s+", " ")
            .str.strip_chars()
            .alias("label"),
            pl.col("wage_offer").str.replace_all(",", "").cast(pl.Float64, strict=False).alias("w"),
        )
        .with_columns(
            pl.col("label").str.contains(h2a_pattern).fill_null(False).alias("says_h2a"),
            pl.col("label").str.contains(domestic_pattern).fill_null(False).alias("says_domestic"),
        )
        .with_columns(
            (pl.col("says_h2a") & ~pl.col("says_domestic")).alias("is_h2a"),
            (pl.col("says_domestic") & ~pl.col("says_h2a")).alias("is_domestic"),
            (
                (pl.col("per") == "Hour") & (pl.col("w") >= min_hourly) & (pl.col("w") <= max_hourly)
            ).alias("is_hourly"),
        )
    )
    case_lines = lines.group_by("fiscal_year", "case_number").agg(
        pl.len().alias("addendum_a_lines"),
        pl.col("is_h2a").any().alias("has_h2a_label"),
        pl.col("is_domestic").any().alias("has_domestic_label"),
        pl.col("w").filter(pl.col("is_h2a") & pl.col("is_hourly")).min().alias("h2a_line_wage"),
        pl.col("w")
        .filter(pl.col("is_domestic") & pl.col("is_hourly"))
        .max()
        .alias("domestic_line_wage"),
    )
    return case_lines, max_gap, max_hourly


@app.cell
def _(INTERMEDIATE, PROCESSED, assert_geo_columns, case_lines, dt, max_gap, max_hourly, pl):
    # Free text on the main form that states a separate or adjusted H-2A wage.
    text_pattern = (
        r"(?i)adverse compensation|compensation adjustment|housing adjustment"
        r"|adjusted (aewr|wage|rate)|wage adjustment|aca\b"
        r"|h-?2a (workers?|employees?) (will|shall) (be paid|receive|earn)"
        r"|(lower|reduced|different) (wage|rate) for h-?2a"
    )
    states = (
        pl.read_parquet(PROCESSED / "county_year_panel.parquet", columns=["state_fips", "state_abbrev"])
        .unique()
        .drop_nulls()
    )
    rates = (
        pl.read_parquet(INTERMEDIATE / "aewr_occupation_skill_rates.parquet")
        .filter(
            (pl.col("soc_code") == "FIELD_LIVESTOCK_COMBINED")
            & (pl.col("effective_start") == dt.date(2025, 10, 2))
        )
        .select(
            "state_fips",
            (
                pl.col("worker_category").str.to_lowercase()
                + "_"
                + pl.col("skill_level").cast(pl.String)
            ).alias("key"),
            pl.col("hourly_aewr").cast(pl.Float64),
        )
        .unique()
        .pivot(on="key", index="state_fips", values="hourly_aewr")
        .with_columns((pl.col("us_1") - pl.col("h2a_1")).alias("statutory_gap_skill1"))
    )
    terms = (
        pl.read_parquet(INTERMEDIATE / "outcomes" / "job_order_terms.parquet")
        .filter(pl.col("fiscal_year") >= 2023)
        .select(
            "fiscal_year",
            "case_number",
            "received_date",
            "worksite_state",
            pl.col("soc_code").str.slice(0, 7).alias("soc"),
            pl.concat_str(
                [
                    pl.col("deductions_from_pay").fill_null(""),
                    pl.col("piece_rate_additional_info").fill_null(""),
                    pl.col("piece_rate_unit").fill_null(""),
                ],
                separator=" || ",
            )
            .str.contains(text_pattern)
            .alias("text_mentions_h2a_wage"),
            pl.col("per").alias("main_per"),
            pl.col("wage_offer").str.replace_all(",", "").cast(pl.Float64, strict=False).alias("main_wage"),
            pl.col("total_workers_h2a_certified").cast(pl.Float64, strict=False).alias("certified"),
        )
    )
    two_tier = (
        terms.join(case_lines, on=["fiscal_year", "case_number"], how="left")
        .join(states, left_on="worksite_state", right_on="state_abbrev", how="left")
        .join(
            rates.select("state_fips", "us_1", "h2a_1", "us_2", "h2a_2", "statutory_gap_skill1"),
            on="state_fips",
            how="left",
        )
        .with_columns(
            ((pl.col("main_per") == "Hour") & (pl.col("main_wage") <= max_hourly)).alias("main_hourly"),
            pl.col("received_date").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False).alias("received"),
        )
        .with_columns(
            (pl.col("main_wage") - pl.col("h2a_line_wage")).alias("main_minus_h2a_line"),
            (pl.col("domestic_line_wage") - pl.col("main_wage")).alias("domestic_line_minus_main"),
        )
        .with_columns(
            # The main form carries the U.S.-worker wage and a labeled line
            # gives H-2A workers less.
            (
                pl.col("main_hourly")
                & (pl.col("main_minus_h2a_line") > 0.01)
                & (pl.col("main_minus_h2a_line") <= max_gap)
            )
            .fill_null(False)
            .alias("h2a_below_main"),
            # The main form carries the H-2A wage and a labeled line gives
            # domestic workers more.
            (
                pl.col("main_hourly")
                & (pl.col("domestic_line_minus_main") > 0.01)
                & (pl.col("domestic_line_minus_main") <= max_gap)
            )
            .fill_null(False)
            .alias("domestic_above_main"),
        )
        .with_columns(
            (pl.col("h2a_below_main") | pl.col("domestic_above_main")).alias("two_tier"),
            pl.when(pl.col("h2a_below_main"))
            .then(pl.col("main_minus_h2a_line"))
            .when(pl.col("domestic_above_main"))
            .then(pl.col("domestic_line_minus_main"))
            .otherwise(None)
            .alias("two_tier_gap"),
            # Wage of an H-2A worker on the order: the main wage less the gap
            # only where the main form carries the U.S.-worker wage.
            pl.when(pl.col("h2a_below_main"))
            .then(pl.col("main_minus_h2a_line"))
            .otherwise(0.0)
            .alias("h2a_wage_shortfall"),
        )
    )
    if two_tier.select("fiscal_year", "case_number").is_duplicated().any():
        raise ValueError("fiscal_year and case_number do not identify rows")
    assert_geo_columns(two_tier, ["state_fips"], allow_null=["state_fips"])
    two_tier.write_parquet(INTERMEDIATE / "outcomes" / "two_tier_case.parquet")
    print(f"wrote two_tier_case.parquet: {two_tier.height} rows")
    return (two_tier,)


@app.cell
def _(INTERMEDIATE, ROOT, dt, pl, two_tier):
    certified = two_tier.filter(pl.col("main_hourly") & (pl.col("certified") > 0))

    def summarise(frame, by):
        return (
            frame.group_by(by)
            .agg(
                pl.len().alias("cases"),
                pl.col("certified").sum().alias("workers"),
                pl.col("h2a_below_main").mean().alias("share_cases_h2a_below_main"),
                pl.col("domestic_above_main").mean().alias("share_cases_domestic_above_main"),
                pl.col("two_tier").mean().alias("share_cases_two_tier"),
                (pl.col("certified").filter(pl.col("two_tier")).sum() / pl.col("certified").sum()).alias(
                    "share_workers_two_tier"
                ),
                pl.col("two_tier_gap").median().alias("median_gap"),
                pl.col("two_tier_gap").mean().alias("mean_gap"),
                pl.col("statutory_gap_skill1").filter(pl.col("two_tier")).median().alias(
                    "median_statutory_gap_skill1"
                ),
            )
            .sort(by)
        )

    by_year = summarise(certified, ["fiscal_year"]).with_columns(pl.lit("fiscal year").alias("group"))
    fy2026 = certified.filter(pl.col("fiscal_year") == 2026).with_columns(
        pl.when(pl.col("received") >= dt.date(2025, 10, 2))
        .then(pl.lit("received on or after 2025-10-02"))
        .otherwise(pl.lit("received before 2025-10-02"))
        .alias("receipt")
    )
    by_receipt = summarise(fy2026, ["receipt"]).with_columns(pl.lit("FY2026 by receipt").alias("group"))
    by_month = summarise(
        fy2026.with_columns(pl.col("received").dt.strftime("%Y-%m").alias("received_month")),
        ["received_month"],
    ).with_columns(pl.lit("FY2026 by receipt month").alias("group"))
    summary = pl.concat([by_year, by_receipt, by_month], how="diagonal")
    summary.write_csv(ROOT / "explorations" / "outcomes" / "two_tier_summary.csv")
    by_state = summarise(
        fy2026.filter(pl.col("received") >= dt.date(2025, 10, 2)).drop_nulls("state_fips"),
        ["state_fips", "worksite_state"],
    )
    by_state.write_csv(ROOT / "explorations" / "outcomes" / "two_tier_by_state.csv")
    # Checks on FY2026 orders received on or after the rule date.
    post = fy2026.filter(pl.col("received") >= dt.date(2025, 10, 2))
    workers = post["certified"].sum()
    flagged = post.filter(pl.col("h2a_below_main"))
    at_h2a_rate = (
        ((pl.col("h2a_line_wage") - pl.col("h2a_1")).abs() <= 0.05)
        | ((pl.col("h2a_line_wage") - pl.col("h2a_2")).abs() <= 0.05)
    ).fill_null(False)
    matched_pair = (
        (
            ((pl.col("h2a_line_wage") - pl.col("h2a_1")).abs() <= 0.05)
            & ((pl.col("main_wage") - pl.col("us_1")).abs() <= 0.05)
        )
        | (
            ((pl.col("h2a_line_wage") - pl.col("h2a_2")).abs() <= 0.05)
            & ((pl.col("main_wage") - pl.col("us_2")).abs() <= 0.05)
        )
    ).fill_null(False)
    either = post.filter(pl.col("two_tier") | pl.col("text_mentions_h2a_wage"))
    checks = pl.DataFrame(
        {
            "metric": [
                "post_rule_cases",
                "post_rule_workers",
                "share_workers_two_tier_labeled_line",
                "share_workers_two_tier_line_or_text",
                "labeled_line_cases",
                "share_labeled_lines_at_published_h2a_rate",
                "share_labeled_lines_matched_us_h2a_pair",
            ],
            "value": [
                float(post.height),
                float(workers),
                post.filter(pl.col("two_tier"))["certified"].sum() / workers,
                either["certified"].sum() / workers,
                float(flagged.height),
                flagged.select(at_h2a_rate.mean()).item(),
                flagged.select(matched_pair.mean()).item(),
            ],
        }
    )
    checks.write_csv(ROOT / "explorations" / "outcomes" / "two_tier_checks.csv")

    # Which published rate is the main-form wage at? Field occupations only,
    # each rate raised to the state's agricultural minimum where that is higher.
    ag_min = pl.read_parquet(INTERMEDIATE / "state_real_minwages.parquet").filter(pl.col("year") == 2026).select(
        "state_fips", pl.col("prevailing_ag_min_wage").alias("ag_min")
    )
    field = (
        post.filter(pl.col("soc").is_in(["45-2041", "45-2091", "45-2092", "45-2093", "45-2099"]))
        .join(ag_min, on="state_fips", how="inner")
        .drop_nulls(["us_1", "h2a_1", "us_2", "h2a_2"])
        .with_columns(
            [
                pl.max_horizontal(pl.col(name), pl.col("ag_min"), pl.lit(7.25)).alias("f_" + name)
                for name in ("us_1", "h2a_1", "us_2", "h2a_2")
            ]
        )
    )

    def near(name):
        return (pl.col("main_wage") - pl.col("f_" + name)).abs() <= 0.05

    field = field.with_columns(
        pl.when(near("us_1") & near("h2a_1"))
        .then(pl.lit("state minimum binds: US and H-2A Skill I equal"))
        .when(near("us_1"))
        .then(pl.lit("at US Skill I"))
        .when(near("h2a_1"))
        .then(pl.lit("at H-2A Skill I"))
        .when(near("us_2"))
        .then(pl.lit("at US Skill II"))
        .when(near("h2a_2"))
        .then(pl.lit("at H-2A Skill II"))
        .when(pl.col("main_wage") < pl.col("f_h2a_1") - 0.05)
        .then(pl.lit("below H-2A Skill I"))
        .when(pl.col("main_wage") > pl.col("f_us_2") + 0.05)
        .then(pl.lit("above US Skill II"))
        .otherwise(pl.lit("between published rates"))
        .alias("main_wage_position")
    )
    field_workers = field["certified"].sum()
    position = (
        field.group_by("main_wage_position")
        .agg(
            pl.len().alias("cases"),
            (pl.col("certified").sum() / field_workers).alias("worker_share"),
            (pl.col("certified").filter(pl.col("h2a_below_main")).sum() / pl.col("certified").sum()).alias(
                "worker_share_with_lower_h2a_line"
            ),
        )
        .sort("worker_share", descending=True)
    )
    position.write_csv(ROOT / "explorations" / "outcomes" / "main_wage_position.csv")

    with pl.Config(tbl_rows=40, tbl_width_chars=220, float_precision=3, tbl_cols=12):
        print(checks)
        print(position)
        print(by_year.drop("group"))
        print(by_receipt.drop("group"))
        print(by_month.drop("group", "share_cases_h2a_below_main", "share_cases_domestic_above_main"))
    return


if __name__ == "__main__":
    app.run()
