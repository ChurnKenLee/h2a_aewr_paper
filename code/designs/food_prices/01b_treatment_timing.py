# Purpose: Measure how fast the October 2, 2025 AEWR rule reached H-2A
# employment. A job order received before the rule kept its old wage, so the
# rule binds only as new orders start. For each state and each month from
# October 2025 (k = 0) to November 2026 (k = 13) this script computes the share
# of active certified H-2A workers who are on job orders received on or after
# 2025-10-02. Added on 2026-12-18, after the price results were known.
# Inputs: data/intermediate/h2a_disclosure_records.parquet
# Outputs: data/processed/food_prices/treated_share_state_k.parquet

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import datetime as dt

    import polars as pl

    from h2a.ams import STATE_ABBR_TO_FIPS
    from h2a.geography import assert_geo_columns
    from h2a.paths import INTERMEDIATE, PROCESSED

    return INTERMEDIATE, PROCESSED, STATE_ABBR_TO_FIPS, assert_geo_columns, dt, pl


@app.cell
def _(INTERMEDIATE, STATE_ABBR_TO_FIPS, dt, pl):
    rule_date = dt.date(2025, 10, 2)
    # Below this many active workers a state-month uses the national share.
    min_state_workers = 50.0

    def parse_date(col):
        return pl.coalesce(
            pl.col(col).str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False),
            pl.col(col).str.to_date("%m/%d/%Y", strict=False),
        )

    cases = (
        pl.scan_parquet(INTERMEDIATE / "h2a_disclosure_records.parquet")
        .filter(
            pl.col("fiscal_year") >= 2024,
            pl.col("case_status").str.to_lowercase().str.contains("certif"),
        )
        .select(
            parse_date("case_received_date").alias("received"),
            parse_date("period_begin_date").alias("begin"),
            parse_date("period_end_date").alias("end"),
            pl.col("nbr_workers_certified")
            .cast(pl.Float64, strict=False)
            .alias("workers"),
            pl.col("worksite_state")
            .str.strip_chars()
            .str.to_uppercase()
            .replace_strict(STATE_ABBR_TO_FIPS, default=None)
            .alias("state_fips"),
        )
        .filter(
            pl.col("workers") > 0,
            pl.col("received").is_not_null(),
            pl.col("begin").is_not_null(),
            pl.col("end").is_not_null(),
        )
        .collect()
    )
    print(
        f"[treated_share] {cases.height:,} certified cases, received "
        f"{cases['received'].min()}..{cases['received'].max()}; "
        f"{cases['state_fips'].null_count():,} without a mapped worksite state"
    )
    return cases, min_state_workers, rule_date


@app.cell
def _(PROCESSED, assert_geo_columns, cases, dt, min_state_workers, pl, rule_date):
    parts = []
    national = []
    for k in range(14):
        year = 2025 + (9 + k) // 12
        month = (9 + k) % 12 + 1
        mid = dt.date(year, month, 15)
        active = cases.filter(pl.col("begin") <= mid, pl.col("end") >= mid).with_columns(
            pl.when(pl.col("received") >= rule_date)
            .then(pl.col("workers"))
            .otherwise(0.0)
            .alias("post_workers")
        )
        nat_share = float(active["post_workers"].sum() / active["workers"].sum())
        national.append({"k": k, "year": year, "month": month, "national_share": nat_share})
        parts.append(
            active.filter(pl.col("state_fips").is_not_null())
            .group_by("state_fips")
            .agg(
                pl.col("workers").sum().alias("active_workers"),
                pl.col("post_workers").sum().alias("post_rule_workers"),
            )
            .with_columns(
                pl.lit(k).alias("k"),
                pl.lit(year).alias("year"),
                pl.lit(month).alias("month"),
                pl.lit(nat_share).alias("national_share"),
            )
        )

    national_df = pl.DataFrame(national)
    states = pl.concat(parts)["state_fips"].unique().sort()
    grid = pl.DataFrame({"state_fips": states}).join(national_df, how="cross")
    treated = (
        grid.join(
            pl.concat(parts).drop(["year", "month", "national_share"]),
            on=["state_fips", "k"],
            how="left",
        )
        .with_columns(
            pl.col("active_workers").fill_null(0.0),
            pl.col("post_rule_workers").fill_null(0.0),
        )
        .with_columns(
            pl.when(pl.col("active_workers") >= min_state_workers)
            .then(pl.col("post_rule_workers") / pl.col("active_workers"))
            .otherwise(pl.col("national_share"))
            .alias("treated_share"),
            pl.when(pl.col("active_workers") >= min_state_workers)
            .then(pl.lit("state"))
            .otherwise(pl.lit("national_fallback"))
            .alias("treated_share_source"),
        )
        .sort(["state_fips", "k"])
    )
    if treated.group_by(["state_fips", "k"]).len().filter(pl.col("len") > 1).height:
        raise ValueError("treated_share_state_k is not unique by state_fips and k.")
    if not treated["treated_share"].is_between(0.0, 1.0).all():
        raise ValueError("treated_share outside [0, 1].")
    assert_geo_columns(treated, ["state_fips"])

    nat = {r["k"]: r["national_share"] for r in national}
    # Guard against a silent change in the phase-in path established on 2026-12-18.
    if not (nat[0] < 0.01 and 0.2 < nat[3] < 0.4 and nat[8] > 0.9):
        raise ValueError(f"National phase-in path moved: {nat}")

    out_dir = PROCESSED / "food_prices"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = out_dir / "treated_share_state_k.parquet.tmp"
    treated.write_parquet(tmp)
    tmp.replace(out_dir / "treated_share_state_k.parquet")

    print("[treated_share] national share by month:")
    for r in national:
        print(f"  k={r['k']:2d} {r['year']}-{r['month']:02d}: {r['national_share']:.3f}")
    print(
        f"[treated_share] wrote {treated.height} state-months "
        f"({treated['state_fips'].n_unique()} states; "
        f"{(treated['treated_share_source'] == 'national_fallback').sum()} on national fallback)"
    )


if __name__ == "__main__":
    app.run()
