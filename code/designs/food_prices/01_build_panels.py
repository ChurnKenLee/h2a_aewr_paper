# Purpose: Construct predetermined seasonal origin-exposure matrices (2019-2024)
# and harmonized monthly analysis panels across AMS FOB, Terminal Market,
# Movement, FVWRETAIL, BLS PPI, and BLS Average Price (2004-2026) for estimating
# food/crop price elasticities w.r.t. the AEWR. Panels start at the first year
# of the cached AMS and BLS sources (2004; FVWRETAIL begins 2007-09); 2009 keeps
# its prices but has a null wage floor because the canonical 2009 AEWR is null.
# Inputs: data/intermediate/ams_*.parquet, data/intermediate/bls_*_food_prices.parquet,
#         data/intermediate/aewr.parquet, aewr_occupation_skill_rates.parquet,
#         state_real_minwages.parquet, data/processed/county_year_panel.parquet,
#         and code/designs/food_prices/sources/crop_crosswalk.csv.
# Outputs: data/processed/food_prices/*.parquet and build_manifest.json.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import datetime as dt
    import json
    import os
    import re

    os.environ.setdefault("POLARS_TEMP_DIR", "/tmp/polars-spill")
    import polars as pl

    from h2a.geography import assert_geo_columns
    from h2a.paths import CODE, INTERMEDIATE, PROCESSED

    return CODE, INTERMEDIATE, PROCESSED, assert_geo_columns, dt, json, pl, re


@app.cell
def _(CODE, PROCESSED, json, pl):
    design_dir = CODE / "designs" / "food_prices"
    xwalk_path = design_dir / "sources" / "crop_crosswalk.csv"
    out_dir = PROCESSED / "food_prices"
    out_dir.mkdir(parents=True, exist_ok=True)

    # First calendar year of every panel and wage-floor grid: the first year
    # held by the cached AMS (MARS) and BLS intermediates.
    panel_start_year = 2004

    xwalk = pl.read_csv(xwalk_path, infer_schema_length=0).fill_null("")

    def explode_mapping(df, col_name, target_col):
        rows = []
        for r in df.iter_rows(named=True):
            raw = r[col_name].strip()
            if not raw:
                continue
            for item in raw.split("|"):
                tok = item.strip()
                if tok:
                    rows.append(
                        {
                            target_col: tok,
                            "canonical_crop": r["canonical_crop"],
                            "crop_class": r["crop_class"],
                            "crop_lifecycle": r["crop_lifecycle"],
                        }
                    )
        return pl.DataFrame(rows).unique(subset=[target_col])

    ams_map = explode_mapping(xwalk, "ams_commodities", "commodity")
    retail_map = explode_mapping(xwalk, "retail_commodities", "commodity")
    ppi_map = explode_mapping(xwalk, "bls_ppi_series", "series_id")
    ap_map = explode_mapping(xwalk, "bls_ap_item_codes", "item_code")

    # Map Terminal hubs (2019-2024 sourcing) to FVWRETAIL regions & BLS 4 Census regions
    hub_to_retail_region = {
        "Bronx": "Northeast",
        "Everett": "Northeast",
        "Philadelphia": "Northeast",
        "Baltimore": "Northeast",
        "Atlanta": "Southeast",
        "Columbia": "Southeast",
        "Miami": "Southeast",
        "Chicago": "Midwest",
        "Detroit": "Midwest",
        "Dallas": "Southcentral",
        "Los Angeles": "Southwest",
        "San Francisco": "Southwest",
    }
    hub_to_bls_region = {
        "Bronx": "0100",        # Northeast
        "Everett": "0100",
        "Philadelphia": "0100",
        "Chicago": "0200",      # Midwest
        "Detroit": "0200",
        "Baltimore": "0300",    # South (Census definition)
        "Atlanta": "0300",
        "Columbia": "0300",
        "Miami": "0300",
        "Dallas": "0300",
        "Los Angeles": "0400",  # West
        "San Francisco": "0400",
    }

    def write_parquet_atomic(df, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".parquet.tmp")
        df.write_parquet(tmp)
        tmp.replace(dest)

    def write_json_atomic(payload, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
        tmp.replace(dest)

    def assert_unique(df, cols, label):
        dups = df.group_by(cols).len().filter(pl.col("len") > 1)
        if dups.height > 0:
            raise ValueError(f"{label} has {dups.height} duplicate rows on {cols}.")

    print(
        f"Crosswalk loaded: {xwalk.height} canonical crops "
        f"(AMS={ams_map.height}, Retail={retail_map.height}, "
        f"PPI={ppi_map.height}, AP={ap_map.height})"
    )

    return (
        ams_map,
        ap_map,
        assert_unique,
        hub_to_bls_region,
        hub_to_retail_region,
        out_dir,
        panel_start_year,
        ppi_map,
        retail_map,
        write_json_atomic,
        write_parquet_atomic,
        xwalk,
    )


@app.cell
def _(
    INTERMEDIATE,
    PROCESSED,
    assert_geo_columns,
    assert_unique,
    dt,
    out_dir,
    panel_start_year,
    pl,
    write_parquet_atomic,
):
    # --- 1. State Statutory Effective Wage Floors (2004-2026) & State H-2A Intensity ---
    aewr = pl.read_parquet(INTERMEDIATE / "aewr.parquet").select(
        ["state_fips", "year", pl.col("aewr").alias("aewr_fls")]
    )
    sr = (
        pl.read_parquet(INTERMEDIATE / "aewr_occupation_skill_rates.parquet")
        .filter(
            pl.col("soc_code") == "FIELD_LIVESTOCK_COMBINED",
            pl.col("skill_level") == 1,
        )
        .select(["state_fips", "worker_category", "effective_start", "hourly_aewr"])
    )
    sr_oct25 = (
        sr.filter(pl.col("effective_start") == dt.date(2025, 10, 2))
        .pivot(on="worker_category", index="state_fips", values="hourly_aewr")
        .rename({"US": "aewr_oct25_us_s1", "H2A": "aewr_oct25_h2a_s1"})
    )
    sr_aug26 = (
        sr.filter(pl.col("effective_start") == dt.date(2026, 8, 3))
        .pivot(on="worker_category", index="state_fips", values="hourly_aewr")
        .rename({"US": "aewr_aug26_us_s1", "H2A": "aewr_aug26_h2a_s1"})
    )

    mw = pl.read_parquet(INTERMEDIATE / "state_real_minwages.parquet").select(
        ["state_fips", "year", "prevailing_ag_min_wage"]
    )
    mw_25 = mw.filter(pl.col("year") == 2025).select(
        ["state_fips", pl.col("prevailing_ag_min_wage").alias("ag_min_2025")]
    )
    mw_26 = mw.filter(pl.col("year") == 2026).select(
        ["state_fips", pl.col("prevailing_ag_min_wage").alias("ag_min_2026")]
    )

    # Predetermined 2019-2024 state H-2A intensity from county_year_panel
    cyp = pl.read_parquet(
        PROCESSED / "county_year_panel.parquet",
        columns=[
            "state_fips",
            "year",
            "man_hours_certified_start_year",
            "nbr_workers_certified_start_year",
            "bea_farm_emp_2011",
        ],
    ).filter(pl.col("year").is_between(2019, 2024))
    state_h2a = (
        cyp.group_by("state_fips")
        .agg(
            (pl.col("man_hours_certified_start_year").fill_null(0.0).sum() / 6.0).alias(
                "avg_h2a_hours_19_24"
            ),
            (pl.col("nbr_workers_certified_start_year").fill_null(0.0).sum() / 6.0).alias(
                "avg_h2a_workers_19_24"
            ),
            (pl.col("bea_farm_emp_2011").fill_null(0.0).sum() / 6.0).alias(
                "bea_farm_emp_2011"
            ),
        )
        .with_columns(
            (
                pl.col("avg_h2a_workers_19_24")
                / pl.col("bea_farm_emp_2011").clip(lower_bound=1.0)
            )
            .clip(upper_bound=1.0)
            .alias("state_h2a_intensity_19_24")
        )
    )

    # State-level Oct 2, 2025 IFR log effective floor shocks
    state_oct25_shocks = (
        aewr.filter(pl.col("year") == 2025)
        .rename({"aewr_fls": "aewr_2025"})
        .drop("year")
        .join(sr_oct25, on="state_fips", how="inner")
        .join(sr_aug26, on="state_fips", how="left")
        .join(mw_25, on="state_fips", how="left")
        .join(mw_26, on="state_fips", how="left")
        .join(state_h2a, on="state_fips", how="left")
        .with_columns(
            pl.max_horizontal("aewr_2025", "ag_min_2025").alias("eff_floor_2025"),
            pl.max_horizontal("aewr_oct25_us_s1", "ag_min_2026").alias(
                "eff_floor_oct25_us_s1"
            ),
            pl.max_horizontal("aewr_oct25_h2a_s1", "ag_min_2026").alias(
                "eff_floor_oct25_h2a_s1"
            ),
            pl.max_horizontal("aewr_aug26_us_s1", "ag_min_2026").alias(
                "eff_floor_aug26_us_s1"
            ),
            pl.col("state_h2a_intensity_19_24").fill_null(0.0),
        )
        .with_columns(
            (pl.col("eff_floor_oct25_us_s1") / pl.col("eff_floor_2025"))
            .log()
            .alias("dlog_w_us_s1"),
            (pl.col("eff_floor_oct25_h2a_s1") / pl.col("eff_floor_2025"))
            .log()
            .alias("dlog_w_h2a_s1"),
            (pl.col("aewr_oct25_us_s1") / pl.col("aewr_2025"))
            .log()
            .alias("dlog_aewr_raw_us_s1"),
        )
    )
    assert_unique(state_oct25_shocks, ["state_fips"], "state_oct25_shocks")
    assert_geo_columns(state_oct25_shocks, ["state_fips"])

    # Monthly time-varying state effective floor (2004-01..2026-12; 2009 stays null per AEWR-001)
    ym_grid = pl.DataFrame(
        [
            {"year": y, "month": m}
            for y in range(panel_start_year, 2027)
            for m in range(1, 13)
        ]
    )
    all_states = state_oct25_shocks.select("state_fips").unique()
    state_ym = (
        all_states.join(ym_grid, how="cross")
        .join(aewr, on=["state_fips", "year"], how="left")
        .join(mw, on=["state_fips", "year"], how="left")
        .join(
            state_oct25_shocks.select(
                [
                    "state_fips",
                    "eff_floor_oct25_us_s1",
                    "eff_floor_oct25_h2a_s1",
                    "eff_floor_aug26_us_s1",
                ]
            ),
            on="state_fips",
            how="left",
        )
        .with_columns(
            pl.when((pl.col("year") == 2025) & (pl.col("month") >= 10))
            .then(pl.col("eff_floor_oct25_us_s1"))
            .when((pl.col("year") == 2026) & (pl.col("month") <= 7))
            .then(pl.col("eff_floor_oct25_us_s1"))
            .when((pl.col("year") == 2026) & (pl.col("month") >= 8))
            .then(pl.col("eff_floor_aug26_us_s1"))
            .when(pl.col("aewr_fls").is_not_null())
            .then(pl.max_horizontal("aewr_fls", "prevailing_ag_min_wage"))
            .otherwise(None)
            .alias("eff_floor_us_s1_t"),
            pl.when((pl.col("year") == 2025) & (pl.col("month") >= 10))
            .then(pl.col("eff_floor_oct25_h2a_s1"))
            .when(pl.col("year") == 2026)
            .then(pl.col("eff_floor_oct25_h2a_s1"))
            .when(pl.col("aewr_fls").is_not_null())
            .then(pl.max_horizontal("aewr_fls", "prevailing_ag_min_wage"))
            .otherwise(None)
            .alias("eff_floor_h2a_s1_t"),
        )
        .with_columns(
            pl.col("eff_floor_us_s1_t").log().alias("log_w_eff_us_s1_t"),
            pl.col("eff_floor_h2a_s1_t").log().alias("log_w_eff_h2a_s1_t"),
        )
        .select(
            [
                "state_fips",
                "year",
                "month",
                "eff_floor_us_s1_t",
                "log_w_eff_us_s1_t",
                "log_w_eff_h2a_s1_t",
            ]
        )
    )
    assert_unique(state_ym, ["state_fips", "year", "month"], "state_ym_floors")
    write_parquet_atomic(state_oct25_shocks, out_dir / "state_oct25_shocks.parquet")
    write_parquet_atomic(state_ym, out_dir / "state_monthly_floors.parquet")

    print(
        f"[floors] Built state Oct 2025 shocks ({state_oct25_shocks.height} states) "
        f"& {panel_start_year}-2026 monthly floors ({state_ym.height:,} state-months)"
    )

    return state_oct25_shocks, state_ym


@app.cell
def _(
    INTERMEDIATE,
    ams_map,
    assert_unique,
    hub_to_bls_region,
    hub_to_retail_region,
    out_dir,
    panel_start_year,
    pl,
    state_oct25_shocks,
    state_ym,
    write_parquet_atomic,
    xwalk,
):
    # --- 2. Predetermined 2019-2024 Origin Share & Exposure Matrices ---
    # 2A. National physical-pound shares s^0_{k,m,o} from AMS Movement (~is_export)
    mv_pre = (
        pl.read_parquet(INTERMEDIATE / "ams_movement_origin_monthly.parquet")
        .filter(
            pl.col("year").is_between(2019, 2024),
            ~pl.col("is_export"),
            pl.col("origin_geo_type").is_in(["us_single_state", "foreign_import"]),
        )
        .join(ams_map, on="commodity", how="inner")
    )

    mv_shares = (
        mv_pre.group_by(
            [
                "canonical_crop",
                "crop_class",
                "crop_lifecycle",
                "month",
                "origin_geo_type",
                "state_fips",
                "is_import",
            ]
        )
        .agg(pl.col("pounds").sum().alias("lbs_19_24"))
    )
    mv_totals = mv_shares.group_by(["canonical_crop", "month"]).agg(
        pl.col("lbs_19_24").sum().alias("tot_lbs_19_24")
    )
    mv_shares = mv_shares.join(
        mv_totals, on=["canonical_crop", "month"], how="left"
    ).with_columns((pl.col("lbs_19_24") / pl.col("tot_lbs_19_24")).alias("share"))

    # Also build Terminal-based fallback shares for any (crop, month) missing in Movement
    tm_pre_raw = (
        pl.read_parquet(
            INTERMEDIATE / "ams_terminal_market_sku_weekly.parquet",
            columns=[
                "year",
                "month",
                "hub_city",
                "is_balanced_core_hub",
                "origin_geo_type",
                "state_fips",
                "is_import",
                "commodity",
                "n_quotes",
            ],
        )
        .filter(
            pl.col("year").is_between(2019, 2024),
            pl.col("origin_geo_type").is_in(["us_single_state", "foreign_import"]),
        )
        .join(ams_map, on="commodity", how="inner")
    )

    tm_nat_shares = (
        tm_pre_raw.filter(pl.col("is_balanced_core_hub"))
        .group_by(
            [
                "canonical_crop",
                "crop_class",
                "crop_lifecycle",
                "month",
                "origin_geo_type",
                "state_fips",
                "is_import",
            ]
        )
        .agg(pl.col("n_quotes").sum().cast(pl.Float64).alias("q_19_24"))
    )
    tm_nat_totals = tm_nat_shares.group_by(["canonical_crop", "month"]).agg(
        pl.col("q_19_24").sum().alias("tot_q")
    )
    tm_nat_shares = tm_nat_shares.join(
        tm_nat_totals, on=["canonical_crop", "month"], how="left"
    ).with_columns((pl.col("q_19_24") / pl.col("tot_q")).alias("share_tm"))

    # Use Movement physical pounds whenever >= 100k lbs in 2019-2024, else Terminal fallback
    mv_valid_cm = mv_totals.filter(pl.col("tot_lbs_19_24") >= 100_000.0).select(
        ["canonical_crop", "month"]
    )
    shares_primary = pl.concat(
        [
            mv_shares.join(mv_valid_cm, on=["canonical_crop", "month"], how="semi")
            .select(
                [
                    "canonical_crop",
                    "crop_class",
                    "crop_lifecycle",
                    "month",
                    "state_fips",
                    "is_import",
                    "share",
                ]
            )
            .with_columns(pl.lit("movement_lbs").alias("weight_source")),
            tm_nat_shares.join(mv_valid_cm, on=["canonical_crop", "month"], how="anti")
            .select(
                [
                    "canonical_crop",
                    "crop_class",
                    "crop_lifecycle",
                    "month",
                    "state_fips",
                    "is_import",
                    pl.col("share_tm").alias("share"),
                ]
            )
            .with_columns(pl.lit("terminal_quotes").alias("weight_source")),
        ],
        how="vertical",
    )

    # Publish the predetermined origin shares themselves (one row per crop-month
    # and origin; all foreign origins are one row with a null state) so other
    # work can build its own exposures from the same weights.
    origin_shares_crop_month = shares_primary.select(
        [
            "canonical_crop",
            "crop_class",
            "crop_lifecycle",
            "month",
            "state_fips",
            "is_import",
            "share",
            "weight_source",
        ]
    ).sort(["canonical_crop", "month", "is_import", "state_fips"])
    assert_unique(
        origin_shares_crop_month,
        ["canonical_crop", "month", "state_fips", "is_import"],
        "origin_shares_crop_month",
    )
    write_parquet_atomic(
        origin_shares_crop_month, out_dir / "origin_shares_crop_month.parquet"
    )

    # Static Oct 2, 2025 crop-month exposure
    exposure_crop_month = (
        shares_primary.join(
            state_oct25_shocks.select(
                [
                    "state_fips",
                    "dlog_w_us_s1",
                    "dlog_w_h2a_s1",
                    "dlog_aewr_raw_us_s1",
                    "state_h2a_intensity_19_24",
                ]
            ),
            on="state_fips",
            how="left",
        )
        .with_columns(
            pl.when(pl.col("is_import"))
            .then(0.0)
            .otherwise(pl.col("dlog_w_us_s1").fill_null(0.0))
            .alias("st_dlog_us"),
            pl.when(pl.col("is_import"))
            .then(0.0)
            .otherwise(pl.col("dlog_w_h2a_s1").fill_null(0.0))
            .alias("st_dlog_h2a"),
            pl.when(pl.col("is_import"))
            .then(0.0)
            .otherwise(pl.col("dlog_aewr_raw_us_s1").fill_null(0.0))
            .alias("st_dlog_raw"),
            pl.when(pl.col("is_import"))
            .then(0.0)
            .otherwise(pl.col("state_h2a_intensity_19_24").fill_null(0.0))
            .alias("st_h2a_int"),
        )
        .group_by(["canonical_crop", "crop_class", "crop_lifecycle", "month", "weight_source"])
        .agg(
            (pl.when(~pl.col("is_import")).then(pl.col("share")).otherwise(0.0))
            .sum()
            .alias("us_share_19_24"),
            (pl.col("share") * pl.col("st_dlog_us")).sum().alias("dlog_w_us_s1"),
            (pl.col("share") * pl.col("st_dlog_h2a")).sum().alias("dlog_w_h2a_s1"),
            (pl.col("share") * pl.col("st_dlog_raw")).sum().alias("dlog_aewr_raw_us_s1"),
            (pl.col("share") * pl.col("st_h2a_int") * pl.col("st_dlog_us"))
            .sum()
            .alias("dlog_w_h2a_weighted"),
            (pl.col("share") * pl.col("st_h2a_int")).sum().alias("h2a_intensity_weighted"),
        )
        .sort(["canonical_crop", "month"])
    )
    assert_unique(
        exposure_crop_month, ["canonical_crop", "month"], "exposure_crop_month"
    )
    write_parquet_atomic(
        exposure_crop_month, out_dir / "exposure_crop_month.parquet"
    )

    # Time-varying 2004-2026 national crop-year-month log effective floor (for Rockets & Feathers)
    # Note: foreign imports have constant 0 log-floor shift (time-invariant baseline absorbed by crop x month FE).
    us_shares_only = shares_primary.filter(~pl.col("is_import"), pl.col("state_fips").is_not_null())
    exposure_crop_ym = (
        us_shares_only.join(state_ym, on=["state_fips", "month"], how="inner")
        .filter(pl.col("log_w_eff_us_s1_t").is_not_null())
        .group_by(["canonical_crop", "crop_class", "crop_lifecycle", "year", "month"])
        .agg(
            (pl.col("share") * pl.col("log_w_eff_us_s1_t"))
            .sum()
            .alias("log_w_eff_us_s1_t"),
            (pl.col("share") * pl.col("log_w_eff_h2a_s1_t"))
            .sum()
            .alias("log_w_eff_h2a_s1_t"),
            pl.col("share").sum().alias("covered_us_share"),
        )
    )
    max_cov = float(exposure_crop_ym["covered_us_share"].max())
    if max_cov > 1.0001:
        raise ValueError(
            f"exposure_crop_ym covered_us_share exceeds 1.0 (max={max_cov:.6f}); check join keys."
        )
    # Add import-only placebo crops with log_w_eff_us_s1_t = 0.0 across all non-2009 months
    all_crop_ym = (
        xwalk.select(["canonical_crop", "crop_class", "crop_lifecycle"])
        .join(
            pl.DataFrame(
                [
                    {"year": y, "month": m}
                    for y in range(panel_start_year, 2027)
                    if y != 2009
                    for m in range(1, 13)
                ]
            ),
            how="cross",
        )
        .join(
            exposure_crop_ym,
            on=["canonical_crop", "crop_class", "crop_lifecycle", "year", "month"],
            how="left",
        )
        .with_columns(
            pl.col("log_w_eff_us_s1_t").fill_null(0.0),
            pl.col("log_w_eff_h2a_s1_t").fill_null(0.0),
            pl.col("covered_us_share").fill_null(0.0),
        )
        .sort(["canonical_crop", "year", "month"])
    )
    assert_unique(all_crop_ym, ["canonical_crop", "year", "month"], "exposure_crop_ym")
    write_parquet_atomic(all_crop_ym, out_dir / "exposure_crop_ym.parquet")

    # 2B. Subnational Destination Sourcing Exposures (10 Core Hubs, 5 FVWRETAIL Regions, 4 BLS Regions)
    def build_dest_exposure(base_df, dest_col, label):
        agg = base_df.group_by(
            [dest_col, "canonical_crop", "crop_class", "crop_lifecycle", "month", "state_fips", "is_import"]
        ).agg(pl.col("n_quotes").sum().cast(pl.Float64).alias("q"))
        tots = agg.group_by([dest_col, "canonical_crop", "month"]).agg(
            pl.col("q").sum().alias("tot_q")
        )
        dest_shares = (
            agg.join(tots, on=[dest_col, "canonical_crop", "month"], how="left")
            .filter(pl.col("tot_q") >= 20)
            .with_columns((pl.col("q") / pl.col("tot_q")).alias("w"))
        )
        exp = (
            dest_shares
            .join(
                state_oct25_shocks.select(
                    ["state_fips", "dlog_w_us_s1", "dlog_w_h2a_s1", "state_h2a_intensity_19_24"]
                ),
                on="state_fips",
                how="left",
            )
            .with_columns(
                pl.when(pl.col("is_import")).then(0.0).otherwise(pl.col("dlog_w_us_s1").fill_null(0.0)).alias("du"),
                pl.when(pl.col("is_import")).then(0.0).otherwise(pl.col("dlog_w_h2a_s1").fill_null(0.0)).alias("dh"),
                pl.when(pl.col("is_import")).then(0.0).otherwise(pl.col("state_h2a_intensity_19_24").fill_null(0.0)).alias("hi"),
            )
            .group_by([dest_col, "canonical_crop", "crop_class", "crop_lifecycle", "month"])
            .agg(
                pl.col("tot_q").first().alias("sourcing_quotes_19_24"),
                (pl.when(~pl.col("is_import")).then(pl.col("w")).otherwise(0.0)).sum().alias("dest_us_share"),
                (pl.col("w") * pl.col("du")).sum().alias("dest_dlog_w_us_s1"),
                (pl.col("w") * pl.col("dh")).sum().alias("dest_dlog_w_h2a_s1"),
                (pl.col("w") * pl.col("hi")).sum().alias("dest_h2a_intensity"),
                (pl.col("w") * pl.col("hi") * pl.col("du")).sum().alias("dest_dlog_w_h2a_int"),
            )
            .sort([dest_col, "canonical_crop", "month"])
        )
        assert_unique(exp, [dest_col, "canonical_crop", "month"], label)
        dest_shares = dest_shares.select(
            [
                dest_col,
                "canonical_crop",
                "crop_class",
                "crop_lifecycle",
                "month",
                "state_fips",
                "is_import",
                pl.col("w").alias("share"),
                pl.col("tot_q").alias("sourcing_quotes_19_24"),
            ]
        ).sort([dest_col, "canonical_crop", "month", "is_import", "state_fips"])
        assert_unique(
            dest_shares,
            [dest_col, "canonical_crop", "month", "state_fips", "is_import"],
            label.replace("exposure_", "origin_shares_"),
        )
        write_parquet_atomic(
            dest_shares,
            out_dir / (label.replace("exposure_", "origin_shares_") + ".parquet"),
        )
        return exp

    exp_hub = build_dest_exposure(
        tm_pre_raw.filter(pl.col("is_balanced_core_hub")),
        "hub_city",
        "exposure_hub_crop_month",
    )
    exp_retail_reg = build_dest_exposure(
        tm_pre_raw.filter(pl.col("hub_city").is_in(list(hub_to_retail_region)))
        .with_columns(pl.col("hub_city").replace_strict(hub_to_retail_region).alias("region")),
        "region",
        "exposure_retail_region_crop_month",
    )
    exp_bls_reg = build_dest_exposure(
        tm_pre_raw.filter(pl.col("hub_city").is_in(list(hub_to_bls_region)))
        .with_columns(pl.col("hub_city").replace_strict(hub_to_bls_region).alias("area_or_group_code")),
        "area_or_group_code",
        "exposure_bls_region_crop_month",
    )

    write_parquet_atomic(exp_hub, out_dir / "exposure_hub_crop_month.parquet")
    write_parquet_atomic(exp_retail_reg, out_dir / "exposure_retail_region_crop_month.parquet")
    write_parquet_atomic(exp_bls_reg, out_dir / "exposure_bls_region_crop_month.parquet")

    print(
        f"[exposure] National crop-months={exposure_crop_month.height:,}, "
        f"hub-crop-months={exp_hub.height:,}, "
        f"retail-region-crop-months={exp_retail_reg.height:,}, "
        f"bls-region-crop-months={exp_bls_reg.height:,}"
    )

    return all_crop_ym, exp_bls_reg, exp_hub, exp_retail_reg, exposure_crop_month


@app.cell
def _(
    INTERMEDIATE,
    ams_map,
    assert_unique,
    exposure_crop_month,
    out_dir,
    pl,
    re,
    retail_map,
    write_parquet_atomic,
    xwalk,
):
    # --- 2C. Predetermined 2019-2024 Crop-Specific H-2A Cost-Share Index ---
    # Combines FY2019-2024 certified H-2A job-order crop payroll (split evenly across
    # multi-crop orders to avoid double counting) normalized by estimated 2019-2024 U.S.
    # farm-gate value (AMS Movement domestic lbs x FVWRETAIL per-lb benchmark x 0.30).
    h2a_disc = (
        pl.read_parquet(
            INTERMEDIATE / "h2a_disclosure_records.parquet",
            columns=[
                "fiscal_year",
                "case_status",
                "nbr_workers_certified",
                "wage_rate",
                "number_of_hours",
                "job_title",
                "additional_job_requirements",
                "period_begin_date",
                "period_end_date",
            ],
        )
        .filter(pl.col("fiscal_year").is_between(2019, 2024))
        .with_columns(
            pl.col("nbr_workers_certified").cast(pl.Float64, strict=False).fill_null(0.0).alias("wk"),
            pl.col("wage_rate").cast(pl.Float64, strict=False).alias("w_rate"),
            pl.col("number_of_hours").cast(pl.Float64, strict=False).fill_null(40.0).clip(20.0, 65.0).alias("hrs_wk"),
            pl.col("period_begin_date").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False).alias("d0"),
            pl.col("period_end_date").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False).alias("d1"),
        )
        .filter(pl.col("case_status").str.to_lowercase().str.contains("certif"), pl.col("wk") > 0)
        .with_columns(
            ((pl.col("d1") - pl.col("d0")).dt.total_days() / 7.0).fill_null(20.0).clip(2.0, 45.0).alias("dur_wks"),
            pl.when(pl.col("w_rate").is_between(8.0, 35.0)).then(pl.col("w_rate")).otherwise(15.0).alias("hr_wage"),
        )
        .with_columns(
            (pl.col("wk") * pl.col("hrs_wk") * pl.col("dur_wks") * pl.col("hr_wage")).alias("est_payroll"),
            (pl.col("job_title").fill_null("") + " " + pl.col("additional_job_requirements").fill_null(""))
            .str.to_lowercase()
            .alias("txt"),
        )
    )

    _crop_patterns = {
        "Apples": r"\bapples?\b",
        "Artichokes": r"\bartichokes?\b",
        "Asparagus": r"\basparagus\b",
        "Avocados": r"\bavocados?\b",
        "Beans_Green": r"\b(green beans?|snap beans?|string beans?|pole beans?|haricot)\b",
        "Beets": r"\bbeets?\b",
        "Blackberries": r"\bblackberr(y|ies)\b",
        "Blueberries": r"\bblueberr(y|ies)\b",
        "Broccoli": r"\bbroccoli\b",
        "Brussels_Sprouts": r"\bbrussels?\s+sprouts?\b",
        "Cabbage": r"\bcabbages?\b",
        "Cantaloupes": r"\bcantaloupes?\b",
        "Carrots": r"\bcarrots?\b",
        "Cauliflower": r"\bcauliflower\b",
        "Celery": r"\bcelery\b",
        "Cherries": r"\bcherr(y|ies)\b",
        "Cilantro": r"\bcilantro\b",
        "Corn_Sweet": r"\bsweet\s+corn\b",
        "Cucumbers": r"\bcucumbers?\b",
        "Eggplant": r"\beggplants?\b",
        "Grapefruit": r"\bgrapefruits?\b",
        "Grapes": r"\bgrapes?\b|\bvineyards?\b",
        "Greens_Leafy": r"\b(collards?|kale|mustard greens?|turnip greens?|swiss chard|leafy greens?)\b",
        "Honeydews": r"\bhoneydews?\b",
        "Kiwifruit": r"\bkiwis?\b|\bkiwifruits?\b",
        "Lemons": r"\blemons?\b",
        "Lettuce": r"\blettuce\b|\bromaine\b|\biceberg\b",
        "Nectarines": r"\bnectarines?\b",
        "Onions_Dry": r"\bonions?\b",
        "Onions_Green": r"\bgreen\s+onions?\b|\bscallions?\b",
        "Oranges": r"\boranges?\b|\bcitrus\b",
        "Peaches": r"\bpeach(es)?\b",
        "Pears": r"\bpears?\b",
        "Peppers_Bell": r"\b(bell\s+peppers?|sweet\s+peppers?|peppers?)\b",
        "Peppers_Jalapeno": r"\bjalapenos?\b|\bchili\s+peppers?\b|\bhot\s+peppers?\b",
        "Plums": r"\bplums?\b|\bprunes?\b",
        "Potatoes": r"(?<!sweet\s)\bpotato(es)?\b",
        "Radishes": r"\bradish(es)?\b",
        "Raspberries": r"\braspberr(y|ies)\b",
        "Spinach": r"\bspinach\b",
        "Squash": r"\bsquash\b|\bzucchini\b",
        "Strawberries": r"\bstrawberr(y|ies)\b",
        "Sweet_Potatoes": r"\bsweet\s+potato(es)?\b|\byams?\b",
        "Tangerines_Mandarins": r"\b(tangerines?|mandarins?|clementines?|satsumas?)\b",
        "Tomatoes": r"\btomato(es)?\b",
        "Watermelons": r"\bwatermelons?\b",
    }
    _compiled = {_k: re.compile(_v) for _k, _v in _crop_patterns.items()}
    _crop_wk = {_k: 0.0 for _k in _crop_patterns}
    _crop_pay = {_k: 0.0 for _k in _crop_patterns}
    for _t, _w, _p in zip(
        h2a_disc["txt"].to_list(),
        h2a_disc["wk"].to_list(),
        h2a_disc["est_payroll"].to_list(),
    ):
        _hits = [_k for _k, _rx in _compiled.items() if _rx.search(_t)]
        if _hits:
            _sh = 1.0 / len(_hits)
            for _k in _hits:
                _crop_wk[_k] += _w * _sh
                _crop_pay[_k] += _p * _sh

    _rt_lb = (
        pl.read_parquet(
            INTERMEDIATE / "ams_retail_specialty_crops_weekly.parquet",
            columns=["year", "commodity", "size", "wtd_avg_price", "store_count", "is_national"],
        )
        .filter(
            pl.col("year").is_between(2019, 2024),
            pl.col("is_national"),
            pl.col("size").str.to_lowercase().str.contains("^per lb$|^per pound$|^1 lb"),
        )
        .join(retail_map, on="commodity", how="inner")
        .group_by("canonical_crop")
        .agg(
            (
                (pl.col("wtd_avg_price") * pl.col("store_count").fill_null(1)).sum()
                / pl.col("store_count").fill_null(1).sum()
            ).alias("ret_p_lb_19_24")
        )
    )
    _dom_lbs = (
        pl.read_parquet(INTERMEDIATE / "ams_movement_origin_monthly.parquet")
        .filter(pl.col("year").is_between(2019, 2024), ~pl.col("is_export"), ~pl.col("is_import"))
        .join(ams_map, on="commodity", how="inner")
        .group_by("canonical_crop")
        .agg((pl.col("pounds").sum() / 6.0).alias("dom_lbs_yr_19_24"))
    )
    _geo_int = exposure_crop_month.group_by("canonical_crop").agg(
        pl.col("h2a_intensity_weighted").mean().alias("geo_h2a_int_19_24"),
        pl.col("us_share_19_24").mean().alias("ann_us_share_19_24"),
        pl.col("dlog_w_us_s1").mean().alias("ann_dlog_w_us_s1"),
    )

    _h2a_rows = pl.DataFrame(
        [
            {
                "canonical_crop": _k,
                "h2a_workers_yr_19_24": _crop_wk[_k] / 6.0,
                "h2a_payroll_m_yr_19_24": _crop_pay[_k] / 6.0 / 1e6,
            }
            for _k in _crop_patterns
        ]
    )
    _cs_base = (
        xwalk.select(["canonical_crop", "crop_class", "crop_lifecycle"])
        .join(_h2a_rows, on="canonical_crop", how="left")
        .join(_dom_lbs, on="canonical_crop", how="left")
        .join(_rt_lb, on="canonical_crop", how="left")
        .join(_geo_int, on="canonical_crop", how="left")
        .with_columns(
            pl.col("h2a_workers_yr_19_24").fill_null(0.0),
            pl.col("h2a_payroll_m_yr_19_24").fill_null(0.0),
            pl.col("dom_lbs_yr_19_24").fill_null(0.0),
            pl.col("ret_p_lb_19_24").fill_null(2.0),
        )
        .with_columns(
            (pl.col("dom_lbs_yr_19_24") * pl.col("ret_p_lb_19_24") * 0.30 / 1e6).alias(
                "est_farm_val_m_yr_19_24"
            )
        )
        .with_columns(
            pl.when(pl.col("est_farm_val_m_yr_19_24") >= 1.0)
            .then(pl.col("h2a_payroll_m_yr_19_24") / pl.col("est_farm_val_m_yr_19_24"))
            .otherwise(0.0)
            .alias("direct_h2a_cost_share")
        )
    )
    _hand_sub = _cs_base.filter(pl.col("crop_class") == "hand_harvested")
    _med_direct = float(_hand_sub["direct_h2a_cost_share"].median())
    _med_geo = float(_hand_sub["geo_h2a_int_19_24"].median())
    crop_h2a_cost_shares = _cs_base.with_columns(
        (
            (pl.col("crop_class") == "hand_harvested")
            & (pl.col("direct_h2a_cost_share") >= _med_direct)
        ).alias("is_high_direct_h2a_crop"),
        (
            (pl.col("crop_class") == "hand_harvested")
            & (pl.col("geo_h2a_int_19_24") >= _med_geo)
        ).alias("is_high_geo_h2a_crop"),
    ).sort("direct_h2a_cost_share", descending=True)

    assert_unique(crop_h2a_cost_shares, ["canonical_crop"], "crop_h2a_cost_shares")
    write_parquet_atomic(crop_h2a_cost_shares, out_dir / "crop_h2a_cost_shares.parquet")
    print(
        f"[cost_shares] Built crop_h2a_cost_shares ({crop_h2a_cost_shares.height} crops; "
        f"hand median direct={_med_direct:.4f}, geo_h2a={_med_geo:.4f})"
    )

    return (crop_h2a_cost_shares,)


@app.cell
def _(
    INTERMEDIATE,
    all_crop_ym,
    ams_map,
    ap_map,
    assert_unique,
    crop_h2a_cost_shares,
    exp_bls_reg,
    exp_hub,
    exp_retail_reg,
    exposure_crop_month,
    out_dir,
    panel_start_year,
    pl,
    ppi_map,
    retail_map,
    state_oct25_shocks,
    state_ym,
    write_json_atomic,
    write_parquet_atomic,
):
    # --- 3. Build Monthly Analysis Panels Across All 4 Supply-Chain Tiers (2004-2026) ---
    exp_cols = [
        "canonical_crop",
        "month",
        "us_share_19_24",
        "dlog_w_us_s1",
        "dlog_w_h2a_s1",
        "dlog_aewr_raw_us_s1",
        "dlog_w_h2a_weighted",
        "h2a_intensity_weighted",
    ]
    crop_cs_cols = crop_h2a_cost_shares.select(
        [
            "canonical_crop",
            "direct_h2a_cost_share",
            "is_high_direct_h2a_crop",
            "is_high_geo_h2a_crop",
        ]
    )
    exp_nat = exposure_crop_month.select(exp_cols).join(
        crop_cs_cols, on="canonical_crop", how="left"
    )
    ym_nat = all_crop_ym.select(
        ["canonical_crop", "year", "month", "log_w_eff_us_s1_t", "log_w_eff_h2a_s1_t"]
    )

    # 3A. Shipping Point FOB (within-SKU monthly, 2004-2026)
    sp = (
        pl.read_parquet(
            INTERMEDIATE / "ams_shipping_point_daily.parquet",
            columns=[
                "year",
                "month",
                "district_raw",
                "origin_geo_type",
                "state_fips",
                "is_import",
                "commodity",
                "sku_key",
                "log_price",
                "price_mid",
                "has_valid_price",
            ],
        )
        .filter(pl.col("year") >= panel_start_year, pl.col("has_valid_price"))
        .join(ams_map, on="commodity", how="inner")
        .group_by(
            [
                "year",
                "month",
                "canonical_crop",
                "crop_class",
                "crop_lifecycle",
                "district_raw",
                "origin_geo_type",
                "state_fips",
                "is_import",
                "sku_key",
            ]
        )
        .agg(
            pl.col("log_price").mean().alias("mean_log_price"),
            pl.col("price_mid").mean().alias("mean_price"),
            pl.len().cast(pl.Int32).alias("n_quotes"),
        )
        .join(exp_nat, on=["canonical_crop", "month"], how="inner")
        .join(ym_nat, on=["canonical_crop", "year", "month"], how="left")
        .join(
            state_oct25_shocks.select(
                [
                    "state_fips",
                    pl.col("dlog_w_us_s1").alias("origin_dlog_w_us_s1"),
                    pl.col("dlog_w_h2a_s1").alias("origin_dlog_w_h2a_s1"),
                ]
            ),
            on="state_fips",
            how="left",
        )
        .with_columns(
            pl.when(pl.col("is_import"))
            .then(0.0)
            .otherwise(pl.col("origin_dlog_w_us_s1"))
            .alias("origin_dlog_w_us_s1"),
            pl.when(pl.col("is_import"))
            .then(0.0)
            .otherwise(pl.col("origin_dlog_w_h2a_s1"))
            .alias("origin_dlog_w_h2a_s1"),
        )
    )
    assert_unique(
        sp, ["year", "month", "canonical_crop", "district_raw", "origin_geo_type", "sku_key"], "panel_fob"
    )
    write_parquet_atomic(sp, out_dir / "panel_fob_sku_monthly.parquet")

    # 3B. Terminal Market (10 Balanced Core Hubs, within-SKU-hub monthly, 2004-2026)
    tm = (
        pl.read_parquet(
            INTERMEDIATE / "ams_terminal_market_sku_weekly.parquet",
            columns=[
                "year",
                "month",
                "hub_city",
                "is_balanced_core_hub",
                "origin_geo_type",
                "state_fips",
                "is_import",
                "commodity",
                "sku_key",
                "n_quotes",
                "mean_log_price",
            ],
        )
        .filter(pl.col("year") >= panel_start_year, pl.col("is_balanced_core_hub"))
        .join(ams_map, on="commodity", how="inner")
        .with_columns((pl.col("mean_log_price") * pl.col("n_quotes")).alias("w_lp"))
        .group_by(
            [
                "year",
                "month",
                "hub_city",
                "canonical_crop",
                "crop_class",
                "crop_lifecycle",
                "sku_key",
            ]
        )
        .agg(
            (pl.col("w_lp").sum() / pl.col("n_quotes").sum()).alias("mean_log_price"),
            pl.col("n_quotes").sum().cast(pl.Int32).alias("n_quotes"),
        )
        .join(exp_nat, on=["canonical_crop", "month"], how="inner")
        .join(ym_nat, on=["canonical_crop", "year", "month"], how="left")
        .join(
            exp_hub.select(
                [
                    "hub_city",
                    "canonical_crop",
                    "month",
                    "dest_us_share",
                    "dest_dlog_w_us_s1",
                    "dest_dlog_w_h2a_s1",
                    "dest_h2a_intensity",
                    "dest_dlog_w_h2a_int",
                ]
            ),
            on=["hub_city", "canonical_crop", "month"],
            how="left",
        )
    )
    assert_unique(tm, ["year", "month", "hub_city", "canonical_crop", "sku_key"], "panel_terminal")
    write_parquet_atomic(tm, out_dir / "panel_terminal_hub_sku_monthly.parquet")

    # 3C. Movement Quantities & Domestic Market Share (National crop-month & State-crop-month, 2004-2026)
    # Use ams_movement_daily filtered to truck_air_boat (excluding National Rail/Piggyback
    # slug 3282 which AMS discontinued in mid-2025), and flag crops whose domestic
    # AMS Movement reporting went dark in 2025 (Oranges, Lemons, Tangerines, Grapefruit,
    # Carrots, Kiwifruit) so quantity regressions stay strictly balanced across 2022-2026.
    mv_raw = (
        pl.read_parquet(
            INTERMEDIATE / "ams_movement_daily.parquet",
            columns=[
                "year",
                "month",
                "movement_source",
                "commodity",
                "origin_geo_type",
                "state_fips",
                "is_import",
                "is_export",
                "pounds",
            ],
        )
        .filter(
            pl.col("year") >= panel_start_year,
            ~pl.col("is_export"),
            pl.col("movement_source") == "truck_air_boat",
        )
        .join(ams_map, on="commodity", how="inner")
    )
    discontinued_dom_2025 = {
        "Oranges",
        "Lemons",
        "Tangerines_Mandarins",
        "Grapefruit",
        "Carrots",
        "Kiwifruit",
    }
    mv_nat = (
        mv_raw.group_by(["year", "month", "canonical_crop", "crop_class", "crop_lifecycle"])
        .agg(
            pl.when(~pl.col("is_import")).then(pl.col("pounds")).otherwise(0.0).sum().alias("domestic_lbs"),
            pl.when(pl.col("is_import")).then(pl.col("pounds")).otherwise(0.0).sum().alias("import_lbs"),
            pl.col("pounds").sum().alias("total_lbs"),
        )
        .with_columns(
            (pl.col("domestic_lbs") / pl.col("total_lbs")).alias("domestic_share"),
            pl.when(pl.col("domestic_lbs") > 0).then(pl.col("domestic_lbs").log()).otherwise(None).alias("log_domestic_lbs"),
            pl.when(pl.col("import_lbs") > 0).then(pl.col("import_lbs").log()).otherwise(None).alias("log_import_lbs"),
            pl.col("total_lbs").log().alias("log_total_lbs"),
            (~pl.col("canonical_crop").is_in(list(discontinued_dom_2025))).alias("is_balanced_movement_reporter"),
        )
        .join(exp_nat, on=["canonical_crop", "month"], how="inner")
        .join(ym_nat, on=["canonical_crop", "year", "month"], how="left")
    )
    assert_unique(mv_nat, ["year", "month", "canonical_crop"], "panel_movement_nat")
    write_parquet_atomic(mv_nat, out_dir / "panel_movement_crop_monthly.parquet")

    mv_state = (
        mv_raw.filter(
            pl.col("origin_geo_type") == "us_single_state",
            pl.col("state_fips").is_not_null(),
            ~pl.col("canonical_crop").is_in(list(discontinued_dom_2025)),
        )
        .group_by(["year", "month", "state_fips", "canonical_crop", "crop_class", "crop_lifecycle"])
        .agg(pl.col("pounds").sum().alias("state_lbs"))
        .join(
            mv_nat.select(["year", "month", "canonical_crop", "total_lbs", "domestic_lbs"]),
            on=["year", "month", "canonical_crop"],
            how="left",
        )
        .with_columns(
            (pl.col("state_lbs") / pl.col("total_lbs")).alias("state_share_of_total"),
            (pl.col("state_lbs") / pl.col("domestic_lbs")).alias("state_share_of_us"),
            pl.col("state_lbs").log().alias("log_state_lbs"),
        )
        .join(
            state_oct25_shocks.select(["state_fips", "dlog_w_us_s1", "dlog_w_h2a_s1", "state_h2a_intensity_19_24"]),
            on="state_fips",
            how="inner",
        )
        .join(
            state_ym.select(["state_fips", "year", "month", "log_w_eff_us_s1_t"]),
            on=["state_fips", "year", "month"],
            how="left",
        )
    )
    assert_unique(mv_state, ["year", "month", "state_fips", "canonical_crop"], "panel_movement_state")
    write_parquet_atomic(mv_state, out_dir / "panel_movement_state_crop_monthly.parquet")

    # 3D. AMS FVWRETAIL Weekly-to-Monthly SKU x Region (2007-09..2026)
    rt = (
        pl.read_parquet(INTERMEDIATE / "ams_retail_specialty_crops_weekly.parquet")
        .filter(pl.col("year") >= panel_start_year, pl.col("has_valid_price"))
        .join(retail_map, on="commodity", how="inner")
        .with_columns(
            (pl.col("log_wtd_avg_price") * pl.col("store_count").fill_null(1).clip(lower_bound=1)).alias("w_lp"),
            pl.col("store_count").fill_null(1).clip(lower_bound=1).alias("w_sc"),
        )
        .group_by(
            [
                "year",
                "month",
                "region",
                "is_contiguous_region",
                "is_national",
                "canonical_crop",
                "crop_class",
                "crop_lifecycle",
                "sku_key",
            ]
        )
        .agg(
            (pl.col("w_lp").sum() / pl.col("w_sc").sum()).alias("mean_log_price"),
            pl.col("wtd_avg_price").mean().alias("mean_price"),
            pl.col("store_count").sum().cast(pl.Float64).alias("total_store_ads"),
            pl.col("store_count").mean().alias("avg_weekly_store_ads"),
            pl.col("pct_marked_local").mean().alias("mean_pct_local"),
            pl.len().cast(pl.Int32).alias("n_weeks"),
        )
        .with_columns(
            pl.col("total_store_ads").clip(lower_bound=1.0).log().alias("log_store_ads"),
            pl.col("avg_weekly_store_ads").clip(lower_bound=1.0).log().alias("log_avg_weekly_ads"),
        )
        .join(exp_nat, on=["canonical_crop", "month"], how="inner")
        .join(ym_nat, on=["canonical_crop", "year", "month"], how="left")
        .join(
            exp_retail_reg.select(
                [
                    "region",
                    "canonical_crop",
                    "month",
                    "dest_us_share",
                    "dest_dlog_w_us_s1",
                    "dest_dlog_w_h2a_s1",
                    "dest_h2a_intensity",
                    "dest_dlog_w_h2a_int",
                ]
            ),
            on=["region", "canonical_crop", "month"],
            how="left",
        )
    )
    assert_unique(rt, ["year", "month", "region", "canonical_crop", "sku_key"], "panel_retail")
    write_parquet_atomic(rt, out_dir / "panel_retail_sku_region_monthly.parquet")

    # 3E. BLS PPI Individual Produce Series (WPU011*, 2004-2026)
    ppi = (
        pl.read_parquet(INTERMEDIATE / "bls_ppi_food_prices.parquet")
        .filter(pl.col("year") >= panel_start_year, ~pl.col("is_annual_avg"), pl.col("value").is_not_null(), pl.col("value") > 0)
        .join(ppi_map, on="series_id", how="inner")
        .with_columns(pl.col("value").log().alias("log_price"))
        .join(exp_nat, on=["canonical_crop", "month"], how="inner")
        .join(ym_nat, on=["canonical_crop", "year", "month"], how="left")
    )
    assert_unique(ppi, ["series_id", "year", "month"], "panel_bls_ppi")
    write_parquet_atomic(ppi, out_dir / "panel_bls_ppi_monthly.parquet")

    # 3F. BLS Average Price Produce Series (National + 4 Census Regions, 2004-2026)
    ap = (
        pl.read_parquet(INTERMEDIATE / "bls_ap_food_prices.parquet")
        .filter(pl.col("year") >= panel_start_year, ~pl.col("is_annual_avg"), pl.col("value").is_not_null(), pl.col("value") > 0)
        .join(ap_map, on="item_code", how="inner")
        .with_columns(
            pl.col("value").log().alias("log_price"),
            (pl.col("area_or_group_code") == "0000").alias("is_national"),
        )
        .join(exp_nat, on=["canonical_crop", "month"], how="inner")
        .join(ym_nat, on=["canonical_crop", "year", "month"], how="left")
        .join(
            exp_bls_reg.select(
                [
                    "area_or_group_code",
                    "canonical_crop",
                    "month",
                    "dest_us_share",
                    "dest_dlog_w_us_s1",
                    "dest_dlog_w_h2a_s1",
                    "dest_h2a_intensity",
                    "dest_dlog_w_h2a_int",
                ]
            ),
            on=["area_or_group_code", "canonical_crop", "month"],
            how="left",
        )
    )
    assert_unique(ap, ["series_id", "year", "month"], "panel_bls_ap")
    write_parquet_atomic(ap, out_dir / "panel_bls_ap_monthly.parquet")

    # 3G. BLS CPI-U Crop-Specific Fresh Produce Sub-Indices (NSA U.S. City Average, 2004-2026)
    # SEFK01 Apples, SEFK02 Bananas (import placebo), SEFK03 Citrus (weighted across
    # Oranges/Lemons/Grapefruit/Tangerines), SEFL01 Potatoes, SEFL02 Lettuce, SEFL03 Tomatoes.
    cpi_item_crop_map = pl.DataFrame(
        [
            {"item_code": "SEFK01", "canonical_crop": "Apples", "cpi_class": "hand_harvested"},
            {"item_code": "SEFK02", "canonical_crop": "Bananas", "cpi_class": "import_placebo"},
            {"item_code": "SEFK03", "canonical_crop": "Oranges", "cpi_class": "hand_harvested"},
            {"item_code": "SEFK03", "canonical_crop": "Lemons", "cpi_class": "hand_harvested"},
            {"item_code": "SEFK03", "canonical_crop": "Grapefruit", "cpi_class": "hand_harvested"},
            {"item_code": "SEFK03", "canonical_crop": "Tangerines_Mandarins", "cpi_class": "hand_harvested"},
            {"item_code": "SEFL01", "canonical_crop": "Potatoes", "cpi_class": "mechanized"},
            {"item_code": "SEFL02", "canonical_crop": "Lettuce", "cpi_class": "hand_harvested"},
            {"item_code": "SEFL03", "canonical_crop": "Tomatoes", "cpi_class": "hand_harvested"},
        ]
    )
    cpi_exp_month = (
        cpi_item_crop_map.join(exp_nat, on="canonical_crop", how="inner")
        .group_by(["item_code", "cpi_class", "month"])
        .agg(
            pl.col("us_share_19_24").mean().alias("us_share_19_24"),
            pl.col("dlog_w_us_s1").mean().alias("dlog_w_us_s1"),
            pl.col("dlog_w_h2a_s1").mean().alias("dlog_w_h2a_s1"),
        )
    )
    cpi_exp_ym = (
        cpi_item_crop_map.join(ym_nat, on="canonical_crop", how="inner")
        .group_by(["item_code", "year", "month"])
        .agg(
            pl.col("log_w_eff_us_s1_t").mean().alias("log_w_eff_us_s1_t"),
            pl.col("log_w_eff_h2a_s1_t").mean().alias("log_w_eff_h2a_s1_t"),
        )
    )
    cpi = (
        pl.read_parquet(INTERMEDIATE / "bls_cpi_food_prices.parquet")
        .filter(
            pl.col("year") >= panel_start_year,
            ~pl.col("is_annual_avg"),
            pl.col("area_or_group_code") == "0000",
            pl.col("series_id").str.starts_with("CUUR"),
            pl.col("value").is_not_null(),
            pl.col("value") > 0,
        )
        .join(cpi_exp_month, on=["item_code", "month"], how="inner")
        .join(cpi_exp_ym, on=["item_code", "year", "month"], how="left")
        .with_columns(
            pl.col("value").log().alias("log_price"),
            pl.col("item_code").alias("canonical_crop"),
            pl.col("cpi_class").alias("crop_class"),
        )
    )
    assert_unique(cpi, ["series_id", "year", "month"], "panel_bls_cpi")
    write_parquet_atomic(cpi, out_dir / "panel_bls_cpi_monthly.parquet")

    summary = {
        "panel_fob_sku_monthly": {"rows": sp.height, "crops": sp["canonical_crop"].n_unique(), "skus": sp["sku_key"].n_unique()},
        "panel_terminal_hub_sku_monthly": {"rows": tm.height, "crops": tm["canonical_crop"].n_unique(), "skus": tm["sku_key"].n_unique()},
        "panel_movement_crop_monthly": {"rows": mv_nat.height, "crops": mv_nat["canonical_crop"].n_unique()},
        "panel_movement_state_crop_monthly": {"rows": mv_state.height, "crops": mv_state["canonical_crop"].n_unique(), "states": mv_state["state_fips"].n_unique()},
        "panel_retail_sku_region_monthly": {"rows": rt.height, "crops": rt["canonical_crop"].n_unique(), "skus": rt["sku_key"].n_unique()},
        "panel_bls_ppi_monthly": {"rows": ppi.height, "crops": ppi["canonical_crop"].n_unique(), "series": ppi["series_id"].n_unique()},
        "panel_bls_ap_monthly": {"rows": ap.height, "crops": ap["canonical_crop"].n_unique(), "series": ap["series_id"].n_unique()},
        "panel_bls_cpi_monthly": {"rows": cpi.height, "items": cpi["item_code"].n_unique(), "series": cpi["series_id"].n_unique()},
    }
    write_json_atomic(summary, out_dir / "build_manifest.json")
    print("\n=== Food-Prices Analysis Panels Built ===")
    for k, v in summary.items():
        print(f"  {k:36s}: {v}")


if __name__ == "__main__":
    app.run()
