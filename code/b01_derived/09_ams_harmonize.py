# Purpose: Build design-neutral harmonized USDA AMS produce price and movement
# panels across Shipping Point FOB, Terminal Market, Movement, and FVWRETAIL
# (2004-2026) with canonical string state FIPS and complete provenance audits.
# Shipping Point rows keep the reporter's appearance/quality/condition
# descriptors and supply/demand/market tone; Terminal weekly SKU rows keep
# counts of quotes carrying each descriptor class. Neither enters `sku_key`.
# Inputs: data/raw/mymarketnews_reports/ and
#         data/intermediate/cache/mymarketnews_reports_manifest.parquet.
# Outputs: data/intermediate/ams_shipping_point_daily.parquet,
#          data/intermediate/ams_terminal_market_sku_weekly.parquet,
#          data/intermediate/ams_movement_daily.parquet,
#          data/intermediate/ams_movement_origin_monthly.parquet,
#          data/intermediate/ams_retail_specialty_crops_weekly.parquet,
#          data/intermediate/ams_origin_geo_audit.parquet, and
#          data/intermediate/ams_harmonization_audit.json.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import os
    from datetime import UTC, datetime

    os.environ.setdefault("POLARS_TEMP_DIR", "/tmp/polars-spill")
    import polars as pl

    from h2a.ams import (
        BALANCED_CORE_TERMINAL_HUBS,
        CONTIGUOUS_RETAIL_REGIONS,
        STATE_ABBR_TO_FIPS,
        attach_parsed_prices,
        build_origin_geo_lookup,
        normalize_grade_expr,
        normalize_organic_expr,
        normalize_token_expr,
        normalize_unit_sales_expr,
    )
    from h2a.geography import assert_geo_columns
    from h2a.paths import CACHE, INTERMEDIATE, RAW

    return (
        BALANCED_CORE_TERMINAL_HUBS,
        CACHE,
        CONTIGUOUS_RETAIL_REGIONS,
        INTERMEDIATE,
        RAW,
        STATE_ABBR_TO_FIPS,
        UTC,
        assert_geo_columns,
        attach_parsed_prices,
        build_origin_geo_lookup,
        datetime,
        json,
        normalize_grade_expr,
        normalize_organic_expr,
        normalize_token_expr,
        normalize_unit_sales_expr,
        pl,
    )


@app.cell
def _(CACHE, INTERMEDIATE, RAW, json, pl):
    raw_dir = RAW / "mymarketnews_reports"
    manifest_path = CACHE / "mymarketnews_reports_manifest.parquet"
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Missing MARS manifest {manifest_path}. Run "
            "code/a01_sources/10_mymarketnews_get_reports.py first."
        )

    manifest = pl.read_parquet(manifest_path)

    def slugs_for_market_type(mtype):
        return set(
            manifest.filter(
                pl.col("market_types").list.contains(mtype),
                ~pl.col("offices").list.contains(
                    "Washington, DC International - SC"
                ),
            )["slug_id"]
            .cast(pl.String)
            .to_list()
        )

    shipping_slugs = slugs_for_market_type("Shipping Point")
    terminal_slugs = slugs_for_market_type("Terminal")
    movement_slugs = slugs_for_market_type("Movement")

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

    def assert_unique_key(df, key_cols, label):
        dups = df.group_by(key_cols).len().filter(pl.col("len") > 1)
        if dups.height > 0:
            raise ValueError(
                f"{label} has {dups.height} duplicate rows on key {key_cols}."
            )

    outputs = {
        "shipping_daily": INTERMEDIATE / "ams_shipping_point_daily.parquet",
        "terminal_weekly": INTERMEDIATE / "ams_terminal_market_sku_weekly.parquet",
        "movement_daily": INTERMEDIATE / "ams_movement_daily.parquet",
        "movement_monthly": INTERMEDIATE / "ams_movement_origin_monthly.parquet",
        "retail_weekly": INTERMEDIATE
        / "ams_retail_specialty_crops_weekly.parquet",
        "geo_audit": INTERMEDIATE / "ams_origin_geo_audit.parquet",
        "audit_json": INTERMEDIATE / "ams_harmonization_audit.json",
    }

    print(
        f"Manifest slugs loaded: shipping={len(shipping_slugs)}, "
        f"terminal={len(terminal_slugs)}, movement={len(movement_slugs)}"
    )

    return (
        assert_unique_key,
        movement_slugs,
        outputs,
        raw_dir,
        shipping_slugs,
        terminal_slugs,
        write_json_atomic,
        write_parquet_atomic,
    )


@app.cell
def _(
    assert_geo_columns,
    attach_parsed_prices,
    build_origin_geo_lookup,
    normalize_grade_expr,
    normalize_organic_expr,
    normalize_token_expr,
    normalize_unit_sales_expr,
    outputs,
    pl,
    raw_dir,
    shipping_slugs,
    write_parquet_atomic,
):
    # --- 1. Shipping Point (FOB) Daily Food-Produce Panel (2004-2026) ---
    sp_cols = [
        "report_date",
        "slug_id",
        "office_city",
        "office_state",
        "district",
        "import_export_flag",
        "basis_of_sale",
        "grp",
        "commodity",
        "var",
        "pkg",
        "unit_sales",
        "grade",
        "item_size",
        "organic",
        "env",
        "storage",
        "season",
        "appear",
        "quality",
        "cond",
        "supply_tone_comments",
        "demand_tone_comments",
        "market_tone_comments",
        "low_price",
        "high_price",
        "mostly_low_price",
        "mostly_high_price",
    ]
    sp_frames = []
    for _f in sorted(raw_dir.glob("*/shipping_*.parquet")):
        _slug = _f.stem.split("_")[-1]
        if _slug not in shipping_slugs:
            continue
        _d = pl.read_parquet(_f, columns=sp_cols).filter(
            pl.col("grp") != "Ornamentals"
        )
        if _d.height > 0:
            sp_frames.append(_d)

    sp_raw = pl.concat(sp_frames, how="vertical")
    _unit_norm, _price_scale = normalize_unit_sales_expr("unit_sales")

    sp_norm = (
        sp_raw.with_columns(
            pl.col("report_date")
            .str.strptime(pl.Date, "%m/%d/%Y", strict=False)
            .alias("report_date"),
            pl.col("slug_id").cast(pl.String).str.strip_chars().alias("slug_id"),
            pl.lit("").alias("origin_raw"),
            pl.col("district").fill_null("").str.strip_chars().alias("district_raw"),
            pl.col("import_export_flag")
            .fill_null("")
            .str.strip_chars()
            .alias("import_export_raw"),
            normalize_token_expr("grp", "crop_group"),
            normalize_token_expr("commodity", "commodity"),
            normalize_token_expr("var", "variety"),
            normalize_token_expr("pkg", "package"),
            pl.col("unit_sales")
            .fill_null("")
            .str.strip_chars()
            .alias("unit_sales_raw"),
            _unit_norm,
            _price_scale,
            normalize_grade_expr("grade"),
            normalize_token_expr("item_size", "item_size"),
            normalize_organic_expr("organic"),
            normalize_token_expr("env", "environment_norm"),
            normalize_token_expr("storage", "storage"),
            normalize_token_expr("basis_of_sale", "basis_of_sale"),
            normalize_token_expr("season", "season"),
            # Reporter descriptors and tone: blank and "N/A" both become "N/A".
            # They describe the lot or the day's market and never enter sku_key.
            normalize_token_expr("appear", "appearance_norm"),
            normalize_token_expr("quality", "quality_norm"),
            normalize_token_expr("cond", "condition_norm"),
            normalize_token_expr("supply_tone_comments", "supply_tone"),
            normalize_token_expr("demand_tone_comments", "demand_tone"),
            normalize_token_expr("market_tone_comments", "market_tone"),
        )
        .filter(pl.col("report_date").is_not_null())
        .with_columns(
            pl.col("report_date").dt.year().cast(pl.Int32).alias("year"),
            pl.col("report_date").dt.month().cast(pl.Int32).alias("month"),
            pl.col("report_date").dt.iso_year().cast(pl.Int32).alias("iso_year"),
            pl.col("report_date").dt.week().cast(pl.Int32).alias("iso_week"),
        )
    )
    sp_norm = attach_parsed_prices(sp_norm)

    _sp_triples = (
        sp_norm.select(["origin_raw", "district_raw", "import_export_raw"])
        .unique()
        .iter_rows()
    )
    sp_geo_lkp = build_origin_geo_lookup(list(_sp_triples))

    sp_out = (
        sp_norm.join(
            sp_geo_lkp,
            on=["origin_raw", "district_raw", "import_export_raw"],
            how="left",
        )
        .with_columns(
            pl.concat_str(
                [
                    pl.col("commodity"),
                    pl.col("variety"),
                    pl.col("package"),
                    pl.col("unit_sales_norm"),
                    pl.col("grade_norm"),
                    pl.col("item_size"),
                    pl.col("organic_norm"),
                    pl.col("environment_norm"),
                    pl.col("storage"),
                ],
                separator="|",
            ).alias("sku_key"),
            pl.when(pl.col("has_valid_price"))
            .then(pl.col("price_mid").log())
            .otherwise(None)
            .alias("log_price"),
        )
        .select(
            [
                "report_date",
                "year",
                "month",
                "iso_year",
                "iso_week",
                "slug_id",
                "office_city",
                "office_state",
                "district_raw",
                "import_export_raw",
                "origin_geo_type",
                "state_fips",
                "state_fips_list",
                "origin_country",
                "is_import",
                "crop_group",
                "commodity",
                "variety",
                "package",
                "unit_sales_raw",
                "unit_sales_norm",
                "grade_norm",
                "item_size",
                "organic_norm",
                "environment_norm",
                "storage",
                "basis_of_sale",
                "season",
                "sku_key",
                "price_mid",
                "log_price",
                "price_low",
                "price_high",
                "mostly_low",
                "mostly_high",
                "price_basis",
                "has_valid_price",
                "appearance_norm",
                "quality_norm",
                "condition_norm",
                "supply_tone",
                "demand_tone",
                "market_tone",
            ]
        )
        .sort(["report_date", "slug_id", "district_raw", "sku_key"])
    )
    assert_geo_columns(sp_out, ["state_fips"], allow_null=["state_fips"])
    write_parquet_atomic(sp_out, outputs["shipping_daily"])

    sp_geo_audit = (
        sp_out.group_by(
            [
                "district_raw",
                "import_export_raw",
                "origin_geo_type",
                "state_fips",
                "state_fips_list",
                "origin_country",
                "is_import",
            ]
        )
        .len()
        .rename({"len": "n_rows"})
        .with_columns(
            pl.lit("shipping_point").alias("ams_source"),
            pl.lit("").alias("origin_raw"),
        )
    )
    sp_summary = {
        "rows": sp_out.height,
        "valid_price_rows": int(sp_out["has_valid_price"].sum()),
        "min_date": str(sp_out["report_date"].min()),
        "max_date": str(sp_out["report_date"].max()),
        "commodities": sp_out["commodity"].n_unique(),
        "skus": sp_out["sku_key"].n_unique(),
        "descriptor_row_counts": {
            _c: int((sp_out[_c] != "N/A").sum())
            for _c in [
                "appearance_norm",
                "quality_norm",
                "condition_norm",
                "supply_tone",
                "demand_tone",
                "market_tone",
            ]
        },
        "geo_type_counts": {
            r["origin_geo_type"]: int(r["len"])
            for r in sp_out.group_by("origin_geo_type").len().iter_rows(named=True)
        },
    }
    print(
        f"[shipping_point] Wrote {sp_out.height:,} daily rows "
        f"({sp_summary['valid_price_rows']:,} valid prices, "
        f"{sp_summary['min_date']}..{sp_summary['max_date']})"
    )

    return sp_geo_audit, sp_summary


@app.cell
def _(
    BALANCED_CORE_TERMINAL_HUBS,
    STATE_ABBR_TO_FIPS,
    assert_geo_columns,
    assert_unique_key,
    attach_parsed_prices,
    build_origin_geo_lookup,
    normalize_grade_expr,
    normalize_organic_expr,
    normalize_token_expr,
    normalize_unit_sales_expr,
    outputs,
    pl,
    raw_dir,
    terminal_slugs,
    write_parquet_atomic,
):
    # --- 2. Terminal Market Weekly Within-SKU Panel (2004-2026, year-by-year) ---
    tm_cols = [
        "report_date",
        "slug_id",
        "market_location_city",
        "market_location_state",
        "category",
        "commodity",
        "variety",
        "repack",
        "package",
        "storage",
        "grade",
        "unit_sales",
        "item_size",
        "organic",
        "origin",
        "district",
        "environment",
        "appearance",
        "quality",
        "condition",
        "low_price",
        "high_price",
        "mostly_low_price",
        "mostly_high_price",
    ]
    # Reporter descriptor classes counted per weekly SKU row. "Below" is the
    # Fair/Ordinary/Poor rungs of the AMS scale; "above" is Good/Fine/Premium.
    # Holdovers (unsold stock carried from an earlier day) is its own condition.
    tm_descriptor_counts = {
        "n_appearance_fine": pl.col("appearance_norm") == "Fine Appearance",
        "n_appearance_below": pl.col("appearance_norm").is_in(
            ["Fair Appearance", "Ordinary Appearance", "Poor Appearance"]
        ),
        "n_quality_above": pl.col("quality_norm").is_in(
            ["Good Quality", "Fine Quality", "Premium Quality"]
        ),
        "n_quality_below": pl.col("quality_norm").is_in(
            ["Fair Quality", "Ordinary Quality", "Poor Quality"]
        ),
        "n_condition_below": pl.col("condition_norm").is_in(
            ["Fair Condition", "Ordinary Condition", "Poor Condition"]
        ),
        "n_holdovers": pl.col("condition_norm") == "Holdovers",
    }
    _unit_norm, _price_scale = normalize_unit_sales_expr("unit_sales")
    core_hub_keys = {f"{c}|{s}" for c, s in BALANCED_CORE_TERMINAL_HUBS}

    tm_weekly_years = []
    tm_geo_parts = []
    tm_total_daily_rows = 0
    tm_valid_daily_rows = 0

    for _yr_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir() and p.name.isdigit()):
        _yr_files = [
            f
            for f in sorted(_yr_dir.glob("terminal_*.parquet"))
            if f.stem.split("_")[-1] in terminal_slugs
        ]
        if not _yr_files:
            continue

        _yr_frames = []
        for _f in _yr_files:
            _d = pl.read_parquet(_f, columns=tm_cols).filter(
                pl.col("category") != "Ornamentals"
            )
            if _d.height > 0:
                _yr_frames.append(_d)
        if not _yr_frames:
            continue

        _yr_df = pl.concat(_yr_frames, how="vertical")
        tm_total_daily_rows += _yr_df.height

        _yr_norm = (
            _yr_df.with_columns(
                pl.col("report_date")
                .str.strptime(pl.Date, "%m/%d/%Y", strict=False)
                .alias("report_date"),
                pl.col("market_location_city")
                .fill_null("")
                .str.strip_chars()
                .alias("hub_city"),
                pl.col("market_location_state")
                .fill_null("")
                .str.strip_chars()
                .str.to_uppercase()
                .alias("hub_state_abbr"),
                pl.col("origin").fill_null("").str.strip_chars().alias("origin_raw"),
                pl.col("district")
                .fill_null("")
                .str.strip_chars()
                .alias("district_raw"),
                pl.lit("").alias("import_export_raw"),
                normalize_token_expr("category", "crop_group"),
                normalize_token_expr("commodity", "commodity"),
                normalize_token_expr("variety", "variety"),
                normalize_token_expr("package", "package"),
                _unit_norm,
                _price_scale,
                normalize_grade_expr("grade"),
                normalize_token_expr("item_size", "item_size"),
                normalize_organic_expr("organic"),
                normalize_token_expr("environment", "environment_norm"),
                normalize_token_expr("storage", "storage"),
                normalize_token_expr("repack", "repack"),
                normalize_token_expr("appearance", "appearance_norm"),
                normalize_token_expr("quality", "quality_norm"),
                normalize_token_expr("condition", "condition_norm"),
            )
            .filter(pl.col("report_date").is_not_null())
        )
        _yr_norm = attach_parsed_prices(_yr_norm).filter(pl.col("has_valid_price"))
        tm_valid_daily_rows += _yr_norm.height

        _yr_triples = (
            _yr_norm.select(["origin_raw", "district_raw", "import_export_raw"])
            .unique()
            .iter_rows()
        )
        _yr_geo_lkp = build_origin_geo_lookup(list(_yr_triples))

        _yr_norm = (
            _yr_norm.join(
                _yr_geo_lkp,
                on=["origin_raw", "district_raw", "import_export_raw"],
                how="left",
            )
            .with_columns(
                pl.col("hub_state_abbr")
                .replace_strict(STATE_ABBR_TO_FIPS, default=None)
                .alias("hub_state_fips"),
                pl.concat_str(
                    [pl.col("hub_city"), pl.col("hub_state_abbr")], separator="|"
                )
                .is_in(core_hub_keys)
                .alias("is_balanced_core_hub"),
                pl.col("report_date").dt.iso_year().cast(pl.Int32).alias("iso_year"),
                pl.col("report_date").dt.week().cast(pl.Int32).alias("iso_week"),
                pl.col("price_mid").log().alias("log_price"),
                pl.concat_str(
                    [
                        pl.col("commodity"),
                        pl.col("variety"),
                        pl.col("package"),
                        pl.col("unit_sales_norm"),
                        pl.col("grade_norm"),
                        pl.col("item_size"),
                        pl.col("organic_norm"),
                        pl.col("environment_norm"),
                        pl.col("storage"),
                        pl.col("repack"),
                    ],
                    separator="|",
                ).alias("sku_key"),
            )
        )

        tm_geo_parts.append(
            _yr_norm.group_by(
                [
                    "origin_raw",
                    "origin_geo_type",
                    "state_fips",
                    "state_fips_list",
                    "origin_country",
                    "is_import",
                ]
            )
            .len()
            .rename({"len": "n_rows"})
        )

        _wk = (
            _yr_norm.group_by(
                [
                    "iso_year",
                    "iso_week",
                    "hub_city",
                    "hub_state_abbr",
                    "hub_state_fips",
                    "is_balanced_core_hub",
                    "origin_raw",
                    "origin_geo_type",
                    "state_fips",
                    "state_fips_list",
                    "origin_country",
                    "is_import",
                    "crop_group",
                    "commodity",
                    "variety",
                    "package",
                    "unit_sales_norm",
                    "grade_norm",
                    "item_size",
                    "organic_norm",
                    "environment_norm",
                    "storage",
                    "repack",
                    "sku_key",
                ]
            )
            .agg(
                pl.col("report_date").min().alias("week_min_date"),
                pl.col("report_date").max().alias("week_max_date"),
                pl.len().cast(pl.Int32).alias("n_quotes"),
                pl.col("report_date").n_unique().cast(pl.Int32).alias("n_days"),
                pl.col("log_price").sum().alias("sum_log_price"),
                pl.col("price_mid").sum().alias("sum_price_mid"),
                pl.col("price_mid").median().alias("median_price"),
                (pl.col("price_basis") == "mostly_mid")
                .sum()
                .cast(pl.Int32)
                .alias("n_mostly_mid"),
                *[
                    _flag.sum().cast(pl.Int32).alias(_name)
                    for _name, _flag in tm_descriptor_counts.items()
                ],
            )
        )
        tm_weekly_years.append(_wk)

    # Combine across year boundaries (ISO weeks 1 and 52/53 can span Dec 31 / Jan 1)
    _tm_key = [
        "iso_year",
        "iso_week",
        "hub_city",
        "hub_state_abbr",
        "hub_state_fips",
        "is_balanced_core_hub",
        "origin_raw",
        "origin_geo_type",
        "state_fips",
        "state_fips_list",
        "origin_country",
        "is_import",
        "crop_group",
        "commodity",
        "variety",
        "package",
        "unit_sales_norm",
        "grade_norm",
        "item_size",
        "organic_norm",
        "environment_norm",
        "storage",
        "repack",
        "sku_key",
    ]
    tm_out = (
        pl.concat(tm_weekly_years, how="vertical")
        .group_by(_tm_key)
        .agg(
            pl.col("week_min_date").min().alias("week_min_date"),
            pl.col("week_max_date").max().alias("week_max_date"),
            pl.col("n_quotes").sum().alias("n_quotes"),
            pl.col("n_days").sum().alias("n_days"),
            pl.col("sum_log_price").sum().alias("sum_log_price"),
            pl.col("sum_price_mid").sum().alias("sum_price_mid"),
            pl.col("median_price").mean().alias("median_price"),
            pl.col("n_mostly_mid").sum().alias("n_mostly_mid"),
            *[pl.col(_name).sum().alias(_name) for _name in tm_descriptor_counts],
        )
        .with_columns(
            (pl.col("sum_log_price") / pl.col("n_quotes")).alias("mean_log_price"),
            (pl.col("sum_log_price") / pl.col("n_quotes"))
            .exp()
            .alias("geom_mean_price"),
            (pl.col("sum_price_mid") / pl.col("n_quotes")).alias("mean_price"),
            pl.col("week_min_date").dt.year().cast(pl.Int32).alias("year"),
            pl.col("week_min_date").dt.month().cast(pl.Int32).alias("month"),
        )
        .drop(["sum_log_price", "sum_price_mid"])
        .sort(["iso_year", "iso_week", "hub_city", "commodity", "origin_raw", "sku_key"])
    )
    assert_unique_key(
        tm_out,
        ["iso_year", "iso_week", "hub_city", "hub_state_abbr", "origin_raw", "crop_group", "sku_key"],
        "ams_terminal_market_sku_weekly",
    )
    assert_geo_columns(tm_out, ["state_fips"], allow_null=["state_fips"])
    for _name in tm_descriptor_counts:
        if tm_out.filter(pl.col(_name) > pl.col("n_quotes")).height > 0:
            raise ValueError(f"{_name} exceeds n_quotes in ams_terminal_market_sku_weekly.")
    write_parquet_atomic(tm_out, outputs["terminal_weekly"])

    tm_geo_audit = (
        pl.concat(tm_geo_parts, how="vertical")
        .group_by(
            [
                "origin_raw",
                "origin_geo_type",
                "state_fips",
                "state_fips_list",
                "origin_country",
                "is_import",
            ]
        )
        .agg(pl.col("n_rows").sum())
        .with_columns(
            pl.lit("terminal_market").alias("ams_source"),
            pl.lit("").alias("district_raw"),
            pl.lit("").alias("import_export_raw"),
        )
    )
    tm_summary = {
        "raw_daily_food_rows": tm_total_daily_rows,
        "valid_daily_food_rows": tm_valid_daily_rows,
        "weekly_sku_rows": tm_out.height,
        "core_hub_weekly_share": round(
            float(tm_out["is_balanced_core_hub"].mean()), 4
        ),
        "min_date": str(tm_out["week_min_date"].min()),
        "max_date": str(tm_out["week_max_date"].max()),
        "commodities": tm_out["commodity"].n_unique(),
        "skus": tm_out["sku_key"].n_unique(),
        "descriptor_quote_counts": {
            _name: int(tm_out[_name].sum()) for _name in tm_descriptor_counts
        },
        "geo_type_counts": {
            r["origin_geo_type"]: int(r["n_rows"])
            for r in tm_geo_audit.group_by("origin_geo_type")
            .agg(pl.col("n_rows").sum())
            .iter_rows(named=True)
        },
    }
    print(
        f"[terminal_market] Compressed {tm_valid_daily_rows:,} valid daily rows -> "
        f"{tm_out.height:,} unique weekly SKU rows "
        f"({tm_summary['min_date']}..{tm_summary['max_date']})"
    )

    return tm_geo_audit, tm_summary


@app.cell
def _(
    assert_geo_columns,
    assert_unique_key,
    build_origin_geo_lookup,
    movement_slugs,
    normalize_organic_expr,
    normalize_token_expr,
    outputs,
    pl,
    raw_dir,
    write_parquet_atomic,
):
    # --- 3. Movement Daily & Monthly Physical Volume Panel (2004-2026) ---
    # Combines Truck/Air/Boat (1 lb units) + National Rail (total_weight * 10,000 lbs)
    # while excluding Ornamental (*_FV280) stem-count reports.
    mv_frames = []
    n_ornamental_files = 0
    n_rail_files = 0
    n_tab_files = 0

    for _f in sorted(raw_dir.glob("*/movement_*.parquet")):
        _slug = _f.stem.split("_")[-1]
        if _slug not in movement_slugs:
            continue
        _schema = set(pl.read_parquet_schema(_f).names())
        if "1 lb units" in _schema:
            n_tab_files += 1
            _d = pl.read_parquet(
                _f,
                columns=[
                    "report_date",
                    "slug_id",
                    "trans_Mode",
                    "commodity",
                    "district",
                    "origin",
                    "variety",
                    "organic",
                    "environment",
                    "import/Export",
                    "season",
                    "package_count",
                    "1 lb units",
                ],
            ).select(
                pl.col("report_date")
                .str.strptime(pl.Date, "%m/%d/%Y", strict=False)
                .alias("report_date"),
                pl.col("slug_id").cast(pl.String).str.strip_chars().alias("slug_id"),
                pl.lit("truck_air_boat").alias("movement_source"),
                normalize_token_expr("trans_Mode", "trans_mode"),
                normalize_token_expr("commodity", "commodity"),
                normalize_token_expr("variety", "variety"),
                pl.col("origin").fill_null("").str.strip_chars().alias("origin_raw"),
                pl.col("district")
                .fill_null("")
                .str.strip_chars()
                .alias("district_raw"),
                pl.col("import/Export")
                .fill_null("")
                .str.strip_chars()
                .alias("import_export_raw"),
                normalize_organic_expr("organic"),
                normalize_token_expr("environment", "environment_norm"),
                normalize_token_expr("season", "season"),
                pl.col("1 lb units").cast(pl.Float64, strict=False).alias("pounds"),
                pl.col("package_count")
                .cast(pl.Float64, strict=False)
                .alias("package_or_car_count"),
            )
            mv_frames.append(_d)
        elif "total_weight" in _schema and "car_van_count" in _schema:
            n_rail_files += 1
            # Rail report `total_weight` is reported in 10,000-lb units.
            _d = pl.read_parquet(
                _f,
                columns=[
                    "report_date",
                    "slug_id",
                    "trans_mode",
                    "commodity",
                    "district",
                    "origin",
                    "var",
                    "season",
                    "car_van_count",
                    "total_weight",
                ],
            ).select(
                pl.col("report_date")
                .str.strptime(pl.Date, "%m/%d/%Y", strict=False)
                .alias("report_date"),
                pl.col("slug_id").cast(pl.String).str.strip_chars().alias("slug_id"),
                pl.lit("national_rail").alias("movement_source"),
                normalize_token_expr("trans_mode", "trans_mode"),
                normalize_token_expr("commodity", "commodity"),
                normalize_token_expr("var", "variety"),
                pl.col("origin").fill_null("").str.strip_chars().alias("origin_raw"),
                pl.col("district")
                .fill_null("")
                .str.strip_chars()
                .alias("district_raw"),
                pl.lit("D (domestic)").alias("import_export_raw"),
                pl.lit("N/A").alias("organic_norm"),
                pl.lit("N/A").alias("environment_norm"),
                normalize_token_expr("season", "season"),
                (
                    pl.col("total_weight").cast(pl.Float64, strict=False)
                    * pl.lit(10000.0)
                ).alias("pounds"),
                pl.col("car_van_count")
                .cast(pl.Float64, strict=False)
                .alias("package_or_car_count"),
            )
            mv_frames.append(_d)
        else:
            n_ornamental_files += 1

    mv_all = (
        pl.concat(mv_frames, how="vertical")
        .filter(
            pl.col("report_date").is_not_null(),
            pl.col("pounds").is_not_null(),
            pl.col("pounds") > 0,
        )
        .with_columns(
            pl.col("report_date").dt.year().cast(pl.Int32).alias("year"),
            pl.col("report_date").dt.month().cast(pl.Int32).alias("month"),
            pl.col("report_date").dt.iso_year().cast(pl.Int32).alias("iso_year"),
            pl.col("report_date").dt.week().cast(pl.Int32).alias("iso_week"),
        )
    )

    _mv_triples = (
        mv_all.select(["origin_raw", "district_raw", "import_export_raw"])
        .unique()
        .iter_rows()
    )
    mv_geo_lkp = build_origin_geo_lookup(list(_mv_triples))

    mv_daily = (
        mv_all.join(
            mv_geo_lkp,
            on=["origin_raw", "district_raw", "import_export_raw"],
            how="left",
        )
        .with_columns(
            pl.col("import_export_raw")
            .str.to_uppercase()
            .str.starts_with("EXP")
            .alias("is_export")
        )
        .sort(["report_date", "commodity", "origin_raw", "district_raw", "trans_mode"])
    )
    assert_geo_columns(mv_daily, ["state_fips"], allow_null=["state_fips"])
    write_parquet_atomic(mv_daily, outputs["movement_daily"])

    mv_monthly = (
        mv_daily.group_by(
            [
                "year",
                "month",
                "commodity",
                "origin_geo_type",
                "state_fips",
                "state_fips_list",
                "origin_country",
                "is_import",
                "is_export",
                "organic_norm",
            ]
        )
        .agg(
            pl.col("pounds").sum().alias("pounds"),
            pl.len().cast(pl.Int32).alias("n_records"),
            pl.col("report_date").n_unique().cast(pl.Int32).alias("n_days"),
        )
        .sort(["year", "month", "commodity", "origin_country", "state_fips_list"])
    )
    assert_unique_key(
        mv_monthly,
        [
            "year",
            "month",
            "commodity",
            "origin_geo_type",
            "state_fips",
            "state_fips_list",
            "origin_country",
            "is_import",
            "is_export",
            "organic_norm",
        ],
        "ams_movement_origin_monthly",
    )
    assert_geo_columns(mv_monthly, ["state_fips"], allow_null=["state_fips"])
    write_parquet_atomic(mv_monthly, outputs["movement_monthly"])

    mv_geo_audit = (
        mv_daily.group_by(
            [
                "origin_raw",
                "district_raw",
                "import_export_raw",
                "origin_geo_type",
                "state_fips",
                "state_fips_list",
                "origin_country",
                "is_import",
            ]
        )
        .len()
        .rename({"len": "n_rows"})
        .with_columns(pl.lit("movement").alias("ams_source"))
    )
    mv_summary = {
        "truck_air_boat_files": n_tab_files,
        "rail_files": n_rail_files,
        "excluded_ornamental_files": n_ornamental_files,
        "daily_rows": mv_daily.height,
        "monthly_origin_rows": mv_monthly.height,
        "total_billion_lbs": round(float(mv_daily["pounds"].sum()) / 1e9, 3),
        "min_date": str(mv_daily["report_date"].min()),
        "max_date": str(mv_daily["report_date"].max()),
        "commodities": mv_daily["commodity"].n_unique(),
        "geo_type_counts": {
            r["origin_geo_type"]: int(r["len"])
            for r in mv_daily.group_by("origin_geo_type").len().iter_rows(named=True)
        },
    }
    print(
        f"[movement] Wrote {mv_daily.height:,} daily rows / "
        f"{mv_monthly.height:,} monthly rows "
        f"({mv_summary['total_billion_lbs']:.1f}B lbs, "
        f"{mv_summary['min_date']}..{mv_summary['max_date']})"
    )

    return mv_geo_audit, mv_summary


@app.cell
def _(
    CONTIGUOUS_RETAIL_REGIONS,
    assert_unique_key,
    normalize_organic_expr,
    normalize_token_expr,
    outputs,
    pl,
    raw_dir,
    write_parquet_atomic,
):
    # --- 4. FVWRETAIL Weekly Grocery Feature Activity (2007-2026) ---
    # Combines `retail_sc_{yr}_3324` (unique on SKU including environment + prior wk/yr)
    # with `retail_sc_region_{yr}_3324` (`price_Range`, `%_Marked_Local`) via safe
    # unambiguous join on (base_key, store_count, rounded_wtd_avg_price).
    retail_frames = []
    n_region_matched = 0
    n_total_retail = 0

    base_join_cols = [
        "report_begin_date_raw",
        "region",
        "community",
        "commodity",
        "variety",
        "size",
        "organic_norm",
        "store_count",
        "wtd_avg_price_round4",
    ]

    for _yr_dir in sorted(p for p in raw_dir.iterdir() if p.is_dir() and p.name.isdigit()):
        _p_det = _yr_dir / f"retail_sc_{_yr_dir.name}_3324.parquet"
        _p_reg = _yr_dir / f"retail_sc_region_{_yr_dir.name}_3324.parquet"
        if not _p_det.exists():
            continue

        _d1 = (
            pl.read_parquet(_p_det)
            .select(
                pl.col("report_begin_date")
                .fill_null("")
                .str.strip_chars()
                .alias("report_begin_date_raw"),
                pl.col("report_end_date")
                .fill_null("")
                .str.strip_chars()
                .alias("report_end_date_raw"),
                normalize_token_expr("region", "region"),
                normalize_token_expr("community", "community"),
                normalize_token_expr("commodity", "commodity"),
                normalize_token_expr("variety", "variety"),
                normalize_token_expr("size", "size"),
                normalize_organic_expr("organic"),
                normalize_token_expr("environment", "environment_norm"),
                pl.col("store_count").cast(pl.Int64, strict=False).alias("store_count"),
                pl.col("wtd_avg_price")
                .cast(pl.Float64, strict=False)
                .alias("wtd_avg_price"),
                pl.col("prior_WK_store_count")
                .cast(pl.Int64, strict=False)
                .alias("prior_wk_store_count"),
                pl.col("prior_WK_wtd_avg_price")
                .cast(pl.Float64, strict=False)
                .alias("prior_wk_wtd_avg_price"),
                pl.col("prior_YR_store_count")
                .cast(pl.Int64, strict=False)
                .alias("prior_yr_store_count"),
                pl.col("prior_YR_wtd_avg_price")
                .cast(pl.Float64, strict=False)
                .alias("prior_yr_wtd_avg_price"),
            )
            .with_columns(
                pl.col("wtd_avg_price").round(4).alias("wtd_avg_price_round4")
            )
        )

        if _p_reg.exists():
            _d2 = (
                pl.read_parquet(_p_reg)
                .with_columns(
                    pl.col("report_begin_date")
                    .fill_null("")
                    .str.strip_chars()
                    .alias("report_begin_date_raw"),
                    normalize_token_expr("region", "region"),
                    normalize_token_expr("community", "community"),
                    normalize_token_expr("commodity", "commodity"),
                    normalize_token_expr("variety", "variety"),
                    normalize_token_expr("size", "size"),
                    normalize_organic_expr("organic"),
                    pl.col("stores_with_Ads")
                    .cast(pl.Int64, strict=False)
                    .alias("store_count"),
                    pl.col("wtd_Avg_Price")
                    .cast(pl.Float64, strict=False)
                    .round(4)
                    .alias("wtd_avg_price_round4"),
                    pl.col("price_Range")
                    .fill_null("")
                    .str.strip_chars()
                    .alias("price_range"),
                    pl.col("%_Marked_Local")
                    .cast(pl.Float64, strict=False)
                    .alias("pct_marked_local"),
                )
                .group_by(base_join_cols)
                .agg(
                    pl.len().alias("_n_reg"),
                    pl.col("price_range").first().alias("price_range"),
                    pl.col("pct_marked_local").first().alias("pct_marked_local"),
                )
                .filter(pl.col("_n_reg") == 1)
                .drop("_n_reg")
            )
            _joined = _d1.join(_d2, on=base_join_cols, how="left")
        else:
            _joined = _d1.with_columns(
                pl.lit(None, dtype=pl.String).alias("price_range"),
                pl.lit(None, dtype=pl.Float64).alias("pct_marked_local"),
            )

        n_total_retail += _joined.height
        n_region_matched += int(_joined["price_range"].is_not_null().sum())
        retail_frames.append(_joined)

    retail_out = (
        pl.concat(retail_frames, how="vertical")
        .with_columns(
            pl.col("report_begin_date_raw")
            .str.strptime(pl.Date, "%m/%d/%Y", strict=False)
            .alias("report_begin_date"),
            pl.col("report_end_date_raw")
            .str.strptime(pl.Date, "%m/%d/%Y", strict=False)
            .alias("report_end_date"),
        )
        .filter(pl.col("report_begin_date").is_not_null())
        .with_columns(
            pl.col("report_begin_date").dt.year().cast(pl.Int32).alias("year"),
            pl.col("report_begin_date").dt.month().cast(pl.Int32).alias("month"),
            pl.col("report_begin_date")
            .dt.iso_year()
            .cast(pl.Int32)
            .alias("iso_year"),
            pl.col("report_begin_date").dt.week().cast(pl.Int32).alias("iso_week"),
            pl.col("region")
            .is_in(CONTIGUOUS_RETAIL_REGIONS)
            .alias("is_contiguous_region"),
            (pl.col("region") == "National").alias("is_national"),
            pl.concat_str(
                [
                    pl.col("community"),
                    pl.col("commodity"),
                    pl.col("variety"),
                    pl.col("size"),
                    pl.col("organic_norm"),
                    pl.col("environment_norm"),
                ],
                separator="|",
            ).alias("sku_key"),
            (
                pl.col("wtd_avg_price").is_not_null()
                & pl.col("wtd_avg_price").is_finite()
                & (pl.col("wtd_avg_price") > 0)
            ).alias("has_valid_price"),
        )
        .with_columns(
            pl.when(pl.col("has_valid_price"))
            .then(pl.col("wtd_avg_price").log())
            .otherwise(None)
            .alias("log_wtd_avg_price")
        )
        .select(
            [
                "report_begin_date",
                "report_end_date",
                "year",
                "month",
                "iso_year",
                "iso_week",
                "region",
                "is_contiguous_region",
                "is_national",
                "community",
                "commodity",
                "variety",
                "size",
                "organic_norm",
                "environment_norm",
                "sku_key",
                "store_count",
                "wtd_avg_price",
                "log_wtd_avg_price",
                "has_valid_price",
                "price_range",
                "pct_marked_local",
                "prior_wk_store_count",
                "prior_wk_wtd_avg_price",
                "prior_yr_store_count",
                "prior_yr_wtd_avg_price",
            ]
        )
        .unique(
            subset=["report_begin_date", "region", "sku_key"],
            keep="last",
        )
        .sort(["report_begin_date", "region", "sku_key"])
    )
    assert_unique_key(
        retail_out,
        ["report_begin_date", "region", "sku_key"],
        "ams_retail_specialty_crops_weekly",
    )
    write_parquet_atomic(retail_out, outputs["retail_weekly"])

    retail_summary = {
        "rows": retail_out.height,
        "valid_price_rows": int(retail_out["has_valid_price"].sum()),
        "region_section_match_rate": round(
            n_region_matched / max(1, n_total_retail), 5
        ),
        "min_date": str(retail_out["report_begin_date"].min()),
        "max_date": str(retail_out["report_begin_date"].max()),
        "commodities": retail_out["commodity"].n_unique(),
        "skus": retail_out["sku_key"].n_unique(),
        "regions": sorted(retail_out["region"].unique().to_list()),
    }
    print(
        f"[retail_sc] Wrote {retail_out.height:,} weekly SKU-region rows "
        f"(region-section match={100*retail_summary['region_section_match_rate']:.2f}%, "
        f"{retail_summary['min_date']}..{retail_summary['max_date']})"
    )

    return (retail_summary,)


@app.cell
def _(
    UTC,
    assert_geo_columns,
    datetime,
    mv_geo_audit,
    mv_summary,
    outputs,
    pl,
    retail_summary,
    sp_geo_audit,
    sp_summary,
    tm_geo_audit,
    tm_summary,
    write_json_atomic,
    write_parquet_atomic,
):
    # --- 5. Combined Origin-Geography Audit & Harmonization Summary ---
    geo_cols = [
        "ams_source",
        "origin_raw",
        "district_raw",
        "import_export_raw",
        "origin_geo_type",
        "state_fips",
        "state_fips_list",
        "origin_country",
        "is_import",
        "n_rows",
    ]
    geo_audit = (
        pl.concat(
            [
                sp_geo_audit.select(geo_cols),
                tm_geo_audit.select(geo_cols),
                mv_geo_audit.select(geo_cols),
            ],
            how="vertical",
        )
        .sort(["ams_source", "origin_geo_type", "n_rows"], descending=[False, False, True])
    )
    assert_geo_columns(geo_audit, ["state_fips"], allow_null=["state_fips"])
    write_parquet_atomic(geo_audit, outputs["geo_audit"])

    audit_payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "shipping_point": sp_summary,
        "terminal_market": tm_summary,
        "movement": mv_summary,
        "retail_specialty_crops": retail_summary,
    }
    write_json_atomic(audit_payload, outputs["audit_json"])

    unknown_rows = geo_audit.filter(pl.col("origin_geo_type") == "unknown")
    print(
        f"\n[audit] Wrote {outputs['geo_audit']} ({geo_audit.height} unique geo mappings; "
        f"{unknown_rows.height} unknown mappings totaling {int(unknown_rows['n_rows'].sum()):,} rows)"
    )


if __name__ == "__main__":
    app.run()
