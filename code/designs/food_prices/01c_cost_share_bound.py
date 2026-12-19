# Purpose: Build the predicted full-pass-through cost change by origin state and
# sector for the October 2, 2025 AEWR cut:
#   E = statutory cut x 0.6229 (offered-wage pass-through) x labor share of sales
#       x H-2A share of farm labor expense.
# Labor shares come from the 2022 Census of Agriculture by farm type (NAICS 1112
# vegetables and melons, NAICS 1113 fruit and tree nuts). The H-2A share has
# four variants: H-2A payroll over specialty-crop labor expense (main), H-2A
# payroll over all farm labor expense (low), the branch's worker-count
# intensity (alt), and one (cap: every hired worker repriced). The sales-weighted
# average of E is the price change under full pass-through of the wage savings:
# the largest price effect the cut can have. Added on 2026-12-18, after the
# price results were known.
# Inputs: data/raw/quickstats/qs.economics_*.txt.gz,
#         data/intermediate/h2a_disclosure_records.parquet,
#         data/processed/food_prices/state_oct25_shocks.parquet,
#         code/designs/food_prices/sources/crop_crosswalk.csv
# Outputs: data/processed/food_prices/cost_shares_state_sector.parquet,
#          data/processed/food_prices/crop_sector_map.parquet,
#          data/processed/food_prices/full_pass_through_bound.json

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import gzip
    import json

    import polars as pl

    from h2a.ams import STATE_ABBR_TO_FIPS
    from h2a.geography import assert_geo_columns
    from h2a.paths import CODE, INTERMEDIATE, PROCESSED, RAW

    return (
        CODE,
        INTERMEDIATE,
        PROCESSED,
        RAW,
        STATE_ABBR_TO_FIPS,
        assert_geo_columns,
        gzip,
        json,
        pl,
    )


@app.cell
def _(RAW, gzip, pl):
    # --- 1. 2022 Census of Agriculture: labor expense and sales by farm type ---
    qs_files = sorted((RAW / "quickstats").glob("qs.economics_*.txt.gz"))
    if not qs_files:
        raise FileNotFoundError("No qs.economics_*.txt.gz under data/raw/quickstats.")
    wanted = {
        "LABOR, HIRED - EXPENSE, MEASURED IN $": "hired",
        "LABOR, CONTRACT - EXPENSE, MEASURED IN $": "contract",
        "COMMODITY TOTALS - SALES, MEASURED IN $": "sales",
    }
    sectors = {
        "NAICS CLASSIFICATION: (1111)": "oilseed_grain",
        "NAICS CLASSIFICATION: (1112)": "vegetable",
        "NAICS CLASSIFICATION: (1113)": "fruit",
        "NAICS CLASSIFICATION: (1114)": "greenhouse",
        "NAICS CLASSIFICATION: (1119)": "other_crop",
    }
    census_rows = []
    total_rows = []
    with gzip.open(qs_files[-1], "rt") as fh:
        header = fh.readline().rstrip("\n").split("\t")
        ix = {name: i for i, name in enumerate(header)}
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if p[ix["YEAR"]] != "2022" or p[ix["SOURCE_DESC"]] != "CENSUS":
                continue
            if p[ix["AGG_LEVEL_DESC"]] not in ("STATE", "NATIONAL"):
                continue
            item = wanted.get(p[ix["SHORT_DESC"]])
            if item is None:
                continue
            raw_value = p[ix["VALUE"]].replace(",", "").strip()
            value = float(raw_value) if raw_value.replace(".", "", 1).isdigit() else None
            state = p[ix["STATE_FIPS_CODE"]] if p[ix["AGG_LEVEL_DESC"]] == "STATE" else "00"
            if p[ix["DOMAIN_DESC"]] == "NAICS CLASSIFICATION":
                sector = sectors.get(p[ix["DOMAINCAT_DESC"]])
                if sector is not None:
                    census_rows.append(
                        {"state_fips": state, "sector": sector, "item": item, "value": value}
                    )
            elif p[ix["DOMAIN_DESC"]] == "TOTAL" and item in ("hired", "contract"):
                total_rows.append({"state_fips": state, "item": item, "value": value})

    census = pl.DataFrame(census_rows).pivot(
        on="item", index=["state_fips", "sector"], values="value", aggregate_function="first"
    )
    farm_labor = (
        pl.DataFrame(total_rows)
        .group_by("state_fips")
        .agg(
            pl.col("value").sum().alias("farm_labor_expense"),
            pl.col("value").null_count().alias("n_suppressed"),
        )
    )
    print(
        f"[cost_shares] Census 2022 rows: {census.height} state-sectors, "
        f"{farm_labor.height} state totals (source {qs_files[-1].name})"
    )
    return census, farm_labor


@app.cell
def _(INTERMEDIATE, STATE_ABBR_TO_FIPS, pl):
    # --- 2. H-2A payroll by worksite state (same formula as the food-price branch) ---
    payroll = (
        pl.scan_parquet(INTERMEDIATE / "h2a_disclosure_records.parquet")
        .filter(
            pl.col("fiscal_year").is_in([2022, 2025]),
            pl.col("case_status").str.to_lowercase().str.contains("certif"),
        )
        .select(
            "fiscal_year",
            pl.col("worksite_state")
            .str.strip_chars()
            .str.to_uppercase()
            .replace_strict(STATE_ABBR_TO_FIPS, default=None)
            .alias("state_fips"),
            pl.col("nbr_workers_certified").cast(pl.Float64, strict=False).fill_null(0.0).alias("wk"),
            pl.col("wage_rate").cast(pl.Float64, strict=False).alias("w_rate"),
            pl.col("number_of_hours")
            .cast(pl.Float64, strict=False)
            .fill_null(40.0)
            .clip(20.0, 65.0)
            .alias("hrs_wk"),
            pl.col("period_begin_date").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False).alias("d0"),
            pl.col("period_end_date").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False).alias("d1"),
        )
        .filter(pl.col("wk") > 0, pl.col("state_fips").is_not_null())
        .with_columns(
            ((pl.col("d1") - pl.col("d0")).dt.total_days() / 7.0)
            .fill_null(20.0)
            .clip(2.0, 45.0)
            .alias("dur_wks"),
            pl.when(pl.col("w_rate").is_between(8.0, 35.0))
            .then(pl.col("w_rate"))
            .otherwise(15.0)
            .alias("hr_wage"),
        )
        .with_columns(
            (pl.col("wk") * pl.col("hrs_wk") * pl.col("dur_wks") * pl.col("hr_wage")).alias("est_payroll")
        )
        .group_by(["state_fips", "fiscal_year"])
        .agg(pl.col("est_payroll").sum())
        .collect()
        .pivot(on="fiscal_year", index="state_fips", values="est_payroll")
        .rename({"2022": "h2a_payroll_fy2022", "2025": "h2a_payroll_fy2025"})
    )
    print(
        f"[cost_shares] H-2A estimated payroll: FY2022 ${payroll['h2a_payroll_fy2022'].sum() / 1e9:.2f}B, "
        f"FY2025 ${payroll['h2a_payroll_fy2025'].sum() / 1e9:.2f}B"
    )
    return (payroll,)


@app.cell
def _(
    CODE,
    INTERMEDIATE,
    PROCESSED,
    assert_geo_columns,
    census,
    farm_labor,
    json,
    payroll,
    pl,
):
    # --- 3. Predicted full-pass-through cost change by state and sector ---
    pi_offered_wage = 0.6229  # policy_2025 offered-wage pass-through used by the branch
    labor_share_cap = 0.60
    min_sales = 5e6  # below this a state-sector uses the national labor share
    retail_farm_share = 0.30

    shocks = pl.read_parquet(
        PROCESSED / "food_prices" / "state_oct25_shocks.parquet",
        columns=["state_fips", "dlog_w_us_s1", "state_h2a_intensity_19_24"],
    )
    sector_shares = census.filter(pl.col("sector").is_in(["vegetable", "fruit"])).with_columns(
        ((pl.col("hired") + pl.col("contract")) / pl.col("sales")).alias("labor_share_raw")
    )
    national = sector_shares.filter(pl.col("state_fips") == "00").select(
        ["sector", pl.col("labor_share_raw").alias("labor_share_national")]
    )
    if national.height != 2 or national["labor_share_national"].null_count() > 0:
        raise ValueError("National vegetable and fruit labor shares are required.")

    # Labor expense on specialty-crop farm types (vegetables, fruit, greenhouse
    # and nursery, other crops including tobacco), where H-2A work concentrates.
    specialty_labor = (
        census.filter(pl.col("sector").is_in(["vegetable", "fruit", "greenhouse", "other_crop"]))
        .group_by("state_fips")
        .agg(
            (pl.col("hired").fill_null(0.0) + pl.col("contract").fill_null(0.0))
            .sum()
            .alias("specialty_labor_expense")
        )
    )
    state_h2a = (
        farm_labor.filter(pl.col("state_fips") != "00")
        .join(payroll, on="state_fips", how="left")
        .join(specialty_labor, on="state_fips", how="left")
        .with_columns(
            (pl.col("h2a_payroll_fy2022").fill_null(0.0) / pl.col("farm_labor_expense"))
            .clip(0.0, 1.0)
            .alias("h2a_share_payroll"),
            (pl.col("h2a_payroll_fy2022").fill_null(0.0) / pl.col("specialty_labor_expense"))
            .clip(0.0, 1.0)
            .alias("h2a_share_specialty"),
        )
    )

    out = (
        shocks.join(pl.DataFrame({"sector": ["vegetable", "fruit"]}), how="cross")
        .join(
            sector_shares.select(["state_fips", "sector", "hired", "contract", "sales", "labor_share_raw"]),
            on=["state_fips", "sector"],
            how="left",
        )
        .join(national, on="sector", how="left")
        .join(
            state_h2a.select(
                ["state_fips", "farm_labor_expense", "specialty_labor_expense", "h2a_payroll_fy2022", "h2a_payroll_fy2025", "h2a_share_payroll", "h2a_share_specialty"]
            ),
            on="state_fips",
            how="left",
        )
        .with_columns(
            pl.when(pl.col("labor_share_raw").is_not_null() & (pl.col("sales") >= min_sales))
            .then(pl.col("labor_share_raw").clip(0.0, labor_share_cap))
            .otherwise(pl.col("labor_share_national"))
            .alias("labor_share"),
            pl.when(pl.col("labor_share_raw").is_not_null() & (pl.col("sales") >= min_sales))
            .then(pl.lit("state_census_2022"))
            .otherwise(pl.lit("national_fallback"))
            .alias("labor_share_source"),
            pl.col("h2a_share_payroll").fill_null(0.0),
            pl.col("h2a_share_specialty").fill_null(0.0),
            pl.col("state_h2a_intensity_19_24").fill_null(0.0).alias("h2a_share_intensity"),
        )
        .with_columns(
            (pl.col("dlog_w_us_s1") * pi_offered_wage * pl.col("labor_share") * pl.col("h2a_share_specialty")).alias("E_main"),
            (pl.col("dlog_w_us_s1") * pi_offered_wage * pl.col("labor_share") * pl.col("h2a_share_payroll")).alias("E_low"),
            (pl.col("dlog_w_us_s1") * pi_offered_wage * pl.col("labor_share") * pl.col("h2a_share_intensity")).alias("E_alt"),
            (pl.col("dlog_w_us_s1") * pi_offered_wage * pl.col("labor_share")).alias("E_cap"),
        )
        .sort(["state_fips", "sector"])
    )
    if out.group_by(["state_fips", "sector"]).len().filter(pl.col("len") > 1).height:
        raise ValueError("cost_shares_state_sector is not unique by state_fips and sector.")
    for col in ["E_main", "E_low", "E_alt", "E_cap"]:
        if out[col].null_count() > 0 or (out[col] > 0).any():
            raise ValueError(f"{col} must be non-null and non-positive (the rule cut wages).")
    assert_geo_columns(out, ["state_fips"])

    fruit_crops = {
        "Apples", "Avocados", "Blackberries", "Blueberries", "Cherries", "Grapefruit",
        "Grapes", "Kiwifruit", "Lemons", "Nectarines", "Oranges", "Peaches", "Pears",
        "Plums", "Raspberries", "Strawberries", "Tangerines_Mandarins", "Bananas",
        "Limes", "Mangoes", "Papaya", "Pineapples", "Plantains",
    }
    xwalk = pl.read_csv(
        CODE / "designs" / "food_prices" / "sources" / "crop_crosswalk.csv", infer_schema_length=0
    )
    missing = fruit_crops - set(xwalk["canonical_crop"].to_list())
    if missing:
        raise ValueError(f"Fruit crops absent from the crosswalk: {sorted(missing)}")
    crop_sector = xwalk.select(
        "canonical_crop",
        "crop_class",
        pl.when(pl.col("canonical_crop").is_in(sorted(fruit_crops)))
        .then(pl.lit("fruit"))
        .otherwise(pl.lit("vegetable"))
        .alias("sector"),
    )

    out_dir = PROCESSED / "food_prices"
    out_dir.mkdir(parents=True, exist_ok=True)
    for frame, name in [(out, "cost_shares_state_sector"), (crop_sector, "crop_sector_map")]:
        tmp = out_dir / f"{name}.parquet.tmp"
        frame.write_parquet(tmp)
        tmp.replace(out_dir / f"{name}.parquet")

    # Sales-weighted aggregate: what full pass-through means for the average
    # U.S. vegetable or fruit farm-gate dollar, and the implied wage savings.
    have_sales = out.filter(pl.col("sales").is_not_null())
    total_sales = float(have_sales["sales"].sum())
    summary = {
        "pi_offered_wage": pi_offered_wage,
        "sales_covered_usd": total_sales,
        "labor_share_national": {r["sector"]: r["labor_share_national"] for r in national.iter_rows(named=True)},
        "aggregate_full_pass_through_pct": {
            v: 100.0 * float((have_sales["sales"] * have_sales[v]).sum()) / total_sales
            for v in ["E_main", "E_low", "E_alt", "E_cap"]
        },
        "h2a_payroll_fy2022_usd": float(payroll["h2a_payroll_fy2022"].sum()),
        "h2a_payroll_fy2025_usd": float(payroll["h2a_payroll_fy2025"].sum()),
        "annual_wage_savings_fy2025_usd": float(
            state_h2a.join(shocks, on="state_fips", how="inner")
            .select(
                (
                    pl.col("h2a_payroll_fy2025").fill_null(0.0)
                    * (1.0 - (pl.col("dlog_w_us_s1") * pi_offered_wage).exp())
                ).sum()
            )
            .item()
        ),
        "states_on_national_labor_share": int((out["labor_share_source"] == "national_fallback").sum()),
        # Sales-weighted H-2A labor cost as a share of the farm-gate dollar.
        "h2a_cost_share_of_sales": {
            "E_main": float((have_sales["sales"] * have_sales["labor_share"] * have_sales["h2a_share_specialty"]).sum()) / total_sales,
            "E_low": float((have_sales["sales"] * have_sales["labor_share"] * have_sales["h2a_share_payroll"]).sum()) / total_sales,
            "E_alt": float((have_sales["sales"] * have_sales["labor_share"] * have_sales["h2a_share_intensity"]).sum()) / total_sales,
            "E_cap": float((have_sales["sales"] * have_sales["labor_share"]).sum()) / total_sales,
        },
        # Assumed farm share of the retail price; the same 0.30 that
        # 01_build_panels.py uses to value farm output. Not measured.
        "retail_farm_share_assumed": retail_farm_share,
    }
    summary["aggregate_full_pass_through_retail_pct"] = {
        v: retail_farm_share * x for v, x in summary["aggregate_full_pass_through_pct"].items()
    }
    tmp_json = out_dir / "full_pass_through_bound.json.tmp"
    tmp_json.write_text(json.dumps(summary, indent=2, sort_keys=True))
    tmp_json.replace(out_dir / "full_pass_through_bound.json")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(
        out.sort("E_main")
        .select(["state_fips", "sector", "dlog_w_us_s1", "labor_share", "h2a_share_specialty", "h2a_share_payroll", "h2a_share_intensity", "E_main", "E_low", "E_alt", "E_cap"])
        .head(12)
    )


if __name__ == "__main__":
    app.run()
