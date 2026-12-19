# Purpose: Turn the origin-level predicted cost change into exposures for every
# price series. For a market cell (crop-month nationally, hub-crop-month,
# retail-region-crop-month) the exposure is the predicted full-pass-through
# farm-gate price change: the origin-share-weighted cost change, with imports at
# zero. `E_*_static` assumes the rule binds fully; `E_*` by event month k
# (k = 0 is October 2025, k = 13 November 2026) scales each origin by the share
# of its H-2A workers already on post-rule job orders. A coefficient of 1 on
# an exposure therefore means full pass-through at the farm gate.
# Post-inspection exploratory work; not a retained design.
# Inputs: data/processed/food_prices/{origin_shares_*,cost_shares_state_sector,
#         crop_sector_map,treated_share_state_k}.parquet,
#         data/processed/food_prices/panel_{fob,terminal}_*.parquet
# Outputs: data/intermediate/price_effects/exposure_{origin,crop,hub,region}_k.parquet,
#          data/intermediate/price_effects/exposure_{crop,hub,region}_month.parquet,
#          data/intermediate/price_effects/tier_factors.json

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import json

    import polars as pl

    from h2a.geography import assert_geo_columns
    from h2a.paths import INTERMEDIATE, PROCESSED

    return INTERMEDIATE, PROCESSED, assert_geo_columns, json, pl


@app.cell
def _(INTERMEDIATE, PROCESSED, assert_geo_columns, pl):
    px_dir = INTERMEDIATE / "price_effects"
    fp_dir = PROCESSED / "food_prices"
    variants = ["E_main", "E_low", "E_alt", "E_cap"]

    cost = pl.read_parquet(fp_dir / "cost_shares_state_sector.parquet").select(
        ["state_fips", "sector", *variants]
    )
    crop_sector = pl.read_parquet(fp_dir / "crop_sector_map.parquet").select(
        ["canonical_crop", "sector"]
    )
    treated = pl.read_parquet(fp_dir / "treated_share_state_k.parquet").select(
        ["state_fips", "k", "month", "treated_share", "national_share"]
    )
    k_months = treated.select(["k", "month", "national_share"]).unique().sort("k")

    def write_atomic(df, name):
        tmp = px_dir / f"{name}.parquet.tmp"
        df.write_parquet(tmp)
        tmp.replace(px_dir / f"{name}.parquet")

    # Origin level: state x sector x k.
    exposure_origin_k = (
        cost.join(k_months, how="cross")
        .join(
            treated.select(["state_fips", "k", "treated_share"]),
            on=["state_fips", "k"],
            how="left",
        )
        .with_columns(pl.col("treated_share").fill_null(pl.col("national_share")))
        .with_columns(
            *[pl.col(v).alias(f"{v}_static") for v in variants],
            *[(pl.col(v) * pl.col("treated_share")).alias(v) for v in variants],
        )
        .drop("national_share")
        .sort(["state_fips", "sector", "k"])
    )
    assert_geo_columns(exposure_origin_k, ["state_fips"])
    write_atomic(exposure_origin_k, "exposure_origin_k")

    def market_exposure(shares, dest_cols, label):
        """Share-weight origin exposures into market cells; imports contribute zero."""
        keys = [*dest_cols, "canonical_crop"]
        base = (
            shares.join(crop_sector, on="canonical_crop", how="inner")
            .join(cost, on=["state_fips", "sector"], how="left")
            .with_columns(
                *[
                    pl.when(pl.col("is_import")).then(0.0).otherwise(pl.col(v).fill_null(0.0)).alias(v)
                    for v in variants
                ]
            )
        )
        by_month = (
            base.group_by([*keys, "month"])
            .agg(
                pl.when(~pl.col("is_import")).then(pl.col("share")).otherwise(0.0).sum().alias("us_share"),
                *[(pl.col("share") * pl.col(v)).sum().alias(f"{v}_static") for v in variants],
            )
            .sort([*keys, "month"])
        )
        by_k = (
            base.join(k_months, on="month", how="inner")
            .join(
                treated.select(["state_fips", "k", "treated_share"]),
                on=["state_fips", "k"],
                how="left",
            )
            .with_columns(
                pl.when(pl.col("is_import"))
                .then(0.0)
                .otherwise(pl.col("treated_share").fill_null(pl.col("national_share")))
                .alias("ts")
            )
            .group_by([*keys, "k", "month"])
            .agg(
                *[(pl.col("share") * pl.col(v) * pl.col("ts")).sum().alias(v) for v in variants],
                *[(pl.col("share") * pl.col(v)).sum().alias(f"{v}_static") for v in variants],
            )
            .sort([*keys, "k"])
        )
        for frame, key in [(by_month, [*keys, "month"]), (by_k, [*keys, "k"])]:
            if frame.group_by(key).len().filter(pl.col("len") > 1).height:
                raise ValueError(f"{label} exposure is not unique on {key}.")
            for v in variants:
                col = v if v in frame.columns else f"{v}_static"
                if (frame[col] > 1e-12).any():
                    raise ValueError(f"{label} {col} has a positive exposure.")
        write_atomic(by_month, f"exposure_{label}_month")
        write_atomic(by_k, f"exposure_{label}_k")
        return by_month, by_k

    crop_month, _crop_k = market_exposure(
        pl.read_parquet(fp_dir / "origin_shares_crop_month.parquet"), [], "crop"
    )
    hub_month, _hub_k = market_exposure(
        pl.read_parquet(fp_dir / "origin_shares_hub_crop_month.parquet"), ["hub_city"], "hub"
    )
    region_month, _region_k = market_exposure(
        pl.read_parquet(fp_dir / "origin_shares_retail_region_crop_month.parquet"), ["region"], "region"
    )

    annual = crop_month.group_by("canonical_crop").agg(
        pl.col("us_share").mean(), (100 * pl.col("E_main_static")).mean().alias("E_main_pct")
    )
    print("[exposure] crops with the largest predicted full-pass-through price change (annual mean, %):")
    for r in annual.sort("E_main_pct").head(12).iter_rows(named=True):
        print(f"  {r['canonical_crop']:22s} {r['E_main_pct']:6.2f}  (US share {r['us_share']:.2f})")
    print(
        f"[exposure] cells: crop-month {crop_month.height}, hub-crop-month {hub_month.height}, "
        f"region-crop-month {region_month.height}; "
        f"SD of E_main_static (pct): crop {100 * crop_month['E_main_static'].std():.3f}, "
        f"hub {100 * hub_month['E_main_static'].std():.3f}, "
        f"region {100 * region_month['E_main_static'].std():.3f}"
    )
    return fp_dir, px_dir


@app.cell
def _(fp_dir, json, pl, px_dir):
    # Farm share of the wholesale price, measured on identical items: the first
    # nine fields of a terminal `sku_key` are the shipping-point `sku_key`.
    # Full dollar pass-through moves a downstream price by the farm share times
    # the farm-gate percent change.
    fob = (
        pl.scan_parquet(fp_dir / "panel_fob_sku_monthly.parquet")
        .filter(pl.col("year").is_between(2019, 2024))
        .group_by(["canonical_crop", "year", "month", "sku_key"])
        .agg(pl.col("mean_log_price").mean().alias("log_fob"))
        .collect()
    )
    term = (
        pl.scan_parquet(fp_dir / "panel_terminal_hub_sku_monthly.parquet")
        .filter(pl.col("year").is_between(2019, 2024))
        .with_columns(pl.col("sku_key").str.split("|").list.slice(0, 9).list.join("|").alias("sku_key"))
        .group_by(["canonical_crop", "year", "month", "sku_key"])
        .agg(pl.col("mean_log_price").mean().alias("log_terminal"))
        .collect()
    )
    matched = fob.join(term, on=["canonical_crop", "year", "month", "sku_key"], how="inner").with_columns(
        (pl.col("log_fob") - pl.col("log_terminal")).alias("gap")
    )
    by_crop = matched.group_by("canonical_crop").agg(pl.col("gap").median(), pl.len().alias("n"))
    farm_share_wholesale = float(by_crop.filter(pl.col("n") >= 30)["gap"].median())
    tier_factors = {
        "farm_gate": {"rho_full": 1.0, "basis": "definition"},
        "wholesale": {
            "rho_full": round(float(pl.Series([farm_share_wholesale]).exp()[0]), 4),
            "basis": "median across crops of the median shipping-point/terminal price ratio on identical items, 2019-2024",
            "matched_item_months": matched.height,
            "crops_with_30_matches": int((by_crop["n"] >= 30).sum()),
        },
        "retail": {
            "rho_full": 0.30,
            "basis": "assumed farm share of the retail price, the same 0.30 the food-price branch uses; not measured here",
        },
    }
    tmp = px_dir / "tier_factors.json.tmp"
    tmp.write_text(json.dumps(tier_factors, indent=2, sort_keys=True))
    tmp.replace(px_dir / "tier_factors.json")
    print(json.dumps(tier_factors, indent=2, sort_keys=True))


if __name__ == "__main__":
    app.run()
