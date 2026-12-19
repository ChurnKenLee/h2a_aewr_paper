# Purpose: Fail-closed validation, independent Python OLS spot-check reproduction,
# publication figures, LaTeX main elasticity table, integrated Markdown report,
# and SHA-256 provenance JSON for the standalone food-prices empirical branch.
# Inputs: data/processed/food_prices/*.parquet (including full_pass_through_bound.json
#         and treated_share_state_k.parquet), outputs/tables/food_prices/*.csv
# Outputs: outputs/figures/fig_food_prices_{elasticity_ladder,event_study,
#          h2a_heterogeneity_and_2025,simple_designs}.{pdf,png},
#          outputs/tables/table_food_prices_{simple,main}.tex,
#          outputs/reports/food_prices.md,
#          outputs/reports/food_prices_claude_handoff.md,
#          outputs/reports/food_prices_provenance.json

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import datetime as dt
    import hashlib
    import json
    import math
    import os

    os.environ.setdefault("POLARS_TEMP_DIR", "/tmp/polars-spill")
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/h2a-mpl-cache")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl

    from h2a.geography import assert_geo_columns
    from h2a.paths import FIGURES, INTERMEDIATE, OUTPUTS, PROCESSED, ROOT, TABLES

    REPORTS = OUTPUTS / "reports"

    return (
        FIGURES,
        INTERMEDIATE,
        OUTPUTS,
        PROCESSED,
        REPORTS,
        ROOT,
        TABLES,
        assert_geo_columns,
        dt,
        hashlib,
        json,
        math,
        np,
        pl,
        plt,
    )


@app.cell
def _(INTERMEDIATE, PROCESSED, TABLES, assert_geo_columns, hashlib, np, pl):
    # --- 1. Fail-Closed Structural & Independent Spot-Check Validation ---
    proc_dir = PROCESSED / "food_prices"
    tbl_dir = TABLES / "food_prices"
    checks = []

    def record_check(name, ok, detail=""):
        if not ok:
            raise AssertionError(f"food_prices validation FAILED [{name}]: {detail}")
        checks.append({"check": name, "status": "passed", "detail": str(detail)})

    def sha256_file(path):
        h = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    # 1A. Validate processed panels: non-empty, unique keys, string FIPS, bounded shares
    panel_specs = [
        ("state_oct25_shocks.parquet", ["state_fips"], ["state_fips"]),
        ("state_monthly_floors.parquet", ["state_fips", "year", "month"], ["state_fips"]),
        ("exposure_crop_month.parquet", ["canonical_crop", "month"], []),
        ("exposure_crop_ym.parquet", ["canonical_crop", "year", "month"], []),
        ("exposure_hub_crop_month.parquet", ["hub_city", "canonical_crop", "month"], []),
        ("exposure_retail_region_crop_month.parquet", ["region", "canonical_crop", "month"], []),
        ("exposure_bls_region_crop_month.parquet", ["area_or_group_code", "canonical_crop", "month"], []),
        ("crop_h2a_cost_shares.parquet", ["canonical_crop"], []),
        ("panel_fob_sku_monthly.parquet", ["year", "month", "canonical_crop", "district_raw", "origin_geo_type", "sku_key"], []),
        ("panel_terminal_hub_sku_monthly.parquet", ["year", "month", "hub_city", "canonical_crop", "sku_key"], []),
        ("panel_movement_crop_monthly.parquet", ["year", "month", "canonical_crop"], []),
        ("panel_movement_state_crop_monthly.parquet", ["year", "month", "state_fips", "canonical_crop"], ["state_fips"]),
        ("panel_retail_sku_region_monthly.parquet", ["year", "month", "region", "canonical_crop", "sku_key"], []),
        ("panel_bls_ppi_monthly.parquet", ["series_id", "year", "month"], []),
        ("panel_bls_ap_monthly.parquet", ["series_id", "year", "month"], []),
        ("panel_bls_cpi_monthly.parquet", ["series_id", "year", "month"], []),
    ]
    for _fname, _keys, _geo_cols in panel_specs:
        _p = proc_dir / _fname
        record_check(f"exists_{_fname}", _p.exists(), str(_p))
        _df = pl.read_parquet(_p)
        record_check(f"nonempty_{_fname}", _df.height > 0, f"rows={_df.height:,}")
        _dups = _df.group_by(_keys).len().filter(pl.col("len") > 1).height
        record_check(f"unique_{_fname}", _dups == 0, f"keys={_keys}, dups={_dups}")
        if _geo_cols:
            assert_geo_columns(_df, _geo_cols)
            record_check(f"geo_{_fname}", True, f"validated {_geo_cols}")

    _exp_ym = pl.read_parquet(proc_dir / "exposure_crop_ym.parquet")
    _max_cov = float(_exp_ym["covered_us_share"].max())
    record_check("exposure_crop_ym_share_le_1", _max_cov <= 1.0001, f"max_covered_us_share={_max_cov:.6f}")

    # 1B. Load & validate all 12 estimation CSV ledgers
    main_df = pl.read_csv(tbl_dir / "main_elasticities.csv")
    es_df = pl.read_csv(tbl_dir / "event_study_quarters.csv")
    mech_df = pl.read_csv(tbl_dir / "mechanisms_and_asymmetry.csv")
    mv_df = pl.read_csv(tbl_dir / "movement_quantities.csv")
    plac_df = pl.read_csv(tbl_dir / "placebo_october_tests.csv")
    het_df = pl.read_csv(tbl_dir / "cost_share_heterogeneity.csv")
    h2a_aud_df = pl.read_csv(tbl_dir / "high_h2a_audit.csv")
    h2a_es_df = pl.read_csv(tbl_dir / "high_h2a_event_study.csv")
    h2a_plac_df = pl.read_csv(tbl_dir / "high_h2a_placebos.csv")
    simple_est_df = pl.read_csv(tbl_dir / "simple_designs_estimates.csv")
    simple_es_df = pl.read_csv(tbl_dir / "simple_designs_event_studies.csv")
    simple_bin_df = pl.read_csv(tbl_dir / "simple_designs_binscatter.csv")

    for _lbl, _df, _keys in [
        ("main_elasticities", main_df, ["tier", "outcome", "column", "window", "sample", "dose", "weighted"]),
        ("event_study_quarters", es_df, ["tier", "outcome", "spec", "sample", "rel_qtr"]),
        ("mechanisms_and_asymmetry", mech_df, ["analysis", "tier", "outcome", "window", "subgroup", "period_window"]),
        ("movement_quantities", mv_df, ["level", "outcome", "column", "window", "sample"]),
        ("placebo_october_tests", plac_df, ["placebo_year", "tier", "outcome", "spec", "sample"]),
        ("cost_share_heterogeneity", het_df, ["tier", "spec", "window", "slice", "dose"]),
        ("high_h2a_audit", h2a_aud_df, ["tier", "check"]),
        ("high_h2a_event_study", h2a_es_df, ["tier", "rel_qtr"]),
        ("high_h2a_placebos", h2a_plac_df, ["tier", "placebo_year"]),
        ("simple_designs_estimates", simple_est_df, ["design_id"]),
        ("simple_designs_event_studies", simple_es_df, ["design_id", "period_code"]),
        ("simple_designs_binscatter", simple_bin_df, ["spec_id", "bin_idx"]),
    ]:
        record_check(f"ledger_nonempty_{_lbl}", _df.height > 0, f"rows={_df.height}")
        _d = _df.group_by(_keys).len().filter(pl.col("len") > 1).height
        record_check(f"ledger_unique_{_lbl}", _d == 0, f"dups={_d}")
        _bad_est = _df.filter(~pl.col("estimate").is_finite()).height
        record_check(f"ledger_finite_{_lbl}", _bad_est == 0, f"non_finite={_bad_est}")

    # Verify event studies have no collinear blowup and contain all 5 post quarters (+1..+5)
    _max_es_se = float(es_df["se"].max())
    record_check("event_study_no_collinear_se_blowup", _max_es_se < 10.0, f"max_se={_max_es_se:.4f}")
    _max_h2a_es_se = float(h2a_es_df["se"].max())
    record_check("high_h2a_event_study_no_collinear_se", _max_h2a_es_se < 10.0, f"max_se={_max_h2a_es_se:.4f}")
    _es_post_counts = (
        es_df.filter(pl.col("rel_qtr").is_between(1, 5))
        .group_by(["tier", "spec", "sample"])
        .len()
    )
    _min_post_q = int(_es_post_counts["len"].min())
    record_check("event_study_all_5_post_quarters_present", _min_post_q == 5, f"min_post_qtrs={_min_post_q}")
    _h2a_post_min = int(h2a_es_df.filter(pl.col("rel_qtr").is_between(1, 5)).group_by("tier").len()["len"].min())
    record_check("high_h2a_event_study_all_5_post_quarters", _h2a_post_min == 5, f"min_post_qtrs={_h2a_post_min}")

    # 1C. Independent pure-Python OLS spot-check reproduction (tolerance 1e-8)
    def spotcheck_twfe(df_sub, y_col, x_col, fe1_col, fe2_col):
        # Drop singletons iteratively to mirror fixest
        _cur = df_sub.select([y_col, x_col, fe1_col, fe2_col]).drop_nulls()
        while True:
            _n0 = _cur.height
            _g1 = _cur.group_by(fe1_col).len().filter(pl.col("len") > 1).select(fe1_col)
            _cur = _cur.join(_g1, on=fe1_col, how="semi")
            _g2 = _cur.group_by(fe2_col).len().filter(pl.col("len") > 1).select(fe2_col)
            _cur = _cur.join(_g2, on=fe2_col, how="semi")
            if _cur.height == _n0:
                break
        _y = _cur[y_col].to_numpy().astype(float)
        _x = _cur[x_col].to_numpy().astype(float)
        _f1 = _cur[fe1_col].to_list()
        _f2 = _cur[fe2_col].to_list()
        _u1 = {k: i for i, k in enumerate(sorted(set(_f1)))}
        _u2 = {k: i for i, k in enumerate(sorted(set(_f2)))}
        _i1 = np.array([_u1[k] for k in _f1])
        _i2 = np.array([_u2[k] for k in _f2])
        _n1, _n2 = len(_u1), len(_u2)
        # Alternating projections (Frisch-Waugh-Lovell) to machine precision
        for _ in range(300):
            _m1y = np.bincount(_i1, weights=_y, minlength=_n1) / np.bincount(_i1, minlength=_n1)
            _m1x = np.bincount(_i1, weights=_x, minlength=_n1) / np.bincount(_i1, minlength=_n1)
            _y = _y - _m1y[_i1]
            _x = _x - _m1x[_i1]
            _m2y = np.bincount(_i2, weights=_y, minlength=_n2) / np.bincount(_i2, minlength=_n2)
            _m2x = np.bincount(_i2, weights=_x, minlength=_n2) / np.bincount(_i2, minlength=_n2)
            _y = _y - _m2y[_i2]
            _x = _x - _m2x[_i2]
        return float(np.dot(_x, _y) / np.dot(_x, _x)), _cur.height

    # Spot-check 1: BLS PPI hand_plus_placebo 2022-2026 Col 1
    _ppi_sub = (
        pl.read_parquet(proc_dir / "panel_bls_ppi_monthly.parquet")
        .with_columns(
            (pl.col("year") * 100 + pl.col("month")).alias("ym"),
            (pl.col("series_id") + "_" + pl.col("month").cast(pl.String)).alias("sm"),
        )
        .filter(
            pl.col("year") >= 2022,
            pl.col("ym") <= 202611,
            pl.col("crop_class").is_in(["hand_harvested", "import_placebo"]),
        )
        .with_columns(
            (pl.when(pl.col("ym") >= 202510).then(1.0).otherwise(0.0) * pl.col("dlog_w_us_s1")).alias("treat_nat")
        )
    )
    _b_ppi, _n_ppi = spotcheck_twfe(_ppi_sub, "log_price", "treat_nat", "sm", "ym")
    _r_ppi = main_df.filter(
        pl.col("tier") == "bls_ppi",
        pl.col("column") == "col1_national",
        pl.col("window") == "2022_2026",
        pl.col("sample") == "hand_plus_placebo",
        pl.col("dose") == "us_skill1_eff",
    ).row(0, named=True)
    _diff_ppi = abs(_b_ppi - float(_r_ppi["estimate"]))
    record_check("spotcheck_bls_ppi_col1", _diff_ppi < 1e-8 and _n_ppi == int(_r_ppi["n_obs"]), f"diff={_diff_ppi:.3e}, n={_n_ppi}")

    # Spot-check 2: Movement balanced domestic_share hand_plus_placebo 2022-2026 Col 1
    _mv_sub = (
        pl.read_parquet(proc_dir / "panel_movement_crop_monthly.parquet")
        .with_columns(
            (pl.col("year") * 100 + pl.col("month")).alias("ym"),
            (pl.col("canonical_crop") + "_" + pl.col("month").cast(pl.String)).alias("cm"),
        )
        .filter(
            pl.col("is_balanced_movement_reporter"),
            pl.col("year") >= 2022,
            pl.col("ym") <= 202611,
            pl.col("crop_class").is_in(["hand_harvested", "import_placebo"]),
        )
        .with_columns(
            (pl.when(pl.col("ym") >= 202510).then(1.0).otherwise(0.0) * pl.col("dlog_w_us_s1")).alias("treat_nat")
        )
    )
    _b_mv, _n_mv = spotcheck_twfe(_mv_sub, "domestic_share", "treat_nat", "cm", "ym")
    _r_mv = mv_df.filter(
        pl.col("level") == "national_crop_month",
        pl.col("outcome") == "domestic_share",
        pl.col("column") == "col1_national",
        pl.col("window") == "2022_2026",
        pl.col("sample") == "hand_plus_placebo",
    ).row(0, named=True)
    _diff_mv = abs(_b_mv - float(_r_mv["estimate"]))
    record_check("spotcheck_movement_dom_share_col1", _diff_mv < 1e-8 and _n_mv == int(_r_mv["n_obs"]), f"diff={_diff_mv:.3e}, n={_n_mv}")

    # Spot-check 3: 3-way FE FWL-OLS on S5 BLS CPI-U 23-MSA DDD (NonWest vs West x Produce)
    def spotcheck_3fe(df_sub, y_col, x_col, fe_cols):
        _cur = df_sub.select([y_col, x_col, *fe_cols]).drop_nulls()
        while True:
            _n0 = _cur.height
            for _fc in fe_cols:
                _g = _cur.group_by(_fc).len().filter(pl.col("len") > 1).select(_fc)
                _cur = _cur.join(_g, on=_fc, how="semi")
            if _cur.height == _n0:
                break
        _y = _cur[y_col].to_numpy().astype(float)
        _x = _cur[x_col].to_numpy().astype(float)
        _idx_list = []
        _cnt_list = []
        for _fc in fe_cols:
            _vals = _cur[_fc].to_list()
            _u = {k: i for i, k in enumerate(sorted(set(_vals)))}
            _idx = np.array([_u[k] for k in _vals])
            _idx_list.append(_idx)
            _cnt_list.append(np.bincount(_idx, minlength=len(_u)))
        for _ in range(400):
            for _idx, _cnt in zip(_idx_list, _cnt_list):
                _n_g = len(_cnt)
                _y = _y - (np.bincount(_idx, weights=_y, minlength=_n_g) / _cnt)[_idx]
                _x = _x - (np.bincount(_idx, weights=_x, minlength=_n_g) / _cnt)[_idx]
        return float(np.dot(_x, _y) / np.dot(_x, _x)), _cur.height

    _s5_sub = (
        pl.read_parquet(INTERMEDIATE / "bls_cpi_food_prices.parquet")
        .filter(
            pl.col("year") >= 2022,
            ~pl.col("is_annual_avg"),
            pl.col("area_or_group_code").str.starts_with("S"),
            pl.col("item_code").is_in(["SAF113", "SAF111", "SAF112", "SEFJ", "SAF114", "SAF115"]),
            pl.col("value").is_not_null(),
            pl.col("value") > 0,
        )
        .with_columns((pl.col("year") * 100 + pl.col("month")).alias("ym"))
        .filter(pl.col("ym") <= 202611)
        .with_columns(
            pl.col("value").log().alias("log_p"),
            (
                pl.when(pl.col("ym") >= 202510).then(1.0).otherwise(0.0)
                * pl.when(~pl.col("area_or_group_code").str.starts_with("S4")).then(1.0).otherwise(0.0)
                * pl.when(pl.col("item_code") == "SAF113").then(1.0).otherwise(0.0)
            ).alias("treat_bin"),
            (pl.col("series_id") + "_" + pl.col("month").cast(pl.String)).alias("sm"),
            (pl.col("item_code") + "_" + pl.col("ym").cast(pl.String)).alias("iym"),
            (pl.col("area_or_group_code") + "_" + pl.col("ym").cast(pl.String)).alias("aym"),
        )
    )
    _b_s5, _n_s5 = spotcheck_3fe(_s5_sub, "log_p", "treat_bin", ["sm", "iym", "aym"])
    _r_s5 = simple_est_df.filter(pl.col("design_id") == "S5_bls_23msa_nonwest_22_26").row(0, named=True)
    _diff_s5 = abs(_b_s5 - float(_r_s5["estimate"]))
    record_check("spotcheck_s5_bls_23msa_ddd", _diff_s5 < 1e-8 and _n_s5 == int(_r_s5["n_obs"]), f"diff={_diff_s5:.3e}, n={_n_s5}")

    print(f"[03] All {len(checks)} fail-closed validation checks PASSED.")
    return (
        checks,
        es_df,
        h2a_aud_df,
        h2a_es_df,
        h2a_plac_df,
        het_df,
        main_df,
        mech_df,
        mv_df,
        plac_df,
        proc_dir,
        sha256_file,
        simple_bin_df,
        simple_es_df,
        simple_est_df,
        tbl_dir,
    )


@app.cell
def _(
    FIGURES,
    INTERMEDIATE,
    es_df,
    h2a_es_df,
    h2a_plac_df,
    het_df,
    main_df,
    np,
    pl,
    plac_df,
    plt,
    simple_bin_df,
    simple_es_df,
    simple_est_df,
):
    # --- 2. Publication Figures (PDF + PNG, 300 DPI) ---
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
        }
    )

    def get_main_row(tier, col, window="2022_2026", sample="hand_plus_placebo", dose="us_skill1_eff", weighted=None):
        _q = main_df.filter(
            pl.col("tier") == tier,
            pl.col("column") == col,
            pl.col("window") == window,
            pl.col("sample") == sample,
            pl.col("dose") == dose,
        )
        if weighted is not None:
            _q = _q.filter(pl.col("weighted") == weighted)
        return _q.row(0, named=True)

    # Figure 1: Supply-Chain Elasticity Ladder + Subnational Placebo Permutation
    fig1, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 5.4), gridspec_kw={"width_ratios": [1.45, 1.0]})

    ladder_specs = [
        ("Farm: AMS FOB (Col 1 Nat.)", "ams_fob", "col1_national", True, "#4c78a8"),
        ("Farm: AMS FOB Origin (Col 3 US-only)", "ams_fob_origin_state", "col3_origin_state_us_only", True, "#4c78a8"),
        ("Farm: BLS PPI Produce (Col 1)", "bls_ppi", "col1_national", False, "#4c78a8"),
        ("Wholesale: Terminal (Col 1 Nat.)", "ams_terminal", "col1_national", True, "#f58518"),
        ("Wholesale: Terminal 10 Hubs (Col 3)", "ams_terminal", "col3_subnational_sourcing", True, "#d95f02"),
        ("Wholesale: Terminal 10 Hubs (Col 3+US)", "ams_terminal", "col3_subnational_us_ctrl", True, "#d95f02"),
        ("Retail: FVWRETAIL (Col 2 Seasonal)", "ams_retail_price", "col2_within_crop_seasonal", True, "#54a24b"),
        ("Retail: FVWRETAIL 5 Reg. (Col 3)", "ams_retail_price_reg", "col3_subnational_sourcing", True, "#2ca02c"),
        ("Retail: FVWRETAIL 5 Reg. (Col 3+US)", "ams_retail_price_reg", "col3_subnational_us_ctrl", True, "#2ca02c"),
        ("Retail: BLS Avg. Price (Col 1)", "bls_ap_nat", "col1_national", False, "#72b7b2"),
        ("Retail: BLS CPI-U Produce (Col 1)", "bls_cpi_nat", "col1_national", False, "#72b7b2"),
    ]
    _y_pos = np.arange(len(ladder_specs))[::-1]
    ax1.axvspan(0.02, 0.22, color="#e8f1f8", alpha=0.65, label="Theoretical cost-share bound (0.02-0.22)")
    ax1.axvline(0.0, color="black", linewidth=1.0, linestyle="-")
    for _idx, (_lbl, _tier, _col, _wt, _clr) in enumerate(ladder_specs):
        _r = get_main_row(_tier, _col, "2022_2026", "hand_plus_placebo", "us_skill1_eff", _wt)
        _y = _y_pos[_idx]
        _est, _lo, _hi = float(_r["estimate"]), float(_r["ci95_lo"]), float(_r["ci95_hi"])
        _is_flag = _col.startswith("col3_subnational")
        ax1.errorbar(
            _est,
            _y,
            xerr=[[_est - _lo], [_hi - _est]],
            fmt="D" if _is_flag else "o",
            color=_clr,
            markersize=6.5 if _is_flag else 5.5,
            capsize=3.5,
            linewidth=1.8 if _is_flag else 1.3,
        )
        ax1.text(_hi + 0.03, _y, f"{_est:+.2f}", va="center", ha="left", fontsize=8.0, color="#222222")

    ax1.set_yticks(_y_pos)
    ax1.set_yticklabels([s[0] for s in ladder_specs], fontsize=8.8)
    ax1.set_xlim(-1.15, 1.15)
    ax1.set_ylim(-1.15, len(ladder_specs) - 0.35)
    ax1.set_xlabel("Price Elasticity w.r.t. Statutory Effective AEWR ($\\partial \\ln P / \\partial \\ln W^{\\mathrm{eff}}$)")
    ax1.set_title("A. Oct. 2, 2025 AEWR Cut Across Supply-Chain Tiers\n(50 Hand-Harvested + Import Crops, 2022-2026)")
    ax1.legend(loc="lower left", fontsize=8.0, frameon=True)

    # Panel B: 2016-2023 Placebo Permutation vs Oct 2025 IFR for Col 3 Subnational
    _p_tm = plac_df.filter(
        pl.col("tier") == "ams_terminal",
        pl.col("spec") == "col3_subnational",
        pl.col("sample") == "hand_plus_placebo",
    ).sort("placebo_year")
    _p_rt = plac_df.filter(
        pl.col("tier") == "ams_retail_price_reg",
        pl.col("spec") == "col3_subnational",
        pl.col("sample") == "hand_plus_placebo",
    ).sort("placebo_year")
    _act_tm = get_main_row("ams_terminal", "col3_subnational_sourcing", "2022_2026", "hand_plus_placebo", "us_skill1_eff", True)
    _act_rt = get_main_row("ams_retail_price_reg", "col3_subnational_sourcing", "2022_2026", "hand_plus_placebo", "us_skill1_eff", True)

    _yrs = list(_p_tm["placebo_year"].to_list()) + [2025]
    _x_idx = np.arange(len(_yrs))
    _tm_vals = list(_p_tm["estimate"].to_list()) + [float(_act_tm["estimate"])]
    _tm_ses = list(_p_tm["se"].to_list()) + [float(_act_tm["se"])]
    _rt_vals = list(_p_rt["estimate"].to_list()) + [float(_act_rt["estimate"])]
    _rt_ses = list(_p_rt["se"].to_list()) + [float(_act_rt["se"])]

    ax2.axhline(0.0, color="black", linewidth=1.0)
    ax2.errorbar(
        _x_idx[:-1] - 0.14, _tm_vals[:-1], yerr=1.96 * np.array(_tm_ses[:-1]),
        fmt="o", color="#f58518", alpha=0.55, capsize=2.5, label="Terminal Col 3 placebos (0/8 sig.)"
    )
    ax2.errorbar(
        _x_idx[-1] - 0.14, _tm_vals[-1], yerr=1.96 * _tm_ses[-1],
        fmt="D", color="#d95f02", markersize=7.5, capsize=3.5, linewidth=2.0, label="Terminal Col 3 Oct 2025 IFR (rank 1/9)"
    )
    ax2.errorbar(
        _x_idx[:-1] + 0.14, _rt_vals[:-1], yerr=1.96 * np.array(_rt_ses[:-1]),
        fmt="s", color="#54a24b", alpha=0.55, capsize=2.5, label="Retail Col 3 placebos (1/8 sig.: 2020)"
    )
    ax2.errorbar(
        _x_idx[-1] + 0.14, _rt_vals[-1], yerr=1.96 * _rt_ses[-1],
        fmt="D", color="#2ca02c", markersize=7.5, capsize=3.5, linewidth=2.0, label="Retail Col 3 Oct 2025 IFR"
    )
    ax2.axvline(7.5, color="#888888", linestyle=":", linewidth=1.1)
    ax2.set_xticks(_x_idx)
    ax2.set_xticklabels([str(y) for y in _yrs[:-1]] + ["2025\n(IFR)"], fontsize=8.5)
    ax2.set_ylabel("Subnational Elasticity Estimate ($\\hat{\\beta}$)")
    ax2.set_title("B. Subnational Col 3 Placebo Audit\n(2016-2023 Pseudo-Oct-2 Shocks vs. Actual IFR)")
    ax2.legend(loc="lower left", fontsize=7.6, frameon=True)

    fig1.tight_layout()
    fig1_pdf = FIGURES / "fig_food_prices_elasticity_ladder.pdf"
    fig1_png = FIGURES / "fig_food_prices_elasticity_ladder.png"
    fig1.savefig(fig1_pdf, bbox_inches="tight")
    fig1.savefig(fig1_png, dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # Figure 2: Seasonally Matched Quarterly Event Study (2022Q1-2026Q4, ref = 2024Q4-2025Q3)
    fig2, axes = plt.subplots(2, 2, figsize=(11.8, 7.6), sharex=True)
    es_panels = [
        ("A. Farm Gate: AMS FOB (Col 1 Nat.)", "ams_fob", "col1_national", "#4c78a8"),
        ("B. Wholesale: AMS Terminal 10 Hubs (Col 3 Subnat.)", "ams_terminal", "col3_subnational", "#d95f02"),
        ("C. Retail: AMS FVWRETAIL (Col 1 Nat.)", "ams_retail_price", "col1_national", "#54a24b"),
        ("D. Retail: AMS FVWRETAIL 5 Regions (Col 3 Subnat.)", "ams_retail_price_reg", "col3_subnational", "#2ca02c"),
    ]
    q_labels = {
        -14: "22Q1", -12: "22Q3", -10: "23Q1", -8: "23Q3", -6: "24Q1",
        -4: "24Q3", -2: "25Q1", 0: "25Q3", 2: "26Q1", 4: "26Q3",
    }
    for _ax, (_title, _tier, _spec, _clr) in zip(axes.flat, es_panels):
        _sub = es_df.filter(
            pl.col("tier") == _tier,
            pl.col("spec") == _spec,
            pl.col("sample") == "hand_plus_placebo",
        ).sort("rel_qtr")
        _k = _sub["rel_qtr"].to_numpy()
        _b = _sub["estimate"].to_numpy()
        _se = _sub["se"].to_numpy()
        _pw = float(_sub["pretrend_wald_p"][0])
        _ax.axvspan(-3.4, 0.4, color="#eeeeee", alpha=0.85, label="Baseline year (24Q4-25Q3 = 0)")
        _ax.axvline(0.5, color="#b22222", linestyle="--", linewidth=1.2, label="Oct 2, 2025 IFR")
        _ax.axhline(0.0, color="black", linewidth=0.9)
        _mask = ~np.isin(_k, [-3, -2, -1, 0])
        _ax.errorbar(
            _k[_mask], _b[_mask], yerr=1.96 * _se[_mask],
            fmt="o", color=_clr, markersize=5.0, capsize=2.8, linewidth=1.3
        )
        _ax.plot(_k[~_mask], _b[~_mask], "s", color="#666666", markersize=4.2)
        _ax.set_title(f"{_title}\n(Prior-year pre-trend Wald p = {_pw:.3f})", fontsize=9.8)
        _ax.set_ylabel("Quarterly Elasticity ($\\hat{\\beta}_q$)")
        _ax.set_xticks(list(q_labels.keys()))
        _ax.set_xticklabels(list(q_labels.values()), fontsize=8.2)
        if _tier == "ams_fob":
            _ax.legend(loc="lower left", fontsize=7.6, frameon=True)

    axes[1, 0].set_xlabel("Calendar Quarter (2022Q1-2026Q4; Baseline = 2024Q4-2025Q3)")
    axes[1, 1].set_xlabel("Calendar Quarter (2022Q1-2026Q4; Baseline = 2024Q4-2025Q3)")
    fig2.tight_layout()
    fig2_pdf = FIGURES / "fig_food_prices_event_study.pdf"
    fig2_png = FIGURES / "fig_food_prices_event_study.png"
    fig2.savefig(fig2_pdf, bbox_inches="tight")
    fig2.savefig(fig2_png, dpi=300, bbox_inches="tight")
    plt.close(fig2)

    # Figure 3: 2025-2026 Actual Food Price Trajectories + High vs. Low H-2A Cost-Share Heterogeneity
    fig3, axes3 = plt.subplots(2, 2, figsize=(12.2, 8.0))

    # Panel A: Seasonally Adjusted BLS CPI-U Food Categories (% vs Sep 2025)
    ax3a = axes3[0, 0]
    _cpi_sa = (
        pl.read_parquet(INTERMEDIATE / "bls_cpi_food_prices.parquet")
        .filter(
            pl.col("area_or_group_code") == "0000",
            pl.col("series_id").str.starts_with("CUSR"),
            ~pl.col("is_annual_avg"),
            pl.col("item_code").is_in(["SEFL", "SAF113", "SEFK", "SAF11", "SAF112", "SEFJ"]),
            pl.col("year").is_between(2025, 2026),
        )
        .with_columns((pl.col("year") * 100 + pl.col("month")).alias("ym"))
    )
    _cpi_b = _cpi_sa.filter(pl.col("ym") == 202509).select(["item_code", pl.col("value").alias("bval")])
    _cpi_idx = _cpi_sa.join(_cpi_b, on="item_code").with_columns(
        ((pl.col("value") / pl.col("bval") - 1.0) * 100.0).alias("pct_vs_sep25"),
        ((pl.col("year") - 2025) * 12 + pl.col("month") - 9).alias("m_rel"),
    )
    # Change since September 2025 at each series' latest month, for the legend.
    _cpi_last = {
        _c: _cpi_idx.filter(pl.col("item_code") == _c).sort("m_rel")["pct_vs_sep25"][-1]
        for _c in ["SEFL", "SAF113", "SEFK", "SAF11", "SAF112", "SEFJ"]
    }
    _cpi_series_cfg = [
        ("SEFL", f"Fresh Vegetables ({_cpi_last['SEFL']:+.1f}%)", "#d95f02", "-", 2.0),
        ("SAF113", f"Fruits & Vegetables ({_cpi_last['SAF113']:+.1f}%)", "#2ca02c", "-", 2.0),
        ("SEFK", f"Fresh Fruits ({_cpi_last['SEFK']:+.1f}%)", "#1f77b4", "--", 1.7),
        ("SAF11", f"All Food at Home ({_cpi_last['SAF11']:+.1f}%)", "#333333", "-", 1.6),
        ("SAF112", f"Meats/Poultry/Eggs ({_cpi_last['SAF112']:+.1f}%)", "#8c564b", ":", 1.5),
        ("SEFJ", f"Dairy ({_cpi_last['SEFJ']:+.1f}%)", "#7f7f7f", "-.", 1.4),
    ]
    ax3a.axhline(0.0, color="black", linewidth=0.9)
    ax3a.axvline(0.5, color="#b22222", linestyle="--", linewidth=1.2, label="Oct 2, 2025 IFR")
    for _code, _lbl, _clr, _ls, _lw in _cpi_series_cfg:
        _sub = _cpi_idx.filter(pl.col("item_code") == _code).sort("m_rel")
        ax3a.plot(_sub["m_rel"].to_list(), _sub["pct_vs_sep25"].to_list(), label=_lbl, color=_clr, linestyle=_ls, linewidth=_lw, marker="o", markersize=3.0)
    ax3a.set_xticks([-8, -5, -2, 0, 3, 6, 9, 12, 14])
    ax3a.set_xticklabels(["25-01", "25-04", "25-07", "25-09", "25-12", "26-03", "26-06", "26-09", "26-11"], fontsize=8.0)
    ax3a.set_ylabel("% Change vs. Sep. 2025 (SA CPI-U)")
    ax3a.set_title("A. Aggregate U.S. Food Price Path After Oct. 2, 2025\n(BLS Seasonally Adjusted CPI-U; Oct. 2025 Uncollected)")
    ax3a.legend(loc="upper left", fontsize=7.4, frameon=True)

    # Panel B: High vs. Low Direct H-2A Cost-Share Crops across Supply-Chain Tiers
    ax3b = axes3[0, 1]
    def get_het(tier, spec, win, slc):
        return het_df.filter(
            pl.col("tier") == tier,
            pl.col("spec") == spec,
            pl.col("window") == win,
            pl.col("slice") == slc,
        ).row(0, named=True)

    _het_pairs = [
        ("Farm FOB\n(Col 1, 22-26)", "ams_fob", "col1_national", "2022_2026"),
        ("Terminal 10 Hubs\n(Col 3, 22-26)", "ams_terminal", "col3_subnational", "2022_2026"),
        ("Terminal 10 Hubs\n(Col 3, 24-26)", "ams_terminal", "col3_subnational", "2024_2026"),
        ("Retail Nat.\n(Col 2, 22-26)", "ams_retail_price", "col2_within_crop_seasonal", "2022_2026"),
        ("Retail 5 Reg.\n(Col 3, 22-26)", "ams_retail_price_reg", "col3_subnational", "2022_2026"),
        ("Retail 5 Reg.\n(Col 3, 24-26)", "ams_retail_price_reg", "col3_subnational", "2024_2026"),
    ]
    _yp = np.arange(len(_het_pairs))[::-1]
    ax3b.axvline(0.0, color="black", linewidth=0.9)
    for _i, (_lbl, _t, _s, _w) in enumerate(_het_pairs):
        _rh = get_het(_t, _s, _w, "high_direct_h2a_crops")
        _rl = get_het(_t, _s, _w, "low_direct_h2a_crops")
        ax3b.errorbar(
            float(_rh["estimate"]), _yp[_i] + 0.16,
            xerr=1.96 * float(_rh["se"]), fmt="D", color="#d95f02", markersize=6.0, capsize=3.0, linewidth=1.7,
            label="High Direct H-2A Crops (top 22)" if _i == 0 else None,
        )
        ax3b.errorbar(
            float(_rl["estimate"]), _yp[_i] - 0.16,
            xerr=1.96 * float(_rl["se"]), fmt="o", color="#4c78a8", markersize=5.2, capsize=2.8, linewidth=1.3, alpha=0.8,
            label="Low Direct H-2A Crops (bottom 21)" if _i == 0 else None,
        )
    ax3b.set_yticks(_yp)
    ax3b.set_yticklabels([p[0] for p in _het_pairs], fontsize=8.3)
    ax3b.set_xlim(-1.05, 1.25)
    ax3b.set_ylim(-1.15, len(_het_pairs) - 0.35)
    ax3b.set_xlabel("Price Elasticity w.r.t. Statutory AEWR ($\\hat{\\beta}$)")
    ax3b.set_title("B. Linear Col. 3 H-2A Cost-Share Heterogeneity\n(See Fig. 4 for Nonparametric 4-Bin Audit)")
    ax3b.legend(loc="lower right", fontsize=7.6, frameon=True)

    # Panel C: High Direct H-2A Event Study (AMS Terminal 10 Hubs, Col 3)
    ax3c = axes3[1, 0]
    _sub_h = h2a_es_df.filter(pl.col("tier") == "ams_terminal").sort("rel_qtr")
    _kh = _sub_h["rel_qtr"].to_numpy()
    _bh = _sub_h["estimate"].to_numpy()
    _seh = _sub_h["se"].to_numpy()
    _pwh = float(_sub_h["pretrend_wald_p"][0])
    ax3c.axvspan(-3.4, 0.4, color="#eeeeee", alpha=0.85, label="Baseline year (24Q4-25Q3 = 0)")
    ax3c.axvline(0.5, color="#b22222", linestyle="--", linewidth=1.2, label="Oct 2, 2025 IFR")
    ax3c.axhline(0.0, color="black", linewidth=0.9)
    _mh = ~np.isin(_kh, [-3, -2, -1, 0])
    ax3c.errorbar(_kh[_mh], _bh[_mh], yerr=1.96 * _seh[_mh], fmt="o", color="#d95f02", markersize=5.2, capsize=2.8, linewidth=1.5)
    ax3c.plot(_kh[~_mh], _bh[~_mh], "s", color="#666666", markersize=4.2)
    ax3c.set_xticks(list(q_labels.keys()))
    ax3c.set_xticklabels(list(q_labels.values()), fontsize=8.2)
    ax3c.set_xlabel("Calendar Quarter (2022Q1-2026Q4)")
    ax3c.set_ylabel("Quarterly Elasticity ($\\hat{\\beta}_q$)")
    ax3c.set_title(f"C. High Direct H-2A Event Study: Terminal Col. 3\n(22 Crops; Prior-Year Pre-Trend Wald p = {_pwh:.3f})")
    ax3c.legend(loc="upper left", fontsize=7.6, frameon=True)

    # Panel D: High Direct H-2A 2016-2023 Placebo Audit (Terminal vs Retail Col 3)
    ax3d = axes3[1, 1]
    _hp_tm = h2a_plac_df.filter(pl.col("tier") == "ams_terminal").sort("placebo_year")
    _hp_rt = h2a_plac_df.filter(pl.col("tier") == "ams_retail_price_reg").sort("placebo_year")
    _act_htm = get_het("ams_terminal", "col3_subnational", "2022_2026", "high_direct_h2a_crops")
    _act_hrt = get_het("ams_retail_price_reg", "col3_subnational", "2022_2026", "high_direct_h2a_crops")
    _hyrs = list(_hp_tm["placebo_year"].to_list()) + [2025]
    _hx = np.arange(len(_hyrs))
    ax3d.axhline(0.0, color="black", linewidth=0.9)
    ax3d.axvline(7.5, color="#888888", linestyle=":", linewidth=1.1)
    ax3d.errorbar(_hx[:-1] - 0.14, _hp_tm["estimate"].to_list(), yerr=1.96 * _hp_tm["se"].to_numpy(), fmt="o", color="#f58518", alpha=0.55, capsize=2.5, label="Terminal High-H2A placebos (max +0.11)")
    ax3d.errorbar(_hx[-1] - 0.14, float(_act_htm["estimate"]), yerr=1.96 * float(_act_htm["se"]), fmt="D", color="#d95f02", markersize=7.5, capsize=3.5, linewidth=2.0, label="Terminal High-H2A IFR (+0.36**, rank 1/9)")
    ax3d.errorbar(_hx[:-1] + 0.14, _hp_rt["estimate"].to_list(), yerr=1.96 * _hp_rt["se"].to_numpy(), fmt="s", color="#54a24b", alpha=0.55, capsize=2.5, label="Retail High-H2A placebos (3/8 sig.)")
    ax3d.errorbar(_hx[-1] + 0.14, float(_act_hrt["estimate"]), yerr=1.96 * float(_act_hrt["se"]), fmt="D", color="#2ca02c", markersize=7.5, capsize=3.5, linewidth=2.0, label="Retail High-H2A IFR (+0.28**, rank 3/9)")
    ax3d.set_xticks(_hx)
    ax3d.set_xticklabels([str(y) for y in _hyrs[:-1]] + ["2025\n(IFR)"], fontsize=8.3)
    ax3d.set_xlabel("October-2 Shock Year")
    ax3d.set_ylabel("Subnational Elasticity Estimate ($\\hat{\\beta}$)")
    ax3d.set_title("D. High Direct H-2A Placebo Permutation (22 Crops)\n(Terminal IFR Is 3.3x Larger Than Max Positive Placebo)")
    ax3d.legend(loc="lower left", fontsize=7.3, frameon=True)

    fig3.tight_layout()
    fig3_pdf = FIGURES / "fig_food_prices_h2a_heterogeneity_and_2025.pdf"
    fig3_png = FIGURES / "fig_food_prices_h2a_heterogeneity_and_2025.png"
    fig3.savefig(fig3_pdf, bbox_inches="tight")
    fig3.savefig(fig3_png, dpi=300, bbox_inches="tight")
    plt.close(fig3)

    # Figure 4: Simple Zero-Shift-Share Designs (S1-S5), Pre-Trend Audits, & Nonparametric 4-Bin Audit
    fig4, axes4 = plt.subplots(2, 2, figsize=(13.0, 8.8))

    def get_simple(did):
        return simple_est_df.filter(pl.col("design_id") == did).row(0, named=True)

    # Panel A: Summary of All 5 Simple Zero-Shift-Share Designs (% Price Effect)
    ax4a = axes4[0, 0]
    _s_specs = [
        ("S1: Same-Hub Origin Pair (US-only, 22-26)", "S1_us_only_binary_22_26", "#1f77b4", "o"),
        ("S1: Same-Hub Origin Pair (High-H2A US)", "S1_us_only_binary_high_h2a", "#1f77b4", "s"),
        ("S2: 2x2 Deep-US vs Imports (Terminal, 22-26)", "S2_terminal_22_26", "#f58518", "o"),
        ("S2: 2x2 Deep-US vs Imports (Retail Nat, 24-26)", "S2_retail_nat_24_26", "#54a24b", "o"),
        ("S3: East vs West x RegCrop (Terminal Summer)", "S3_terminal_east_summer_22_26", "#f58518", "D"),
        ("S3: East vs West x RegCrop (Retail Summer)", "S3_retail_east_summer_22_26", "#54a24b", "D"),
        ("S4: Season-Switching (Terminal, 22-26)", "S4_terminal_22_26", "#9467bd", "o"),
        ("S4: Season-Switching (Retail Nat, 24-26)", "S4_retail_nat_24_26", "#9467bd", "s"),
        ("S5: BLS CPI-U 23-MSA DDD (NonWest vs West)", "S5_bls_23msa_nonwest_22_26", "#2b5c8f", "D"),
        ("S5: BLS CPI-U 4-Reg DDD [Pre-trend Confound]", "S5_bls_4reg_nonwest_22_26", "#c44e52", "^"),
    ]
    _sy = np.arange(len(_s_specs))[::-1]
    ax4a.axvline(0.0, color="black", linewidth=1.0)
    for _i, (_lbl, _did, _clr, _mk) in enumerate(_s_specs):
        _r = get_simple(_did)
        _est = float(_r["estimate"]) * 100.0
        _lo = float(_r["ci95_lo"]) * 100.0
        _hi = float(_r["ci95_hi"]) * 100.0
        ax4a.errorbar(
            _est, _sy[_i], xerr=[[_est - _lo], [_hi - _est]],
            fmt=_mk, color=_clr, markersize=5.8, capsize=3.0, linewidth=1.5,
            markerfacecolor="white" if _did == "S5_bls_4reg_nonwest_22_26" else _clr,
        )
        ax4a.text(_hi + 0.35, _sy[_i], f"{_est:+.1f}%", va="center", ha="left", fontsize=7.8, color="#222222")
    ax4a.set_yticks(_sy)
    ax4a.set_yticklabels([s[0] for s in _s_specs], fontsize=8.0)
    ax4a.set_xlim(-12.5, 11.5)
    ax4a.set_ylim(-0.7, len(_s_specs) - 0.3)
    ax4a.set_xlabel("Direct Post-IFR Price Effect (% Change; Negative = Treated Fell)")
    ax4a.set_title("A. Five Simple Zero-Shift-Share Designs (S1-S5)\n(Consistent Short-Run Null Once Pre-Trends Are Audited)")

    # Panel B: Annual Event-Study Pre-Trend Audits (2019-2026; ref = 2025 Jan-Sep)
    ax4b = axes4[0, 1]
    _p_order = [2019, 2020, 2021, 2022, 2023, 2024, 2025, 20255, 2026]
    _p_pos = {p: idx for idx, p in enumerate(_p_order)}
    _p_lbls = ["2019", "2020", "2021", "2022", "2023", "2024", "25pre", "25Q4", "2026"]
    ax4b.axvspan(6.5, 8.45, color="#f6e8e8", alpha=0.55)
    ax4b.axvline(6.5, color="#b22222", linestyle="--", linewidth=1.1, label="Oct 2, 2025 IFR")
    ax4b.axhline(0.0, color="black", linewidth=0.9)
    for _did, _lbl, _clr, _mk, _off in [
        ("S5_bls_4reg_nonwest", "S5 BLS 4-Region (7-yr West trend)", "#c44e52", "^", -0.18),
        ("S5_bls_23msa_nonwest", "S5 BLS 23-MSA (flat 22-26 null)", "#2b5c8f", "s", 0.0),
        ("S1_us_only_binary", "S1 Same-Hub US Pair (24 spike; 26 +0.8%)", "#1b9e77", "o", 0.18),
    ]:
        _sub = simple_es_df.filter(pl.col("design_id") == _did)
        _xs = np.array([_p_pos[int(p)] + _off for p in _sub["period_code"].to_list()])
        _ys = _sub["estimate"].to_numpy() * 100.0
        _ses = _sub["se"].to_numpy() * 100.0
        ax4b.errorbar(_xs, _ys, yerr=1.96 * _ses, fmt=_mk + "-", color=_clr, markersize=4.8, capsize=2.3, linewidth=1.2, label=_lbl)
    ax4b.set_xticks(range(len(_p_order)))
    ax4b.set_xticklabels(_p_lbls, fontsize=8.0)
    ax4b.set_ylim(-10.2, 9.8)
    ax4b.set_ylabel("Relative Price Effect (% vs. 2025 Jan-Sep)")
    ax4b.set_title("B. Annual Pre-Trend Audits (Ref. = 2025 Jan-Sep)\n(Exposing the 4-Region CPI Trend vs. Clean 23-MSA & S1 Nulls)")
    ax4b.legend(loc="lower left", fontsize=7.3, frameon=True)

    # Panel C: Nonparametric 4-Bin Dose-Response (High-H2A Col. 3: Terminal vs Retail)
    ax4c = axes4[1, 0]
    ax4c.axhline(0.0, color="black", linewidth=0.9)
    for _sid, _lbl, _clr, _mk, _xoff in [
        ("terminal_high_h2a_4bin", "Terminal 10 Hubs (High-H2A, 22 crops)", "#d95f02", "D", -0.25),
        ("retail_high_h2a_4bin", "Retail 5 Regions (High-H2A, 22 crops)", "#2ca02c", "o", 0.25),
    ]:
        _sub = simple_bin_df.filter(pl.col("spec_id") == _sid).sort("bin_idx")
        _x = (-_sub["mean_dlog_w"].to_numpy() * 100.0) + _xoff
        _y = _sub["estimate"].to_numpy() * 100.0
        _se = _sub["se"].to_numpy() * 100.0
        ax4c.errorbar(_x, _y, yerr=1.96 * _se, fmt=_mk + "-", color=_clr, markersize=6.0, capsize=3.0, linewidth=1.6, label=_lbl)
    ax4c.annotate(
        "Terminal: flat plateau across US cuts\n(-4.3% -> -4.8% -> -4.2%)\n100% step off Bin 0 (96% Import)",
        xy=(13.1, -4.9), xytext=(0.1, -10.7),
        arrowprops={"arrowstyle": "->", "color": "#d95f02", "lw": 1.1},
        fontsize=7.5, color="#8c3b00", bbox={"boxstyle": "round,pad=0.3", "fc": "#fff6ed", "ec": "#d95f02", "alpha": 0.95},
    )
    ax4c.set_xlim(-1.0, 22.5)
    ax4c.set_ylim(-11.8, 3.0)
    ax4c.set_xlabel("Bin Mean Statutory AEWR Cut Magnitude (%; 0% = 96% Import Ref.)")
    ax4c.set_ylabel("Post-IFR Price Change vs. Bin 0 (%)")
    ax4c.set_title("C. Nonparametric 4-Bin Audit of High-H2A Col. 3\n(Terminal Linear Slope Reflects Import Step, Not US Gradient)")
    ax4c.legend(loc="upper right", fontsize=7.5, frameon=True)

    # Panel D: Pure US-Sourced (US Share >= 75%) Quartiles Inside High-H2A Col. 3
    ax4d = axes4[1, 1]
    ax4d.axhline(0.0, color="black", linewidth=0.9)
    for _sid, _lbl, _clr, _mk, _xoff in [
        ("terminal_high_h2a_us75_q4", "Terminal 10 Hubs (US >= 75%, flat/positive)", "#d95f02", "D", -0.18),
        ("retail_high_h2a_us75_q4", "Retail 5 Regions (US >= 75%, Q4 p=0.11)", "#2ca02c", "o", 0.18),
    ]:
        _sub = simple_bin_df.filter(pl.col("spec_id") == _sid).sort("bin_idx")
        _x = (-_sub["mean_dlog_w"].to_numpy() * 100.0) + _xoff
        _y = _sub["estimate"].to_numpy() * 100.0
        _se = _sub["se"].to_numpy() * 100.0
        ax4d.errorbar(_x, _y, yerr=1.96 * _se, fmt=_mk + "-", color=_clr, markersize=6.0, capsize=3.0, linewidth=1.6, label=_lbl)
    ax4d.set_xlim(12.2, 25.8)
    ax4d.set_ylim(-9.8, 8.2)
    ax4d.set_xlabel("Quartile Mean Statutory AEWR Cut Magnitude (%; Pure US >= 75%)")
    ax4d.set_ylabel("Post-IFR Price Change vs. Q1 Mildest US Cut (%)")
    ax4d.set_title("D. Pure U.S.-Sourced Quartiles (US Share >= 75%, High-H2A)\n(Zero Monotonic Cross-State Wage-Cut Gradient in Wholesale)")
    ax4d.legend(loc="lower left", fontsize=7.5, frameon=True)

    fig4.tight_layout()
    fig4_pdf = FIGURES / "fig_food_prices_simple_designs.pdf"
    fig4_png = FIGURES / "fig_food_prices_simple_designs.png"
    fig4.savefig(fig4_pdf, bbox_inches="tight")
    fig4.savefig(fig4_png, dpi=300, bbox_inches="tight")
    plt.close(fig4)

    print("[03] Generated 4 publication figures under outputs/figures/.")
    return fig1_pdf, fig1_png, fig2_pdf, fig2_png, fig3_pdf, fig3_png, fig4_pdf, fig4_png, get_main_row


@app.cell
def _(
    PROCESSED,
    REPORTS,
    ROOT,
    TABLES,
    checks,
    dt,
    es_df,
    fig1_pdf,
    fig1_png,
    fig2_pdf,
    fig2_png,
    fig3_pdf,
    fig3_png,
    fig4_pdf,
    fig4_png,
    get_main_row,
    h2a_aud_df,
    het_df,
    json,
    main_df,
    math,
    mech_df,
    mv_df,
    pl,
    plac_df,
    proc_dir,
    sha256_file,
    simple_bin_df,
    simple_es_df,
    simple_est_df,
    tbl_dir,
):
    # --- 3. Publication LaTeX Table, Markdown Report, and SHA-256 Provenance ---
    TABLES.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)

    def stars_tex(p):
        if p is None or math.isnan(p):
            return ""
        if p < 0.01:
            return "$^{***}$"
        if p < 0.05:
            return "$^{**}$"
        if p < 0.10:
            return "$^{*}$"
        return ""

    def fmt_b(r):
        return f"{r['estimate']:+.3f}{stars_tex(r['p_value'])}"

    def fmt_se(r):
        return f"({r['se']:.3f})"

    def fmt_ci(r):
        return f"[{r['ci95_lo']:+.2f}, {r['ci95_hi']:+.2f}]"

    def fmt_w(r):
        return f"{r['wald_offered_wage']:+.3f}"

    def get_mech(analysis, tier, subgroup, period_window):
        return mech_df.filter(
            pl.col("analysis") == analysis,
            pl.col("tier") == tier,
            pl.col("subgroup") == subgroup,
            pl.col("period_window") == period_window,
        ).row(0, named=True)

    def get_mv(level, outcome, col, window="2022_2026", sample="hand_plus_placebo"):
        return mv_df.filter(
            pl.col("level") == level,
            pl.col("outcome") == outcome,
            pl.col("column") == col,
            pl.col("window") == window,
            pl.col("sample") == sample,
        ).row(0, named=True)

    # Key rows for LaTeX table & Markdown summary
    r_fob_c1 = get_main_row("ams_fob", "col1_national", "2022_2026", "hand_plus_placebo", "us_skill1_eff", True)
    r_fob_c1u = get_main_row("ams_fob", "col1_intensive_us_ctrl", "2022_2026", "hand_plus_placebo", "us_skill1_eff", True)
    r_fob_orig = get_main_row("ams_fob_origin_state", "col3_origin_state_us_only", "2022_2026", "hand_plus_placebo", "us_skill1_eff", True)
    r_ppi_c1 = get_main_row("bls_ppi", "col1_national", "2022_2026", "hand_plus_placebo", "us_skill1_eff", False)
    r_tm_c1 = get_main_row("ams_terminal", "col1_national", "2022_2026", "hand_plus_placebo", "us_skill1_eff", True)
    r_tm_c3 = get_main_row("ams_terminal", "col3_subnational_sourcing", "2022_2026", "hand_plus_placebo", "us_skill1_eff", True)
    r_tm_c3u = get_main_row("ams_terminal", "col3_subnational_us_ctrl", "2022_2026", "hand_plus_placebo", "us_skill1_eff", True)
    r_tm_c3_h2a = get_main_row("ams_terminal", "col3_subnational_sourcing", "2022_2026", "all_crops", "h2a_skill1_eff", True)
    r_tm_c3_24 = get_main_row("ams_terminal", "col3_subnational_sourcing", "2024_2026", "hand_plus_placebo", "us_skill1_eff", True)
    r_rt_c2 = get_main_row("ams_retail_price", "col2_within_crop_seasonal", "2022_2026", "hand_plus_placebo", "us_skill1_eff", True)
    r_rt_c3 = get_main_row("ams_retail_price_reg", "col3_subnational_sourcing", "2022_2026", "hand_plus_placebo", "us_skill1_eff", True)
    r_rt_c3u = get_main_row("ams_retail_price_reg", "col3_subnational_us_ctrl", "2022_2026", "hand_plus_placebo", "us_skill1_eff", True)
    r_rt_c3_24 = get_main_row("ams_retail_price_reg", "col3_subnational_sourcing", "2024_2026", "hand_plus_placebo", "us_skill1_eff", True)
    r_ap_c1 = get_main_row("bls_ap_nat", "col1_national", "2022_2026", "hand_plus_placebo", "us_skill1_eff", False)
    r_cpi_c1 = get_main_row("bls_cpi_nat", "col1_national", "2022_2026", "hand_plus_placebo", "us_skill1_eff", False)

    # Rockets & Feathers (2010-2025Q3)
    rf_fob_c2 = get_mech("rockets_feathers", "ams_fob", "hand_harvested", "pre_ifr_fls_col2_within_crop_yr")
    rf_fob_ctrl = get_mech("rockets_feathers", "ams_fob", "hand_harvested", "pre_ifr_fls_col2_us_share_ctrl")
    rf_tm_c2 = get_mech("rockets_feathers", "ams_terminal", "hand_harvested", "pre_ifr_fls_col2_within_crop_yr")
    rf_tm_ctrl = get_mech("rockets_feathers", "ams_terminal", "hand_harvested", "pre_ifr_fls_col2_us_share_ctrl")
    rf_rt_c2 = get_mech("rockets_feathers", "ams_retail_price", "hand_harvested", "pre_ifr_fls_col2_within_crop_yr")
    rf_rt_ctrl = get_mech("rockets_feathers", "ams_retail_price", "hand_harvested", "pre_ifr_fls_col2_us_share_ctrl")

    # Movement physical quantities (balanced reporters)
    mv_dom_u = get_mv("national_crop_month", "domestic_share", "col1_intensive_us_ctrl", "2022_2026", "hand_plus_placebo")
    mv_st_sh = get_mv("state_crop_month", "state_share_of_us", "col3_origin_state_within_crop_ym", "2022_2026", "hand_harvested")
    mv_st_lbs = get_mv("state_crop_month", "log_state_lbs", "col3_origin_state_within_crop_ym", "2022_2026", "hand_harvested")

    # High vs Low Direct H-2A Cost-Share Heterogeneity
    def get_het_row(tier, spec, win, slc):
        return het_df.filter(
            pl.col("tier") == tier,
            pl.col("spec") == spec,
            pl.col("window") == win,
            pl.col("slice") == slc,
        ).row(0, named=True)

    def get_aud_row(tier, chk):
        return h2a_aud_df.filter(pl.col("tier") == tier, pl.col("check") == chk).row(0, named=True)

    h_tm_hi = get_het_row("ams_terminal", "col3_subnational", "2022_2026", "high_direct_h2a_crops")
    h_tm_lo = get_het_row("ams_terminal", "col3_subnational", "2022_2026", "low_direct_h2a_crops")
    h_tm_hi24 = get_het_row("ams_terminal", "col3_subnational", "2024_2026", "high_direct_h2a_crops")
    h_tm_ctrl = get_aud_row("ams_terminal", "plus_dest_us_share_ctrl")
    h_rt_hi = get_het_row("ams_retail_price_reg", "col3_subnational", "2022_2026", "high_direct_h2a_crops")
    h_rt_lo = get_het_row("ams_retail_price_reg", "col3_subnational", "2022_2026", "low_direct_h2a_crops")
    h_rt_hi24 = get_het_row("ams_retail_price_reg", "col3_subnational", "2024_2026", "high_direct_h2a_crops")

    # LaTeX Table
    tex_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Specialty-Crop and Food Price Elasticities with Respect to the H-2A AEWR}",
        "\\label{tab:food_prices_main}",
        "\\begin{threeparttable}",
        "\\small",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Supply-Chain Tier \\& Specification & Elasticity $\\hat{\\beta}$ & (SE) & 95\\% CI & Offered-Wage $\\hat{\\beta}/\\pi$ & Obs. \\\\",
        "\\midrule",
        "\\multicolumn{6}{l}{\\textit{Panel A: October 2, 2025 AEWR IFR Cut (2022--2026, 50 Hand-Harvested + Import Crops)}} \\\\",
        f"Farm Gate: AMS FOB (Col.~1 National) & {fmt_b(r_fob_c1)} & {fmt_se(r_fob_c1)} & {fmt_ci(r_fob_c1)} & {fmt_w(r_fob_c1)} & {int(r_fob_c1['n_obs']):,} \\\\",
        f"Farm Gate: AMS FOB (Col.~1 + US Share Ctrl) & {fmt_b(r_fob_c1u)} & {fmt_se(r_fob_c1u)} & {fmt_ci(r_fob_c1u)} & {fmt_w(r_fob_c1u)} & {int(r_fob_c1u['n_obs']):,} \\\\",
        f"Farm Gate: AMS FOB Origin-State (Col.~3 US-Only) & {fmt_b(r_fob_orig)} & {fmt_se(r_fob_orig)} & {fmt_ci(r_fob_orig)} & {fmt_w(r_fob_orig)} & {int(r_fob_orig['n_obs']):,} \\\\",
        f"Farm Gate: BLS PPI Produce (Col.~1 National) & {fmt_b(r_ppi_c1)} & {fmt_se(r_ppi_c1)} & {fmt_ci(r_ppi_c1)} & {fmt_w(r_ppi_c1)} & {int(r_ppi_c1['n_obs']):,} \\\\",
        f"Wholesale: AMS Terminal (Col.~1 National) & {fmt_b(r_tm_c1)} & {fmt_se(r_tm_c1)} & {fmt_ci(r_tm_c1)} & {fmt_w(r_tm_c1)} & {int(r_tm_c1['n_obs']):,} \\\\",
        f"Wholesale: AMS Terminal 10 Hubs (Col.~3 Subnat.) & {fmt_b(r_tm_c3)} & {fmt_se(r_tm_c3)} & {fmt_ci(r_tm_c3)} & {fmt_w(r_tm_c3)} & {int(r_tm_c3['n_obs']):,} \\\\",
        f"Wholesale: AMS Terminal 10 Hubs (Col.~3 + US Ctrl) & {fmt_b(r_tm_c3u)} & {fmt_se(r_tm_c3u)} & {fmt_ci(r_tm_c3u)} & {fmt_w(r_tm_c3u)} & {int(r_tm_c3u['n_obs']):,} \\\\",
        f"Wholesale: AMS Terminal 10 Hubs (H-2A Skill-I, All Crops) & {fmt_b(r_tm_c3_h2a)} & {fmt_se(r_tm_c3_h2a)} & {fmt_ci(r_tm_c3_h2a)} & {fmt_w(r_tm_c3_h2a)} & {int(r_tm_c3_h2a['n_obs']):,} \\\\",
        f"Retail: AMS FVWRETAIL (Col.~2 Within-Crop Seasonal) & {fmt_b(r_rt_c2)} & {fmt_se(r_rt_c2)} & {fmt_ci(r_rt_c2)} & {fmt_w(r_rt_c2)} & {int(r_rt_c2['n_obs']):,} \\\\",
        f"Retail: AMS FVWRETAIL 5 Regions (Col.~3 Subnat.) & {fmt_b(r_rt_c3)} & {fmt_se(r_rt_c3)} & {fmt_ci(r_rt_c3)} & {fmt_w(r_rt_c3)} & {int(r_rt_c3['n_obs']):,} \\\\",
        f"Retail: AMS FVWRETAIL 5 Regions (Col.~3 + US Ctrl) & {fmt_b(r_rt_c3u)} & {fmt_se(r_rt_c3u)} & {fmt_ci(r_rt_c3u)} & {fmt_w(r_rt_c3u)} & {int(r_rt_c3u['n_obs']):,} \\\\",
        f"Retail: BLS Average Price (Col.~1 National, 7 Crops) & {fmt_b(r_ap_c1)} & {fmt_se(r_ap_c1)} & {fmt_ci(r_ap_c1)} & {fmt_w(r_ap_c1)} & {int(r_ap_c1['n_obs']):,} \\\\",
        f"Retail: BLS CPI-U Fresh Produce (Col.~1 National, 5 Items) & {fmt_b(r_cpi_c1)} & {fmt_se(r_cpi_c1)} & {fmt_ci(r_cpi_c1)} & {fmt_w(r_cpi_c1)} & {int(r_cpi_c1['n_obs']):,} \\\\",
        "\\midrule",
        "\\multicolumn{6}{l}{\\textit{Panel B: Crop H-2A Cost-Share Heterogeneity (Col.~3 Subnational, Top 22 vs.~Bottom 21 Hand-Harvested)}} \\\\",
        f"Wholesale: Terminal 10 Hubs --- High Direct H-2A (22 Crops) & {fmt_b(h_tm_hi)} & {fmt_se(h_tm_hi)} & {fmt_ci(h_tm_hi)} & {fmt_w(h_tm_hi)} & {int(h_tm_hi['n_obs']):,} \\\\",
        f"Wholesale: Terminal 10 Hubs --- High Direct H-2A (2024--2026) & {fmt_b(h_tm_hi24)} & {fmt_se(h_tm_hi24)} & {fmt_ci(h_tm_hi24)} & {fmt_w(h_tm_hi24)} & {int(h_tm_hi24['n_obs']):,} \\\\",
        f"Wholesale: Terminal 10 Hubs --- High Direct H-2A (+ US Share Ctrl) & {fmt_b(h_tm_ctrl)} & {fmt_se(h_tm_ctrl)} & {fmt_ci(h_tm_ctrl)} & {fmt_w(h_tm_ctrl)} & {int(h_tm_ctrl['n_obs']):,} \\\\",
        f"Wholesale: Terminal 10 Hubs --- Low Direct H-2A (21 Crops) & {fmt_b(h_tm_lo)} & {fmt_se(h_tm_lo)} & {fmt_ci(h_tm_lo)} & {fmt_w(h_tm_lo)} & {int(h_tm_lo['n_obs']):,} \\\\",
        f"Retail: FVWRETAIL 5 Regions --- High Direct H-2A (22 Crops) & {fmt_b(h_rt_hi)} & {fmt_se(h_rt_hi)} & {fmt_ci(h_rt_hi)} & {fmt_w(h_rt_hi)} & {int(h_rt_hi['n_obs']):,} \\\\",
        f"Retail: FVWRETAIL 5 Regions --- High Direct H-2A (2024--2026) & {fmt_b(h_rt_hi24)} & {fmt_se(h_rt_hi24)} & {fmt_ci(h_rt_hi24)} & {fmt_w(h_rt_hi24)} & {int(h_rt_hi24['n_obs']):,} \\\\",
        f"Retail: FVWRETAIL 5 Regions --- Low Direct H-2A (21 Crops) & {fmt_b(h_rt_lo)} & {fmt_se(h_rt_lo)} & {fmt_ci(h_rt_lo)} & {fmt_w(h_rt_lo)} & {int(h_rt_lo['n_obs']):,} \\\\",
        "\\midrule",
        "\\multicolumn{6}{l}{\\textit{Panel C: Pre-IFR FLS Era (2010--2025Q3, 43 Hand-Harvested Crops): Role of US-vs-Import Trend}} \\\\",
        f"Farm Gate: AMS FOB (Col.~2, No US-Share$\\times$Year Ctrl) & {fmt_b(rf_fob_c2)} & {fmt_se(rf_fob_c2)} & {fmt_ci(rf_fob_c2)} & {fmt_w(rf_fob_c2)} & {int(rf_fob_c2['n_obs']):,} \\\\",
        f"Farm Gate: AMS FOB (Col.~2 + US-Share$\\times$Year Ctrl) & {fmt_b(rf_fob_ctrl)} & {fmt_se(rf_fob_ctrl)} & {fmt_ci(rf_fob_ctrl)} & {fmt_w(rf_fob_ctrl)} & {int(rf_fob_ctrl['n_obs']):,} \\\\",
        f"Wholesale: AMS Terminal (Col.~2, No US-Share$\\times$Year Ctrl) & {fmt_b(rf_tm_c2)} & {fmt_se(rf_tm_c2)} & {fmt_ci(rf_tm_c2)} & {fmt_w(rf_tm_c2)} & {int(rf_tm_c2['n_obs']):,} \\\\",
        f"Wholesale: AMS Terminal (Col.~2 + US-Share$\\times$Year Ctrl) & {fmt_b(rf_tm_ctrl)} & {fmt_se(rf_tm_ctrl)} & {fmt_ci(rf_tm_ctrl)} & {fmt_w(rf_tm_ctrl)} & {int(rf_tm_ctrl['n_obs']):,} \\\\",
        f"Retail: AMS FVWRETAIL (Col.~2, No US-Share$\\times$Year Ctrl) & {fmt_b(rf_rt_c2)} & {fmt_se(rf_rt_c2)} & {fmt_ci(rf_rt_c2)} & {fmt_w(rf_rt_c2)} & {int(rf_rt_c2['n_obs']):,} \\\\",
        f"Retail: AMS FVWRETAIL (Col.~2 + US-Share$\\times$Year Ctrl) & {fmt_b(rf_rt_ctrl)} & {fmt_se(rf_rt_ctrl)} & {fmt_ci(rf_rt_ctrl)} & {fmt_w(rf_rt_ctrl)} & {int(rf_rt_ctrl['n_obs']):,} \\\\",
        "\\midrule",
        "\\multicolumn{6}{l}{\\textit{Panel D: Balanced Physical Shipments (AMS Movement Truck/Air/Boat, 2022--2026)}} \\\\",
        f"National Domestic Share (Col.~1 + US-Share Ctrl) & {fmt_b(mv_dom_u)} & {fmt_se(mv_dom_u)} & {fmt_ci(mv_dom_u)} & {fmt_w(mv_dom_u)} & {int(mv_dom_u['n_obs']):,} \\\\",
        f"Origin State Share of US Volume (Col.~3 Crop$\\times$YM FE) & {fmt_b(mv_st_sh)} & {fmt_se(mv_st_sh)} & {fmt_ci(mv_st_sh)} & {fmt_w(mv_st_sh)} & {int(mv_st_sh['n_obs']):,} \\\\",
        f"Origin State Log Pounds (Col.~3 Crop$\\times$YM FE) & {fmt_b(mv_st_lbs)} & {fmt_se(mv_st_lbs)} & {fmt_ci(mv_st_lbs)} & {fmt_w(mv_st_lbs)} & {int(mv_st_lbs['n_obs']):,} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\begin{tablenotes}",
        "\\footnotesize",
        "\\item \\textit{Notes:} All panels are harmonized through November 2026 (14 complete post-IFR months, October 2025--November 2026). Exposure weights are predetermined 2019--2024 seasonal origin shares. Statutory effective floor shock is $\\Delta \\ln W_o^{\\mathrm{eff}} = \\ln(\\max(\\text{AEWR}_{o,\\text{Oct25}}, \\text{MinWage}_{o,2026})) - \\ln(\\max(\\text{AEWR}_{o,2025}, \\text{MinWage}_{o,2025})) < 0$ for US states and $0$ for imports; positive $\\hat{\\beta}$ indicates lower prices following an AEWR cut. Offered-wage Wald column scales $\\hat{\\beta}$ by $\\pi = 0.6229$ (\\texttt{policy\\_2025} R7 continuing filers). Standard errors clustered by canonical crop (two-way by state and crop for origin-state Movement). $^{***}\\,p<0.01$, $^{**}\\,p<0.05$, $^{*}\\,p<0.10$.",
        "\\end{tablenotes}",
        "\\end{threeparttable}",
        "\\end{table}",
        "",
    ]
    tex_path = TABLES / "table_food_prices_main.tex"
    tex_path.write_text("\n".join(tex_lines))

    # Helper lookups for Simple Designs (S1-S5) & Nonparametric 4-Bin Reconciliation
    def get_s(did):
        return simple_est_df.filter(pl.col("design_id") == did).row(0, named=True)

    def get_b(sid, bidx):
        return simple_bin_df.filter(pl.col("spec_id") == sid, pl.col("bin_idx") == bidx).row(0, named=True)

    def get_ses(did, pcode):
        return simple_es_df.filter(pl.col("design_id") == did, pl.col("period_code") == pcode).row(0, named=True)

    def fmt_pct(r):
        return f"{r['estimate'] * 100.0:+.2f}\\%{stars_tex(r['p_value'])}"

    def fmt_pct_se(r):
        return f"({r['se'] * 100.0:.2f}\\%)"

    def fmt_fs(r):
        v = r["first_stage_dlog_w"]
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "---"
        return f"{v * 100.0:+.1f}\\%"

    def fmt_imp(r):
        v = r["implied_elasticity"]
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return "---"
        if abs(v) < 0.005:
            return "0.00"
        return f"{v:+.2f}"

    s1_bin = get_s("S1_us_only_binary_22_26")
    s1_bin_hi = get_s("S1_us_only_binary_high_h2a")
    s1_cont = get_s("S1_us_only_cont_22_26")
    s1_sku = get_s("S1_us_only_cont_sku_22_26")
    s2_fob = get_s("S2_fob_22_26")
    s2_tm = get_s("S2_terminal_22_26")
    s2_rt22 = get_s("S2_retail_nat_22_26")
    s2_rt24 = get_s("S2_retail_nat_24_26")
    s3_tm_sum = get_s("S3_terminal_east_summer_22_26")
    s3_tm_hi = get_s("S3_terminal_east_high_h2a_summer")
    s3_rt_sum = get_s("S3_retail_east_summer_22_26")
    s3_rt_se = get_s("S3_retail_se_summer_22_26")
    s4_fob = get_s("S4_fob_22_26")
    s4_tm = get_s("S4_terminal_22_26")
    s4_rt22 = get_s("S4_retail_nat_22_26")
    s4_rt24 = get_s("S4_retail_nat_24_26")
    s5_4reg = get_s("S5_bls_4reg_nonwest_22_26")
    s5_9div = get_s("S5_bls_9div_southmw_22_26")
    s5_23msa = get_s("S5_bls_23msa_nonwest_22_26")
    s5_23msa_24 = get_s("S5_bls_23msa_nonwest_24_26")
    s5_23msa_smw = get_s("S5_bls_23msa_southmw_22_26")
    s6_us_fob = get_s("S6_pure_us_bin_ams_fob_22_26")
    s6_us_tm = get_s("S6_pure_us_bin_ams_terminal_22_26")
    s6_us_rt = get_s("S6_pure_us_bin_ams_retail_price_22_26")
    s6_us_cont_rt = get_s("S6_pure_us_cut_ams_retail_price_22_26")
    s6_h2a_rt24 = get_s("S6_h2a_split_ams_retail_price_24_26")
    s6_h2a_rt50 = get_s("S6_h2a_split_us50_ams_retail_price_22_26")
    s6_h2a_tm24 = get_s("S6_h2a_split_ams_terminal_24_26")
    s6_hm_fob = get_s("S6_hand_vs_mech_ams_fob_24_26")
    s6_hm_rt = get_s("S6_hand_vs_mech_ams_retail_price_24_26")
    s6_ppi_gr = get_s("S6_bls_ppi_prod_vs_grains_24_26")
    s6_ppi_np = get_s("S6_bls_ppi_prod_vs_nonprod_24_26")
    r1_tm_bin = get_s("R1_terminal_high_h2a_binary_cut15")
    r2_tm_u75 = get_s("R2_terminal_high_h2a_us75_linear")
    r3_tm_nosw = get_s("R3_terminal_high_h2a_us75_no_swpot")
    r6_rt_nosw = get_s("R6_retail_high_h2a_us75_no_swpot")

    # 4-bin and US>=75% quartile rows
    tm_b1, tm_b2, tm_b3 = get_b("terminal_high_h2a_4bin", 1), get_b("terminal_high_h2a_4bin", 2), get_b("terminal_high_h2a_4bin", 3)
    rt_b1, rt_b2, rt_b3 = get_b("retail_high_h2a_4bin", 1), get_b("retail_high_h2a_4bin", 2), get_b("retail_high_h2a_4bin", 3)
    tm_q2, tm_q3, tm_q4 = get_b("terminal_high_h2a_us75_q4", 1), get_b("terminal_high_h2a_us75_q4", 2), get_b("terminal_high_h2a_us75_q4", 3)
    rt_q2, rt_q3, rt_q4 = get_b("retail_high_h2a_us75_q4", 1), get_b("retail_high_h2a_us75_q4", 2), get_b("retail_high_h2a_us75_q4", 3)
    s1_es24, s1_es26 = get_ses("S1_us_only_binary", 2024), get_ses("S1_us_only_binary", 2026)
    s4_es22, s4_es23, s4_es26 = get_ses("S4_retail_nat_season", 2022), get_ses("S4_retail_nat_season", 2023), get_ses("S4_retail_nat_season", 2026)
    s5_4r_19, s5_4r_26 = get_ses("S5_bls_4reg_nonwest", 2019), get_ses("S5_bls_4reg_nonwest", 2026)
    s5_msa_26 = get_ses("S5_bls_23msa_nonwest", 2026)

    # LaTeX Table 2: Simple Zero-Shift-Share Designs (S1-S5) & Nonparametric Reconciliation
    tex_simple_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Simple Zero-Shift-Share Identification Designs and Nonparametric Dose-Response Audit}",
        "\\label{tab:food_prices_simple}",
        "\\begin{threeparttable}",
        "\\small",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Identification Design \\& Tier & Direct Effect & (SE) & 1st-Stage Cut & Implied $\\hat{\\beta}$ & Obs. \\\\",
        "\\midrule",
        "\\multicolumn{6}{l}{\\textit{Panel A: Six Clean Zero-Shift-Share Designs (Direct \\% Price Effect; Negative = Treated Fell)}} \\\\",
        f"S1: Same-Hub Origin Pair (Deep-Cut vs.~Censored US) & {fmt_pct(s1_bin)} & {fmt_pct_se(s1_bin)} & {fmt_fs(s1_bin)} & {fmt_imp(s1_bin)} & {int(s1_bin['n_obs']):,} \\\\",
        f"S1: Same-Hub Origin Pair (High-H-2A US Crops) & {fmt_pct(s1_bin_hi)} & {fmt_pct_se(s1_bin_hi)} & {fmt_fs(s1_bin_hi)} & {fmt_imp(s1_bin_hi)} & {int(s1_bin_hi['n_obs']):,} \\\\",
        f"S2: 2$\\times$2 Deep-US (14 Crops) vs.~Imports (7) --- AMS FOB & {fmt_pct(s2_fob)} & {fmt_pct_se(s2_fob)} & {fmt_fs(s2_fob)} & {fmt_imp(s2_fob)} & {int(s2_fob['n_obs']):,} \\\\",
        f"S2: 2$\\times$2 Deep-US vs.~Imports --- AMS Terminal & {fmt_pct(s2_tm)} & {fmt_pct_se(s2_tm)} & {fmt_fs(s2_tm)} & {fmt_imp(s2_tm)} & {int(s2_tm['n_obs']):,} \\\\",
        f"S2: 2$\\times$2 Deep-US vs.~Imports --- AMS Retail Nat. (24--26) & {fmt_pct(s2_rt24)} & {fmt_pct_se(s2_rt24)} & {fmt_fs(s2_rt24)} & {fmt_imp(s2_rt24)} & {int(s2_rt24['n_obs']):,} \\\\",
        f"S3: East vs.~LA $\\times$ Regional Crops --- Terminal Summer & {fmt_pct(s3_tm_sum)} & {fmt_pct_se(s3_tm_sum)} & {fmt_fs(s3_tm_sum)} & {fmt_imp(s3_tm_sum)} & {int(s3_tm_sum['n_obs']):,} \\\\",
        f"S3: East vs.~LA $\\times$ High-H-2A Reg. --- Terminal Summer & {fmt_pct(s3_tm_hi)} & {fmt_pct_se(s3_tm_hi)} & {fmt_fs(s3_tm_hi)} & {fmt_imp(s3_tm_hi)} & {int(s3_tm_hi['n_obs']):,} \\\\",
        f"S3: East vs.~West $\\times$ Regional Crops --- Retail Summer & {fmt_pct(s3_rt_sum)} & {fmt_pct_se(s3_rt_sum)} & {fmt_fs(s3_rt_sum)} & {fmt_imp(s3_rt_sum)} & {int(s3_rt_sum['n_obs']):,} \\\\",
        f"S4: Season-Switching (14 Crops, +Crop$\\times$Yr) --- Terminal & {fmt_pct(s4_tm)} & {fmt_pct_se(s4_tm)} & {fmt_fs(s4_tm)} & {fmt_imp(s4_tm)} & {int(s4_tm['n_obs']):,} \\\\",
        f"S4: Season-Switching (14 Crops, +Crop$\\times$Yr) --- Retail (24--26) & {fmt_pct(s4_rt24)} & {fmt_pct_se(s4_rt24)} & {fmt_fs(s4_rt24)} & {fmt_imp(s4_rt24)} & {int(s4_rt24['n_obs']):,} \\\\",
        f"S5: Official BLS CPI-U 23-MSA DDD (NonWest vs.~West) & {fmt_pct(s5_23msa)} & {fmt_pct_se(s5_23msa)} & --- & --- & {int(s5_23msa['n_obs']):,} \\\\",
        f"S5: Official BLS CPI-U 23-MSA DDD (2024--2026) & {fmt_pct(s5_23msa_24)} & {fmt_pct_se(s5_23msa_24)} & --- & --- & {int(s5_23msa_24['n_obs']):,} \\\\",
        f"S5: BLS CPI-U 4-Region DDD [Pre-trend Confound] & {fmt_pct(s5_4reg)} & {fmt_pct_se(s5_4reg)} & --- & --- & {int(s5_4reg['n_obs']):,} \\\\",
        f"S6: Cross-Crop Deep-US-State vs.~CA/WA --- Retail Nat. & {fmt_pct(s6_us_rt)} & {fmt_pct_se(s6_us_rt)} & {fmt_fs(s6_us_rt)} & {fmt_imp(s6_us_rt)} & {int(s6_us_rt['n_obs']):,} \\\\",
        f"S6: Cross-Crop High vs.~Low H-2A (US$\\ge$50\\%) --- Retail Nat. & {fmt_pct(s6_h2a_rt50)} & {fmt_pct_se(s6_h2a_rt50)} & --- & --- & {int(s6_h2a_rt50['n_obs']):,} \\\\",
        f"S6: BLS PPI Produce (011) vs.~All Non-Produce Farm (24--26) & {fmt_pct(s6_ppi_np)} & {fmt_pct_se(s6_ppi_np)} & --- & --- & {int(s6_ppi_np['n_obs']):,} \\\\",
        "\\midrule",
        "\\multicolumn{6}{l}{\\textit{Panel B: Nonparametric 4-Bin Audit of High-H-2A Col.~3 (Ref.~= Bin~0: 96\\% Import, 0\\% to $-$3\\% Cut)}} \\\\",
        f"Terminal High-H-2A: Bin~1 ($-$3\\% to $-$10\\%, 40\\% US) & {fmt_pct(tm_b1)} & {fmt_pct_se(tm_b1)} & {tm_b1['mean_dlog_w']*100:+.1f}\\% & --- & {int(tm_b1['n_obs']):,} \\\\",
        f"Terminal High-H-2A: Bin~2 ($-$10\\% to $-$16\\%, 79\\% US) & {fmt_pct(tm_b2)} & {fmt_pct_se(tm_b2)} & {tm_b2['mean_dlog_w']*100:+.1f}\\% & --- & {int(tm_b2['n_obs']):,} \\\\",
        f"Terminal High-H-2A: Bin~3 ($< -$16\\%, 95\\% US) & {fmt_pct(tm_b3)} & {fmt_pct_se(tm_b3)} & {tm_b3['mean_dlog_w']*100:+.1f}\\% & --- & {int(tm_b3['n_obs']):,} \\\\",
        f"Terminal High-H-2A: Pure US ($\\ge$75\\%) Q4 vs.~Q1 & {fmt_pct(tm_q4)} & {fmt_pct_se(tm_q4)} & {(tm_q4['mean_dlog_w']-get_b('terminal_high_h2a_us75_q4',0)['mean_dlog_w'])*100:+.1f}\\% & --- & {int(tm_q4['n_obs']):,} \\\\",
        f"Retail High-H-2A: Bin~1 ($-$3\\% to $-$10\\%, 38\\% US) & {fmt_pct(rt_b1)} & {fmt_pct_se(rt_b1)} & {rt_b1['mean_dlog_w']*100:+.1f}\\% & --- & {int(rt_b1['n_obs']):,} \\\\",
        f"Retail High-H-2A: Bin~2 ($-$10\\% to $-$16\\%, 78\\% US) & {fmt_pct(rt_b2)} & {fmt_pct_se(rt_b2)} & {rt_b2['mean_dlog_w']*100:+.1f}\\% & --- & {int(rt_b2['n_obs']):,} \\\\",
        f"Retail High-H-2A: Bin~3 ($< -$16\\%, 96\\% US) & {fmt_pct(rt_b3)} & {fmt_pct_se(rt_b3)} & {rt_b3['mean_dlog_w']*100:+.1f}\\% & --- & {int(rt_b3['n_obs']):,} \\\\",
        f"Retail High-H-2A: Pure US ($\\ge$75\\%) Q4 vs.~Q1 & {fmt_pct(rt_q4)} & {fmt_pct_se(rt_q4)} & {(rt_q4['mean_dlog_w']-get_b('retail_high_h2a_us75_q4',0)['mean_dlog_w'])*100:+.1f}\\% & --- & {int(rt_q4['n_obs']):,} \\\\",
        "\\bottomrule",
        "\\end{tabular}",
        "\\begin{tablenotes}",
        "\\footnotesize",
        "\\item \\textit{Notes:} Panel~A reports direct post-IFR log-price changes ($\\times 100$) for six transparent, zero-shift-share designs through November 2026 (negative values indicate lower prices in more-exposed units after October 2, 2025). First-stage columns report the exact 2SLS/Wald statutory AEWR wage-cut differential on the identical fixed-effect specification and sample; implied elasticity equals direct effect divided by first-stage cut (positive = wage cut lowered prices). S4 Retail 2022--2026 ($-5.07\\%^{**}$) reflects a 2022--2023 pre-period spike ($+5.0\\%/+5.9\\%$ vs.~2025pre; 2026 is $-0.87\\%$, $p=0.67$). S5 4-Region BLS CPI-U ($-5.44\\%^{***}$) reflects a 7-year West-Coast produce inflation trend (2019 $+4.4\\%$ to 2026 $-3.5\\%$); the 23-MSA CPI-U estimate is small, but the regions it compares differ little in exposure. No design in Panel~A can distinguish zero from full pass-through of the wage savings, which is under one percent of the average farm-gate price. Panel~B decomposes the continuous Col.~3 High-H-2A estimates nonparametrically, showing that Terminal's linear slope reflects a flat step off Bin~0 (96\\% import) with zero cross-state U.S.~wage-cut gradient. $^{***}\\,p<0.01$, $^{**}\\,p<0.05$, $^{*}\\,p<0.10$.",
        "\\end{tablenotes}",
        "\\end{threeparttable}",
        "\\end{table}",
        "",
    ]
    tex_simple_path = TABLES / "table_food_prices_simple.tex"
    tex_simple_path.write_text("\n".join(tex_simple_lines))

    # Placebo summary helper
    _plac_summary = (
        plac_df.filter(pl.col("sample") == "hand_plus_placebo")
        .group_by(["tier", "spec"])
        .agg(
            pl.len().alias("n_yrs"),
            pl.col("estimate").mean().alias("mean_b"),
            pl.col("estimate").std().alias("sd_b"),
            pl.col("estimate").min().alias("min_b"),
            pl.col("estimate").max().alias("max_b"),
            (pl.col("p_value") < 0.05).sum().alias("n_p05"),
        )
        .sort(["tier", "spec"])
    )
    _pre_tbl = (
        es_df.filter(pl.col("sample") == "hand_plus_placebo", pl.col("rel_qtr") == 1)
        .select(["tier", "spec", "pretrend_wald_p", "n_obs"])
        .sort(["tier", "spec"])
    )

    # Full-pass-through bound, treatment timing and precision of the designs.
    # Everything the report says about what the estimates can show is computed here.
    def _require(name, ok, detail):
        if not ok:
            raise AssertionError(f"food_prices validation FAILED [{name}]: {detail}")
        checks.append({"check": name, "status": "passed", "detail": str(detail)})

    bound = json.loads((proc_dir / "full_pass_through_bound.json").read_text())
    fp_farm = {k: abs(v) for k, v in bound["aggregate_full_pass_through_pct"].items()}
    fp_retail = {k: abs(v) for k, v in bound["aggregate_full_pass_through_retail_pct"].items()}
    h2a_cost_share_pct = 100.0 * bound["h2a_cost_share_of_sales"]["E_main"]
    savings_b = bound["annual_wage_savings_fy2025_usd"] / 1e9
    sales_b = bound["sales_covered_usd"] / 1e9
    _require(
        "full_pass_through_bound_ordering",
        all(v < 0 for v in bound["aggregate_full_pass_through_pct"].values())
        and fp_farm["E_cap"] >= fp_farm["E_main"] >= fp_farm["E_low"],
        f"main={fp_farm['E_main']:.4f}%, low={fp_farm['E_low']:.4f}%, cap={fp_farm['E_cap']:.4f}%",
    )
    _treated_nat = (
        pl.read_parquet(proc_dir / "treated_share_state_k.parquet")
        .select(["k", "national_share"])
        .unique()
        .sort("k")
    )
    ts_k = {int(r["k"]): float(r["national_share"]) for r in _treated_nat.iter_rows(named=True)}
    ts_mean = sum(ts_k.values()) / len(ts_k)
    _require(
        "treated_share_phase_in",
        sorted(ts_k) == list(range(14)) and all(0.0 <= v <= 1.0 for v in ts_k.values()) and ts_k[13] > ts_k[0],
        f"k0={ts_k[0]:.3f}, k3={ts_k[3]:.3f}, k8={ts_k[8]:.3f}, mean={ts_mean:.3f}",
    )
    simple_ids = [
        "S1_us_only_binary_22_26", "S1_us_only_binary_high_h2a",
        "S2_fob_22_26", "S2_terminal_22_26", "S2_retail_nat_24_26",
        "S3_terminal_east_summer_22_26", "S3_terminal_east_high_h2a_summer", "S3_retail_east_summer_22_26",
        "S4_fob_22_26", "S4_terminal_22_26", "S4_retail_nat_24_26",
        "S5_bls_23msa_nonwest_22_26", "S5_bls_23msa_nonwest_24_26", "S5_bls_4reg_nonwest_22_26",
        "S6_pure_us_bin_ams_fob_22_26", "S6_pure_us_bin_ams_terminal_22_26", "S6_pure_us_bin_ams_retail_price_22_26",
        "S6_h2a_split_ams_retail_price_24_26", "S6_h2a_split_us50_ams_retail_price_22_26",
        "S6_hand_vs_mech_ams_retail_price_24_26", "S6_bls_ppi_prod_vs_nonprod_24_26",
    ]
    _simple_se = [get_s(_d)["se"] * 100.0 for _d in simple_ids]
    se_min, se_max = min(_simple_se), max(_simple_se)
    _require(
        "design_se_exceeds_full_pass_through",
        se_min > fp_farm["E_main"],
        f"smallest design SE {se_min:.3f}% vs full pass-through {fp_farm['E_main']:.3f}%",
    )
    # Statutory cut embodied in each Census region's produce sourcing.
    _bls_dose = {
        r["area_or_group_code"]: 100.0 * r["dose"]
        for r in pl.read_parquet(proc_dir / "exposure_bls_region_crop_month.parquet")
        .filter(pl.col("crop_class").is_in(["hand_harvested", "import_placebo"]))
        .group_by("area_or_group_code")
        .agg(
            (
                (pl.col("dest_dlog_w_us_s1") * pl.col("sourcing_quotes_19_24")).sum()
                / pl.col("sourcing_quotes_19_24").sum()
            ).alias("dose")
        )
        .iter_rows(named=True)
    }
    _require("bls_region_exposure_four_regions", sorted(_bls_dose) == ["0100", "0200", "0300", "0400"], sorted(_bls_dose))
    bls_west = _bls_dose["0400"]
    _bls_other = [v for k, v in _bls_dose.items() if k != "0400"]
    bls_other_lo, bls_other_hi = max(_bls_other), min(_bls_other)
    _plac_nat = _plac_summary.filter(pl.col("spec").is_in(["col1_national", "col2_within_crop_seasonal"]))
    plac_rej, plac_tot = int(_plac_nat["n_p05"].sum()), int(_plac_nat["n_yrs"].sum())

    # Integrated Markdown Report
    md_lines = [
        "# Downstream Food and Specialty-Crop Price Pass-Through of the H-2A AEWR (2004–2026)",
        "",
        f"Generated: `{dt.datetime.now(dt.UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}`  ",
        "Branch: `code/designs/food_prices/` (100% public USDA AMS MyMarketNews + BLS Public Data API v2).",
        "",
        "## Executive Summary",
        "",
        "1. **Primary Finding — Six Zero-Shift-Share Designs (`S1`–`S6`) Detect No Short-Run Price Change and Cannot Distinguish Zero From Full Pass-Through**:",
        f"   - Full pass-through of the wage savings would lower the average farm-gate price of vegetables and fruit by `{fp_farm['E_main']:.2f}%` (`{fp_farm['E_low']:.2f}%` to `{fp_farm['E_alt']:.2f}%` across H-2A-share measures; `{fp_farm['E_cap']:.2f}%` if every hired and contract worker were repriced) and the retail price by about `{fp_retail['E_main']:.2f}%` at an assumed 30% farm share (`full_pass_through_bound.json`). Standard errors of the designs in the table below run from `{se_min:.2f}%` to `{se_max:.2f}%`, each larger than the full-pass-through effect, so none of these designs can distinguish zero from full pass-through. The estimates rule out large price changes; they do not establish that pass-through is zero.",
        f"   - The rule did not bind in October 2025: job orders received before October 2 kept their old wage. The share of active certified H-2A workers on post-rule orders was `{ts_k[0]:.2f}` in October 2025, `{ts_k[3]:.2f}` in January 2026, `{ts_k[5]:.2f}` in March and `{ts_k[8]:.2f}` in June (`treated_share_state_k.parquet`). It averages `{ts_mean:.2f}` over the 14 months (October 2025–November 2026) that every design below treats as fully post-rule, which biases the estimates toward zero.",
        f"   - Clustered standard errors understate the noise in the national and within-crop specifications: pseudo-events on October 2 of 2016–2023 reject at the 5% level in `{plac_rej}` of `{plac_tot}` specification-years (placebo table below). A placebo-based power screen and further exploratory designs are in `explorations/price_effects/REPORT.md`.",
        f"   - **S1 — Exact Same-Hub, Same-Crop, Same-Month Origin-Pair DiD (`AMS Terminal`, `119,032` U.S. obs, zero shift-share)**: Comparing crates from Deep-Cut U.S. states (`<= -18%`: GA, SC, NC, TX, MI, PA, NJ, VA, etc.) vs. Censored U.S. states (CA, WA, OR, FL, AZ, NY) arriving in the exact same wholesale hub in the exact same month gives **`{s1_bin['estimate']*100:+.2f}%`** (SE `{s1_bin['se']*100:.2f}%`, p=`{s1_bin['p_value']:.3f}`, first-stage cut `{s1_bin['first_stage_dlog_w']*100:+.1f}%`, implied elasticity `{s1_bin['implied_elasticity']:+.2f}`); High-H-2A US-only gives **`{s1_bin_hi['estimate']*100:+.2f}%`** (SE `{s1_bin_hi['se']*100:.2f}%`, p=`{s1_bin_hi['p_value']:.3f}`); continuous US-only gives **`{s1_cont['estimate']:+.3f}`** (SE `{s1_cont['se']:.3f}`, p=`{s1_cont['p_value']:.3f}`; exact-SKU match **`{s1_sku['estimate']:+.3f}`**, SE `{s1_sku['se']:.3f}`). *(Event study shows a `{s1_es24['estimate']*100:+.2f}%` pre-IFR spike in 2024 vs. 2025 Jan–Sep, while 2026 Jan–Nov is **`{s1_es26['estimate']*100:+.2f}%`**, SE `{s1_es26['se']*100:.2f}%`, p=`{s1_es26['p_value']:.3f}`.)* This design tests whether one price holds for the same item in the same hub. It is expected to be zero under any pass-through rate, because a cost change at one origin cannot appear as an origin-specific price in an integrated market. It does not measure pass-through.",
        f"   - **S2 — Binary 2×2 DiD (14 Deep-Cut U.S. Crops vs. 7 Pure Import Placebos)**: No detectable effect across every tier (`AMS FOB {s2_fob['estimate']*100:+.2f}%`, p=`{s2_fob['p_value']:.3f}`; `AMS Terminal {s2_tm['estimate']*100:+.2f}%`, p=`{s2_tm['p_value']:.3f}`; `AMS FVWRETAIL Nat` `{s2_rt22['estimate']*100:+.2f}%` in 2022–26 [p=`{s2_rt22['p_value']:.3f}`] and **`{s2_rt24['estimate']*100:+.2f}%`** in 2024–26 [SE `{s2_rt24['se']*100:.2f}%`, p=`{s2_rt24['p_value']:.3f}`]).",
        f"   - **S3 — Binary East-vs.-West × Regional-Summer-Crop Triple-Diff (`DDD`, zero shift-share)**: Comparing Eastern/SE/Midwest hubs/regions vs. West across 14 regionally grown Eastern summer crops vs. 13 national CA/import control crops gives **`{s3_tm_sum['estimate']*100:+.2f}%`** in Terminal summer (SE `{s3_tm_sum['se']*100:.2f}%`, p=`{s3_tm_sum['p_value']:.3f}`; High-H-2A regional summer **`{s3_tm_hi['estimate']*100:+.2f}%`**, p=`{s3_tm_hi['p_value']:.3f}`) and **`{s3_rt_sum['estimate']*100:+.2f}%`** in Retail summer (SE `{s3_rt_sum['se']*100:.2f}%`, p=`{s3_rt_sum['p_value']:.3f}`; SE vs. SW/NW **`{s3_rt_se['estimate']*100:+.2f}%`**, p=`{s3_rt_se['p_value']:.3f}`).",
        f"   - **S4 — Binary Within-Crop Season-Switching DiD (14 Hand-Harvested Crops, U.S. `>=65%` vs. Import `<=35%`, `+ Crop × Year` FE)**: `AMS FOB {s4_fob['estimate']*100:+.2f}%` (p=`{s4_fob['p_value']:.3f}`), `AMS Terminal {s4_tm['estimate']*100:+.2f}%` (p=`{s4_tm['p_value']:.3f}`). While `AMS Retail Nat` yields `{s4_rt22['estimate']*100:+.2f}%` (p=`{s4_rt22['p_value']:.3f}`) over 2022–2026, the annual event study reveals a 2022–2023 pre-period spike (`2022 {s4_es22['estimate']*100:+.1f}%`, `2023 {s4_es23['estimate']*100:+.1f}%`, `2026 {s4_es26['estimate']*100:+.2f}%`, p=`{s4_es26['p_value']:.3f}`), and the tight 2024–2026 window is **`{s4_rt24['estimate']*100:+.2f}%`** (SE `{s4_rt24['se']*100:.2f}%`, p=`{s4_rt24['p_value']:.3f}`).",
        f"   - **S5 — Pure Official BLS CPI-U Regional & 23-MSA Triple-Diff (`SAF113` Produce vs. Non-Produce Food-at-Home, zero AMS)**: Across **23 official BLS CPI-U MSAs**, the 2022–2025 event-study coefficients are small and the post-IFR estimate is **`{s5_23msa['estimate']*100:+.2f}%`** (SE `{s5_23msa['se']*100:.2f}%`, p=`{s5_23msa['p_value']:.3f}`; South/MW vs. West `{s5_23msa_smw['estimate']*100:+.2f}%`, p=`{s5_23msa_smw['p_value']:.3f}`; 2024–2026 **`{s5_23msa_24['estimate']*100:+.2f}%`**, SE `{s5_23msa_24['se']*100:.2f}%`, p=`{s5_23msa_24['p_value']:.3f}`; 2026 event-study point **`{s5_msa_26['estimate']*100:+.2f}%`**, SE `{s5_msa_26['se']*100:.2f}%`). By contrast, the apparent `{s5_4reg['estimate']*100:+.2f}%` (`p < 0.001`) in 4 Census Regions (and `{s5_9div['estimate']*100:+.2f}%` in 9 Divisions) is a **7-year monotone West-Coast produce inflation trend** (`2019 {s5_4r_19['estimate']*100:+.1f}%` declining smoothly to `2026 {s5_4r_26['estimate']*100:+.1f}%`, driven by LA/SF/Seattle/Hawaii produce CPI). The regions barely differ in exposure: the quote-weighted statutory cut embodied in produce sourcing is `{bls_west:.1f}%` in the West and `{bls_other_lo:.1f}%` to `{bls_other_hi:.1f}%` in the other three Census regions (`exposure_bls_region_crop_month.parquet`), so this comparison would show little even under full pass-through.",
        "2. **Crucial Methodological Reconciliation — Why Continuous Linear `Col. 3` Yielded `+0.362***` on High-H-2A Terminal Crops**:",
        f"   - In continuous linear shift-share regressions (`Col. 3`, absorbing `Unit × Month + Crop × YM + Dest × YM` FE), splitting the 43 hand-harvested crops at the median FY2019–2024 direct H-2A payroll cost share yields **`{h_tm_hi['estimate']:+.3f}`** (SE `{h_tm_hi['se']:.3f}`, p=`{h_tm_hi['p_value']:.4f}`) in Wholesale Terminal and **`{h_rt_hi['estimate']:+.3f}`** (SE `{h_rt_hi['se']:.3f}`, p=`{h_rt_hi['p_value']:.4f}`) in Retail `FVWRETAIL` (vs. `{h_tm_lo['estimate']:+.3f}` / `{h_rt_lo['estimate']:+.3f}` in Low-H-2A crops), passing linear LOO and Terminal placebos (rank 1/9).",
        f"   - **However, the nonparametric 4-bin dose-response audit (`simple_designs_binscatter.csv`, Fig. 4C–D) exposes why the linear Terminal slope is misleading**: relative to `Bin 0` (96%-imported hub-crop-months, `0% to -3%` dose), Terminal prices fall immediately at `Bin 1` (`40% US`, `-6.9%` cut: **`{tm_b1['estimate']*100:+.2f}%`**, p=`{tm_b1['p_value']:.4f}`) and then stay **completely flat** across `Bin 2` (`79% US`, `-13.5%` cut: **`{tm_b2['estimate']*100:+.2f}%`**, p=`{tm_b2['p_value']:.4f}`) and `Bin 3` (`95% US`, `-19.5%` cut: **`{tm_b3['estimate']*100:+.2f}%`**, p=`{tm_b3['p_value']:.4f}`). A simple binary split at `-15%` yields **`{r1_tm_bin['estimate']*100:+.2f}%`** (SE `{r1_tm_bin['se']*100:.2f}%`, p=`{r1_tm_bin['p_value']:.3f}`), and restricting strictly to pure U.S.-sourced observations (`US >= 75%`) produces **flat/wrong-signed quartiles** (`Q1: 0.00%`, `Q2: {tm_q2['estimate']*100:+.2f}%`, `Q3: {tm_q3['estimate']*100:+.2f}%`, `Q4: {tm_q4['estimate']*100:+.2f}%`, p=`{tm_q4['p_value']:.3f}`), while the linear `US >= 75%` slope (`{r2_tm_u75['estimate']:+.3f}`) is halved to `{r3_tm_nosw['estimate']:+.3f}` (p=`{r3_tm_nosw['p_value']:.3f}`) simply by dropping `Sweet_Potatoes` (`-38%` cut leverage).",
        f"   - **Economic interpretation**: A flat `+4.5%` relative price jump concentrated exclusively in `96%`-imported hub-crop-months (`Bin 0`) with zero gradient across U.S. wage-cut intensity (`-7%` to `-20%`) matches **2025–2026 U.S. import trade shocks** (notably the 17.09% Mexican fresh-tomato antidumping duty reimposed July 2025 and tariff disruptions) rather than an AEWR wage-cut pass-through. In Retail `FVWRETAIL` High-H-2A `Col. 3`, the 4-bin profile is smoother (`Bin 1: {rt_b1['estimate']*100:+.2f}%`, `Bin 2: {rt_b2['estimate']*100:+.2f}%`, `Bin 3: {rt_b3['estimate']*100:+.2f}%`, p=`{rt_b3['p_value']:.3f}`), but pure `US >= 75%` quartiles are flat through `Q3` (`{rt_q2['estimate']*100:+.2f}%`, `{rt_q3['estimate']*100:+.2f}%`, `Q4: {rt_q4['estimate']*100:+.2f}%` [p=`{rt_q4['p_value']:.3f}`]), dropping `Sweet_Potatoes` renders linear `US >= 75%` insignificant (`{r6_rt_nosw['estimate']:+.3f}`, p=`{r6_rt_nosw['p_value']:.3f}`), and 5-region retail placebos have `3/8` significant historical draws (rank `3/9`).",
        "3. **Full Continuous Shift-Share Ladder (`main_elasticities.csv`, All 50 Hand-Harvested + Import Crops)**:",
        f"   - **Wholesale Terminal 10 Hubs (`Col. 3`)**: `{r_tm_c3['estimate']:+.3f}` (SE `{r_tm_c3['se']:.3f}`, p=`{r_tm_c3['p_value']:.3f}`, 95% CI `[{r_tm_c3['ci95_lo']:+.3f}, {r_tm_c3['ci95_hi']:+.3f}]`; `+ dest_us_share` `{r_tm_c3u['estimate']:+.3f}`; `2024–2026` `{r_tm_c3_24['estimate']:+.3f}`; H-2A Skill-I `all_crops` `{r_tm_c3_h2a['estimate']:+.3f}`, p=`{r_tm_c3_h2a['p_value']:.3f}`).",
        f"   - **Retail `FVWRETAIL` (`Col. 3` 5 Regions / `Col. 2` Nat.)**: Col. 3 `{r_rt_c3['estimate']:+.3f}` (SE `{r_rt_c3['se']:.3f}`, p=`{r_rt_c3['p_value']:.3f}`; `+ dest_us_share` `{r_rt_c3u['estimate']:+.3f}`, p=`{r_rt_c3u['p_value']:.3f}`; `2024–2026` `{r_rt_c3_24['estimate']:+.3f}`); Col. 2 Nat. `{r_rt_c2['estimate']:+.3f}` (SE `{r_rt_c2['se']:.3f}`).",
        f"   - **Farm Gate & Official BLS Benchmarks**: `AMS FOB` Col. 1 `{r_fob_c1['estimate']:+.3f}` (SE `{r_fob_c1['se']:.3f}`), `AMS FOB Origin-State US-only` `{r_fob_orig['estimate']:+.3f}` (SE `{r_fob_orig['se']:.3f}`), `BLS PPI` `{r_ppi_c1['estimate']:+.3f}` (SE `{r_ppi_c1['se']:.3f}`), `BLS Average Price` `{r_ap_c1['estimate']:+.3f}` (SE `{r_ap_c1['se']:.3f}`), `BLS CPI-U` Col. 1 `{r_cpi_c1['estimate']:+.3f}` (SE `{r_cpi_c1['se']:.3f}`).",
        "4. **Aggregate 2025–2026 Context & Economic Takeaway**:",
        f"   - In aggregate, produce prices did not fall after October 2, 2025 (`fig_food_prices_h2a_heterogeneity_and_2025.pdf`, Panel A). That is not evidence against pass-through. Estimated annual wage savings are `${savings_b:.2f}B` at FY2025 H-2A payroll and `π = 0.6229`, against `${sales_b:.1f}B` of vegetable and fruit farm sales in the 2022 Census of Agriculture; H-2A labor is `{h2a_cost_share_pct:.1f}%` of the average farm-gate dollar, and full pass-through is the `{fp_farm['E_main']:.2f}%` average farm-gate change above. An effect of that size cannot be read from aggregate price levels. Incidence between farms and consumers is not identified by this branch; the fixed-output-price benchmark in `welfare_bounds.md` is a maintained assumption.",
        "5. **Three Additional Empirical Pitfalls Diagnosed and Eliminated**:",
        "   - *2022–2023 Idaho Potato Drought Spike*: Including `mechanized` crops (`Potatoes`, `Carrots`, `Onions_Dry`) in 2022–2026 Col. 1 creates a spurious `+1.03` FOB / `+2.78` mechanized slope from Idaho potatoes crashing -40% in 2024 (before the IFR); restricting to `2024–2026` gives `+0.005` (`p = 0.996`).",
        f"   - *Secular US-vs-Import Price Drift (2010–2025Q3 FLS Era)*: An apparent monotonic pass-through ladder (`FOB {rf_fob_c2['estimate']:+.3f}` -> `Terminal {rf_tm_c2['estimate']:+.3f}` -> `Retail {rf_rt_c2['estimate']:+.3f}`) vanishes (`FOB {rf_fob_ctrl['estimate']:+.3f}`, `Terminal {rf_tm_ctrl['estimate']:+.3f}`, `Retail {rf_rt_ctrl['estimate']:+.3f}`, all `p >= 0.30`) once `i(year, us_share_19_24)` absorbs aggregate US-vs-Mexico relative price drift.",
        "   - *2025 AMS Movement Reporting Discontinuations*: USDA AMS stopped reporting domestic truck movement for Citrus (`Oranges`, `Lemons`, `Tangerines`, `Grapefruit`), `Carrots`, `Kiwifruit`, and National Rail (`slug 3282`) in Apr–Sep 2025. Filtering to balanced truck/air/boat reporters with `post × us_share` eliminates the artificial domestic-share drop (`domestic_share` `{:+.3f}`, SE `{:.3f}`, p=`{:.3f}`; origin-state share of US volume `{:+.3f}`, SE `{:.3f}`).".format(
            mv_dom_u["estimate"], mv_dom_u["se"], mv_dom_u["p_value"], mv_st_sh["estimate"], mv_st_sh["se"]
        ),
        "",
        "## Simple Zero-Shift-Share Designs Summary (`simple_designs_estimates.csv`)",
        "",
        "| Design | Tier | Window | Direct Effect (%) | SE (%) | $p$-val | 1st-Stage Cut | Implied $\\hat{\\beta}$ | Obs. |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _did in simple_ids:
        _r = get_s(_did)
        _fs = "---" if (_r["first_stage_dlog_w"] is None or math.isnan(_r["first_stage_dlog_w"])) else f"{_r['first_stage_dlog_w']*100:+.1f}%"
        _ie = "---" if (_r["implied_elasticity"] is None or math.isnan(_r["implied_elasticity"])) else f"{_r['implied_elasticity']:+.2f}"
        md_lines.append(
            f"| {_r['label']} | `{_r['tier']}` | `{_r['window']}` | {_r['estimate']*100:+.2f}% | {_r['se']*100:.2f}% | {_r['p_value']:.3f} | {_fs} | {_ie} | {int(_r['n_obs']):,} |"
        )

    md_lines.extend(
        [
            "",
            "## Historical October-2 Placebo Audit (2016–2023, `hand_plus_placebo`)",
            "",
            "| Tier | Specification | Placebo Years | Mean $\\hat{\\beta}$ | SD $\\hat{\\beta}$ | Range | Sig. ($p<0.05$) |",
            "| --- | --- | ---: | ---: | ---: | --- | ---: |",
        ]
    )
    for _r in _plac_summary.iter_rows(named=True):
        md_lines.append(
            f"| `{_r['tier']}` | `{_r['spec']}` | {_r['n_yrs']} | {_r['mean_b']:+.3f} | {_r['sd_b']:.3f} | [{_r['min_b']:+.3f}, {_r['max_b']:+.3f}] | {_r['n_p05']}/{_r['n_yrs']} |"
        )

    md_lines.extend(
        [
            "",
            "## Event-Study Pre-Trend Wald Tests (`2023Q4–2024Q3` vs. `2024Q4–2025Q3` Baseline Year)",
            "",
            "| Tier | Specification | Joint Pre-Trend Wald $p$ | Observations |",
            "| --- | --- | ---: | ---: |",
        ]
    )
    for _r in _pre_tbl.iter_rows(named=True):
        md_lines.append(
            f"| `{_r['tier']}` | `{_r['spec']}` | {_r['pretrend_wald_p']:.3f} | {int(_r['n_obs']):,} |"
        )

    md_lines.extend(
        [
            "",
            "## Validation Summary",
            "",
            f"- All **{len(checks)}** automated structural, canonical string-FIPS, uniqueness, non-collinearity, and independent Python OLS spot-check assertions passed.",
            f"- Artifacts generated: `{tex_simple_path.relative_to(ROOT)}`, `{tex_path.relative_to(ROOT)}`, `{fig1_pdf.relative_to(ROOT)}`, `{fig2_pdf.relative_to(ROOT)}`, `{fig3_pdf.relative_to(ROOT)}`, `{fig4_pdf.relative_to(ROOT)}`, and CSV ledgers under `outputs/tables/food_prices/`.",
            "",
        ]
    )
    report_path = REPORTS / "food_prices.md"
    report_path.write_text("\n".join(md_lines))

    # --- 4. Programmatic BEA CAINC45 Farm-Margin Context & Claude Manuscript Handoff ---
    _cyp = pl.read_parquet(PROCESSED / "county_year_panel.parquet")
    _bea_yrs = (
        _cyp.filter(pl.col("farm_cashandinc").is_not_null() & pl.col("farm_prodexp").is_not_null())
        .group_by("year")
        .len()
        .filter(pl.col("len") > 2500)
        .sort("year", descending=True)
        .head(5)["year"]
        .to_list()
    )
    _bea_sub = _cyp.filter(
        pl.col("year").is_in(_bea_yrs),
        pl.col("farm_cashandinc") > 0,
        pl.col("farm_prodexp").is_not_null(),
    )
    _bea_cty = (
        _bea_sub.group_by(["county_fips", "state_fips"])
        .agg(
            pl.col("farm_cashandinc").sum().alias("rev"),
            pl.col("farm_prodexp").sum().alias("exp"),
            pl.col("farm_laborexpense").sum().alias("labor"),
            pl.col("farm_govpayments").sum().alias("gov"),
            pl.col("man_hours_certified_start_year").fill_null(0).sum().alias("h2a_hrs"),
            pl.col("aewr").mean().alias("aewr_avg"),
        )
        .with_columns(
            ((pl.col("rev") - pl.col("exp")) / pl.col("rev") * 100.0).alias("margin_pct"),
            (pl.col("h2a_hrs") * pl.col("aewr_avg") / 1000.0).alias("h2a_pay_k"),
        )
        .with_columns(
            pl.when(pl.col("labor") > 0)
            .then(pl.col("h2a_pay_k") / pl.col("labor") * 100.0)
            .otherwise(0.0)
            .alias("h2a_lab_pct"),
        )
        .sort("h2a_hrs", descending=True)
    )

    def _bea_stats(df_g):
        _rev = float(df_g["rev"].sum())
        _exp = float(df_g["exp"].sum())
        _gov = float(df_g["gov"].sum())
        _lab = float(df_g["labor"].sum())
        _h2a = float(df_g["h2a_pay_k"].sum())
        _net = _rev - _exp
        return {
            "n": df_g.height,
            "mgn": _net / _rev * 100.0,
            "mgn_exgov": (_rev - _gov - _exp) / (_rev - _gov) * 100.0,
            "med_mgn": float(df_g["margin_pct"].median()),
            "lab_rev": _lab / _rev * 100.0,
            "h2a_rev": _h2a / _rev * 100.0,
            "h2a_net": _h2a / _net * 100.0,
            "pct_lt10": df_g.filter(pl.col("margin_pct") < 10.0).height / df_g.height * 100.0,
        }

    _bea_all = _bea_stats(_bea_cty)
    _bea_t30 = _bea_stats(_bea_cty.head(30))
    _bea_int25 = _bea_stats(_bea_cty.filter((pl.col("h2a_lab_pct") >= 25.0) & (pl.col("h2a_hrs") >= 5e5)))
    _bea_int50 = _bea_stats(_bea_cty.filter((pl.col("h2a_lab_pct") >= 50.0) & (pl.col("h2a_hrs") >= 5e5)))

    handoff_lines = [
        "# Food-Prices & Consumer-Incidence Manuscript Handoff (For Claude)",
        "",
        f"Generated programmatically by `code/designs/food_prices/03_validate_and_report.py` on `{dt.datetime.now(dt.UTC).strftime('%Y-%m-%d %H:%M:%S UTC')}`.",
        "Estimates in Section 2 are read from `outputs/tables/food_prices/*.csv`; the bound and timing figures are read from `data/processed/food_prices/full_pass_through_bound.json` and `treated_share_state_k.parquet`. Numbers quoted from other reports (`policy_2025`, `welfare_bounds`) and from the literature are typed in this script, not computed, and the literature citations have not been verified. Regenerate via `./scripts/run_food_prices.sh`.",
        "",
        "---",
        "",
        "## 1. Core Thesis & Positioning Against the 2022–2026 Minimum Wage Literature",
        "",
        "### What the Evidence Supports",
        "This branch bounds, but does not estimate, the consumer side of the AEWR paper (`AEWR -> Offered Wages -> Program Usage -> Consumer Food Prices -> Welfare`):",
        "",
        "1. **First stage bites (`policy_2025`):** Following the October 2, 2025 Interim Final Rule (IFR), continuing H-2A filers reduce offered wages by **`0.623`** per statutory dollar (95% CI `[0.422, 0.824]`, `p = 1.3e-7`, flat `2024`/`2025` pre-trends). *(Guardrail: `0.623` reflects the U.S. Skill-I statutory dose and does not separate Skill-I vs. Skill-II classification or the H-2A housing ACA deduction; see `outputs/reports/policy_2025.md`.)*",
        "2. **Short-run quantities show no detectable change, with wide intervals:** Certified H-2A hours (`policy_2025` Track 1 PPML elasticity `-0.078`, 95% CI `[-0.598, +0.443]`) and balanced domestic produce shipments (`AMS Movement` origin-state share of U.S. volume `{:+.3f}`, SE `{:.3f}`, `p = {:.3f}`; national domestic share `{:+.3f}`, SE `{:.3f}`, `p = {:.3f}`) show no detectable expansion through November 2026; the intervals do not rule out sizable responses.".format(
            mv_st_sh["estimate"], mv_st_sh["se"], mv_st_sh["p_value"],
            mv_dom_u["estimate"], mv_dom_u["se"], mv_dom_u["p_value"],
        ),
        f"3. **No price change is detected, and none could be:** full pass-through of the wage savings is `{fp_farm['E_main']:.2f}%` at the farm gate (`{fp_farm['E_low']:.2f}%` to `{fp_farm['E_alt']:.2f}%` across H-2A-share measures; `{fp_farm['E_cap']:.2f}%` if every hired and contract worker were repriced) and about `{fp_retail['E_main']:.2f}%` at retail, while standard errors of the six designs run from `{se_min:.2f}%` to `{se_max:.2f}%`. The designs rule out large price changes. They cannot distinguish zero from full pass-through.",
        f"4. **Welfare implication:** incidence between farm profits and consumers is not identified. Consumers' share of the wage savings (`${savings_b:.2f}B/yr` at FY2025 H-2A payroll and `π = 0.6229`) could be anywhere from none to all. The fixed-output-price benchmark in `welfare_bounds.md` (`dΠ/da = -X(a)`, `ΔCS = 0`) is a maintained assumption that the price evidence neither supports nor rejects. What the bound does establish is that the consumer stake is small: at most `{fp_farm['E_main']:.2f}%` of farm-gate value on the main cost-share measure.",
        "",
        "### Positioning Against the 2022–2026 Literature",
        "- **Non-tradable services vs. tradable agriculture (`Rao & Risch 2026 QJE`; `Clemens, Edwards & Strain / Meer 2025/2026 NBER`; `Ashenfelter & Jurajda 2022 JOLE`; `Renkin, Montialoux & Siegenthaler 2022 REStat`; `Leung 2021 REStat`; `Pérez Pérez 2026`):**",
        "  - In non-tradable local services (fast food, local retail), independent businesses absorb minimum wages with ~0 profit loss and ~0 layoffs by passing costs into local output prices (`Rao & Risch 2026 QJE`; CA `$20` fast-food AB 1228 shock in `Clemens et al. 2025/2026`). Even in `Renkin et al. (2022 REStat)`, full pass-through of local grocery-store wages implies a headline retail elasticity of only `~0.036` (`0.36%` per `10%` MW hike) due to modest labor cost shares; `Pérez Pérez (2026)`'s meta-analysis places typical price elasticities at `0.03–0.11` (`0.3–1.1%` per `10%` hike), lowest in tradable/broad goods.",
        f"  - **Possible contribution:** The Oct. 2, 2025 AEWR cut is a wage-floor change in a tradable, import-competing sector (`Dube & Lindner 2024 Handbook of Labor Economics Vol. 5` / NBER WP 32878 is cited for tradability as a fault line; unverified). H-2A labor is `{h2a_cost_share_pct:.1f}%` of the average vegetable and fruit farm-gate dollar (`full_pass_through_bound.json`), so even full pass-through is small. `S1` shows that one price holds within a hub, which means an origin-specific cost change cannot appear as an origin-specific price; it does not show that the market price is unaffected. Whether farms pass AEWR changes on to buyers is not established here.",
        "- **Pure redistribution vs. efficiency (`Berger, Herkenhoff & Mongey 2025 Econometrica`):**",
        "  - `Berger et al. (2025)` show theoretically that even under employer oligopsony, wage-floor welfare effects are overwhelmingly **redistribution rather than efficiency gains**. The evidence here is consistent with that view but does not confirm it: the wage move is measured (`0.623`), while the quantity and price responses are too imprecise to separate redistribution from pass-through.",
        "- **Contrast with `Wang, Adjemian & Kostandini` (UGA working paper, 2006–2024 Nielsen scanner data):**",
        "  - Their LP-DiD regresses *local county* grocery prices (`2006–2024`, pre-IFR) on `2002 county migrant share × regional AEWR`, which assumes local farm shocks transmit into *local* county grocery aisles rather than tracking interstate origin-to-destination shipping flows and can absorb local demand (`Leung 2021`) or regional CPI trends (like our exposed 7-year West-Coast CPI trend in `S5`). Our 100%-public AMS + BLS branch explicitly maps origin-to-destination produce flows and evaluates the October 2, 2025 IFR through November 2026.",
        "- **Why diesel/fertilizer shocks visibly move produce prices while an AEWR change of this size would not (figures in this list are typed, not computed, and unverified unless marked):**",
        "  1. Global `100%` coverage (hits U.S. H-2A, non-H-2A, Mexico/Peru/Chile simultaneously) vs. `~10–15%` domestic-only H-2A subset;",
        "  2. Diesel hits downstream freight, cold storage, and petroleum packaging (`~70%` of the retail dollar) for 100% of domestic + imported produce;",
        f"  3. A much larger aggregate cost shock (2021–2022 diesel `+70–100%`, fertilizer `+100–200%`) than the Oct. 2025 AEWR cut, whose full pass-through is `{fp_farm['E_main']:.2f}%` of vegetable and fruit farm-gate value (computed);",
        "  4. Short-run harvest-capacity kink (upward input spikes cut fertilizer yields / marginal acres immediately; downward harvest-wage cuts cannot put extra fruit on existing perennial trees in Year 1).",
        "- **Short-run vs. long-run distinction (do NOT claim farms can absorb arbitrary AEWR hikes forever):**",
        f"  - In BEA `CAINC45` (`{min(_bea_yrs)}–{max(_bea_yrs)}` 5-year avg, before unpaid operator labor), the **Top 30 H-2A counties** earn strong aggregate cash margins (`{_bea_t30['mgn']:.1f}%`, ex-gov `{_bea_t30['mgn_exgov']:.1f}%`, H-2A payroll = `{_bea_t30['h2a_net']:.1f}%` of net income), explaining why mega-scale coastal growers (Monterey, Yakima, Yuma) can absorb moderate short-run swings. However, across **{_bea_int25['n']} H-2A-intensive counties (`>=25%` of labor from H-2A)**, ex-gov margin is `{_bea_int25['mgn_exgov']:.1f}%`, `{_bea_int25['pct_lt10']:.1f}%` of counties earn `<10%`, and **H-2A payroll equals `{_bea_int25['h2a_net']:.1f}%` of net farm income** (`{_bea_int50['h2a_net']:.1f}%` in the {_bea_int50['n']} extreme `>=50%` counties). Over a 5–10 year horizon, large permanent AEWR hikes hit the `Π < 0` exit wall and push production toward imports, mechanization, or consolidation (`Dustmann et al. 2022 QJE`; `Rao & Risch 2026 QJE`), rather than raising grocery prices.",
        "",
        "---",
        "",
        "## 2. Verified Empirical Ledger (All Numbers Programmatically Traced)",
        "",
        "### A. Six Clean Zero-Shift-Share Designs (`outputs/tables/food_prices/simple_designs_estimates.csv`; Table `tab:food_prices_simple`, Fig. `fig_food_prices_simple_designs.pdf`)",
        "*(Direct % effect = post-IFR log-price change × 100; negative = treated fell after Oct. 2, 2025. Implied elasticity = direct effect / exact 2SLS first-stage statutory cut; positive = cut lowered prices.)*",
        "",
        "| Design | Tier & Sample | Direct Effect (SE) | $p$ | 1st-Stage Cut | Implied $\\hat{\\beta}$ | Obs. | Audit Status |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        f"| **S1: Same-Hub Origin Pair** (`Deep-Cut <= -18%` vs. `Censored` U.S.) | AMS Terminal, U.S.-only (`22–26`) | `{s1_bin['estimate']*100:+.2f}%` (`{s1_bin['se']*100:.2f}%`) | `{s1_bin['p_value']:.3f}` | `{s1_bin['first_stage_dlog_w']*100:+.1f}%` | `{s1_bin['implied_elasticity']:+.2f}` | `{int(s1_bin['n_obs']):,}` | No detectable effect (`2026` vs. `25pre`: `{s1_es26['estimate']*100:+.2f}%`, `p={s1_es26['p_value']:.2f}`); Law of One Price |",
        f"| **S1: Same-Hub Origin Pair** (High-H-2A U.S.) | AMS Terminal, 22 crops (`22–26`) | `{s1_bin_hi['estimate']*100:+.2f}%` (`{s1_bin_hi['se']*100:.2f}%`) | `{s1_bin_hi['p_value']:.3f}` | `{s1_bin_hi['first_stage_dlog_w']*100:+.1f}%` | `{s1_bin_hi['implied_elasticity']:+.2f}` | `{int(s1_bin_hi['n_obs']):,}` | No detectable effect; exact-SKU cont. `{s1_sku['estimate']:+.3f}` (`SE {s1_sku['se']:.3f}`) |",
        f"| **S2: $2\\times 2$ Deep-US (14) vs. Imports (7)** | AMS FOB (`22–26`) | `{s2_fob['estimate']*100:+.2f}%` (`{s2_fob['se']*100:.2f}%`) | `{s2_fob['p_value']:.3f}` | `{s2_fob['first_stage_dlog_w']*100:+.1f}%` | `{s2_fob['implied_elasticity']:+.2f}` | `{int(s2_fob['n_obs']):,}` | No detectable effect |",
        f"| **S2: $2\\times 2$ Deep-US vs. Imports** | AMS Terminal (`22–26`) | `{s2_tm['estimate']*100:+.2f}%` (`{s2_tm['se']*100:.2f}%`) | `{s2_tm['p_value']:.3f}` | `{s2_tm['first_stage_dlog_w']*100:+.1f}%` | `{fmt_imp(s2_tm)}` | `{int(s2_tm['n_obs']):,}` | No detectable effect |",
        f"| **S2: $2\\times 2$ Deep-US vs. Imports** | AMS Retail Nat (`24–26`) | `{s2_rt24['estimate']*100:+.2f}%` (`{s2_rt24['se']*100:.2f}%`) | `{s2_rt24['p_value']:.3f}` | `{s2_rt24['first_stage_dlog_w']*100:+.1f}%` | `{s2_rt24['implied_elasticity']:+.2f}` | `{int(s2_rt24['n_obs']):,}` | No detectable effect (`22–26`: `{s2_rt22['estimate']*100:+.2f}%`, `p={s2_rt22['p_value']:.2f}`) |",
        f"| **S3: East vs. LA $\\times$ Regional Crops** | AMS Terminal, Summer | `{s3_tm_sum['estimate']*100:+.2f}%` (`{s3_tm_sum['se']*100:.2f}%`) | `{s3_tm_sum['p_value']:.3f}` | `{s3_tm_sum['first_stage_dlog_w']*100:+.1f}%` | `{s3_tm_sum['implied_elasticity']:+.2f}` | `{int(s3_tm_sum['n_obs']):,}` | No detectable effect (High-H-2A: `{s3_tm_hi['estimate']*100:+.2f}%`, `p={s3_tm_hi['p_value']:.2f}`) |",
        f"| **S3: East vs. West $\\times$ Regional Crops** | AMS Retail, Summer | `{s3_rt_sum['estimate']*100:+.2f}%` (`{s3_rt_sum['se']*100:.2f}%`) | `{s3_rt_sum['p_value']:.3f}` | `{s3_rt_sum['first_stage_dlog_w']*100:+.1f}%` | `{s3_rt_sum['implied_elasticity']:+.2f}` | `{int(s3_rt_sum['n_obs']):,}` | No detectable effect (SE vs. SW/NW: `{s3_rt_se['estimate']*100:+.2f}%`, `p={s3_rt_se['p_value']:.3f}`) |",
        f"| **S4: Season-Switching (`+ Crop × Yr`)** | AMS Terminal (`22–26`) | `{s4_tm['estimate']*100:+.2f}%` (`{s4_tm['se']*100:.2f}%`) | `{s4_tm['p_value']:.3f}` | `{s4_tm['first_stage_dlog_w']*100:+.1f}%` | `{s4_tm['implied_elasticity']:+.2f}` | `{int(s4_tm['n_obs']):,}` | No detectable effect (`FOB`: `{s4_fob['estimate']*100:+.2f}%`, `p={s4_fob['p_value']:.2f}`) |",
        f"| **S4: Season-Switching (`+ Crop × Yr`)** | AMS Retail Nat (`24–26`) | `{s4_rt24['estimate']*100:+.2f}%` (`{s4_rt24['se']*100:.2f}%`) | `{s4_rt24['p_value']:.3f}` | `{s4_rt24['first_stage_dlog_w']*100:+.1f}%` | `{s4_rt24['implied_elasticity']:+.2f}` | `{int(s4_rt24['n_obs']):,}` | No detectable effect (`22–26` `{s4_rt22['estimate']*100:+.2f}%` driven by `2022–23` spike; `2026` is `{s4_es26['estimate']*100:+.2f}%`) |",
        f"| **S5: Official BLS CPI-U 23-MSA DDD** | 23 MSAs, Produce vs. Non-Prod (`22–26`) | `{s5_23msa['estimate']*100:+.2f}%` (`{s5_23msa['se']*100:.2f}%`) | `{s5_23msa['p_value']:.3f}` | --- | --- | `{int(s5_23msa['n_obs']):,}` | No detectable effect; little exposure contrast across regions; `24–26` `{s5_23msa_24['estimate']*100:+.2f}%`; `2026` `{s5_msa_26['estimate']*100:+.2f}%` |",
        f"| **S5: BLS CPI-U 4-Region DDD [DIAGNOSTIC]** | 4 Census Regions (`22–26`) | `{s5_4reg['estimate']*100:+.2f}%` (`{s5_4reg['se']*100:.2f}%`) | `<0.001` | --- | --- | `{int(s5_4reg['n_obs']):,}` | **CONFOUNDED:** 7-year West-Coast produce trend (`2019 {s5_4r_19['estimate']*100:+.1f}%` to `2026 {s5_4r_26['estimate']*100:+.1f}%`) |",
        f"| **S6: Cross-Crop Deep-US-State vs. CA/WA** | AMS Retail Nat (`22–26`, no imports) | `{s6_us_rt['estimate']*100:+.2f}%` (`{s6_us_rt['se']*100:.2f}%`) | `{s6_us_rt['p_value']:.3f}` | `{s6_us_rt['first_stage_dlog_w']*100:+.1f}%` | `{s6_us_rt['implied_elasticity']:+.2f}` | `{int(s6_us_rt['n_obs']):,}` | No detectable effect (`FOB`: `{s6_us_fob['estimate']*100:+.2f}%`, `Terminal`: `{s6_us_tm['estimate']*100:+.2f}%`; cont. Retail `{s6_us_cont_rt['estimate']:+.3f}`) |",
        f"| **S6: Cross-Crop High vs. Low H-2A (`US>=50%`)** | AMS Retail Nat (`22–26`) | `{s6_h2a_rt50['estimate']*100:+.2f}%` (`{s6_h2a_rt50['se']*100:.2f}%`) | `{s6_h2a_rt50['p_value']:.3f}` | --- | --- | `{int(s6_h2a_rt50['n_obs']):,}` | No detectable effect (`24–26` all 43 hand: Retail `{s6_h2a_rt24['estimate']*100:+.2f}%`, Terminal `{s6_h2a_tm24['estimate']*100:+.2f}%`) |",
        f"| **S6: Cross-Crop Hand vs. Mechanized (3)** | AMS Retail Nat (`24–26`) | `{s6_hm_rt['estimate']*100:+.2f}%` (`{s6_hm_rt['se']*100:.2f}%`) | `{s6_hm_rt['p_value']:.3f}` | --- | --- | `{int(s6_hm_rt['n_obs']):,}` | Null at Retail (`FOB` `{s6_hm_fob['estimate']*100:+.2f}%` positive: hand produce rose) |",
        f"| **S6: BLS PPI Produce vs. Non-Produce Farm** | BLS PPI Farm Gate (`24–26`) | `{s6_ppi_np['estimate']*100:+.2f}%` (`{s6_ppi_np['se']*100:.2f}%`) | `{s6_ppi_np['p_value']:.3f}` | --- | --- | `{int(s6_ppi_np['n_obs']):,}` | No detectable effect (`vs. Grains`: `{s6_ppi_gr['estimate']*100:+.2f}%`, `p={s6_ppi_gr['p_value']:.3f}`) |",
        "",
        "### B. Nonparametric 4-Bin Audit of Continuous `Col. 3` (`simple_designs_binscatter.csv`)",
        "- **Why linear shift-share (`Col. 3`) must be paired with binscatters:** Across our 43 hand-harvested crops, `88.3%` (`r = -0.940`) of cross-crop shift-share variance is **U.S. share vs. Import share**, because CA/WA/AZ/FL dominate U.S. production with similar min-wage-bounded cuts (`-14%` to `-17%`, pure U.S.-state SD = `2.97%`).",
        f"- In continuous linear `Col. 3`, High-H-2A Terminal crops yield `{h_tm_hi['estimate']:+.3f}` (`SE {h_tm_hi['se']:.3f}`, `p={h_tm_hi['p_value']:.4f}`), passing linear LOO and 2016–2023 placebos (rank 1/9). **However**, the 4-bin decomposition reveals:",
        f"  - **Terminal High-H-2A (`75,941` obs):** `Bin 0 (96% Import, 0% to -3%)` = `0.00%` $\\to$ **`Bin 1 (-6.9% cut, 40% US) = {tm_b1['estimate']*100:+.2f}%`** (`p={tm_b1['p_value']:.4f}`) $\\to$ **`Bin 2 (-13.5% cut, 79% US) = {tm_b2['estimate']*100:+.2f}%`** (`p={tm_b2['p_value']:.4f}`) $\\to$ **`Bin 3 (-19.5% cut, 95% US) = {tm_b3['estimate']*100:+.2f}%`** (`p={tm_b3['p_value']:.4f}`). **100% of the move is a flat step off `Bin 0` (96%-import cells), with ZERO gradient across U.S. wage-cut intensity (`-4.3% -> -4.8% -> -4.2%`)**—matching the **17.09% Mexican fresh-tomato antidumping duty** reimposed July 2025 and 2025–2026 tariff shocks!",
        f"  - **Terminal Pure U.S. (`US >= 75%`, `30,859` obs):** Quartiles are flat/wrong-signed (`Q1: 0.00%`, `Q2: {tm_q2['estimate']*100:+.2f}%`, `Q3: {tm_q3['estimate']*100:+.2f}%`, `Q4: {tm_q4['estimate']*100:+.2f}%`, `p={tm_q4['p_value']:.3f}`); linear `US >= 75%` (`{r2_tm_u75['estimate']:+.3f}`) drops in half to `{r3_tm_nosw['estimate']:+.3f}` (`p={r3_tm_nosw['p_value']:.3f}`) when `Sweet_Potatoes` (`-38%` cut leverage) is dropped; binary split at `-15%` gives `{r1_tm_bin['estimate']*100:+.2f}%` (`p={r1_tm_bin['p_value']:.3f}`).",
        f"  - **Retail High-H-2A (`26,472` obs):** 4-bin profile is smoother (`Bin 1: {rt_b1['estimate']*100:+.2f}%`, `Bin 2: {rt_b2['estimate']*100:+.2f}%`, `Bin 3: {rt_b3['estimate']*100:+.2f}%`, `p={rt_b3['p_value']:.3f}`), but pure `US >= 75%` quartiles are flat through `Q3` (`{rt_q2['estimate']*100:+.2f}%`, `{rt_q3['estimate']*100:+.2f}%`, `Q4: {rt_q4['estimate']*100:+.2f}%`, `p={rt_q4['p_value']:.3f}`), dropping `Sweet_Potatoes` sends linear `US >= 75%` to `{r6_rt_nosw['estimate']:+.3f}` (`p={r6_rt_nosw['p_value']:.3f}`), and 5-region retail placebos have `3/8` significant historical draws (rank `3/9`).",
        "",
        "### C. Full Continuous Shift-Share Ladder (`main_elasticities.csv`, Table `tab:food_prices_main`, All 50 Hand + Import Crops)",
        f"- Farm Gate: `AMS FOB Col. 1` `{r_fob_c1['estimate']:+.3f}` (`SE {r_fob_c1['se']:.3f}`), `AMS FOB Origin-State US-only` `{r_fob_orig['estimate']:+.3f}` (`SE {r_fob_orig['se']:.3f}`), `BLS PPI` `{r_ppi_c1['estimate']:+.3f}` (`SE {r_ppi_c1['se']:.3f}`).",
        f"- Wholesale Terminal: `Col. 1` `{r_tm_c1['estimate']:+.3f}` (`SE {r_tm_c1['se']:.3f}`), `Col. 3 (10 Hubs)` `{r_tm_c3['estimate']:+.3f}` (`SE {r_tm_c3['se']:.3f}`, `p={r_tm_c3['p_value']:.3f}`, 95% CI `[{r_tm_c3['ci95_lo']:+.2f}, {r_tm_c3['ci95_hi']:+.2f}]`, passes 8/8 Oct-2 placebos). ",
        f"- Retail: `FVWRETAIL Col. 2` `{r_rt_c2['estimate']:+.3f}` (`SE {r_rt_c2['se']:.3f}`), `FVWRETAIL Col. 3 (5 Reg.)` `{r_rt_c3['estimate']:+.3f}` (`SE {r_rt_c3['se']:.3f}`, `p={r_rt_c3['p_value']:.3f}`), `BLS AP` `{r_ap_c1['estimate']:+.3f}` (`SE {r_ap_c1['se']:.3f}`), `BLS CPI-U` `{r_cpi_c1['estimate']:+.3f}` (`SE {r_cpi_c1['se']:.3f}`).",
        f"- Historical `2010–2025Q3` FLS era (`mechanisms_and_asymmetry.csv`): naive `Col. 2` ladder (`FOB {rf_fob_c2['estimate']:+.3f}`, `Terminal {rf_tm_c2['estimate']:+.3f}`, `Retail {rf_rt_c2['estimate']:+.3f}`) vanishes (`{rf_fob_ctrl['estimate']:+.3f}`, `{rf_tm_ctrl['estimate']:+.3f}`, `{rf_rt_ctrl['estimate']:+.3f}`, all `p >= 0.30`) once `i(year, us_share_19_24)` controls for secular U.S.-vs.-Mexico relative price drift.",
        "",
        "---",
        "",
        "## 3. Strict Guardrails for Claude (DO NOT Make These Eight Mistakes)",
        "",
        "1. **DO NOT claim `+0.362***` (Terminal High-H-2A `Col. 3`) as clean AEWR pass-through.** Always present the 4-bin audit (`Fig. 4C–D`) showing it is a flat step off `Bin 0` (96%-import cells, consistent with 2025–2026 tomato antidumping/tariff shocks) with zero cross-state U.S. wage-cut gradient.",
        "2. **DO NOT cite `S5` 4-Region BLS CPI-U (`-5.44%***`) or `S4` Retail `2022–2026` (`-5.07%**`) as causal drops.** Both fail pre-trend audits (`S5` 4-Region is a 7-year West-Coast CPI trend; `S4` Retail is a 2022–2023 spike; `2026` is `-0.87%` and `23-MSA CPI-U` is `-0.17%`). Use them ONLY as diagnostic examples of why pre-trend event studies matter.",
        "3. **DO NOT treat `crop_h2a_cost_shares.parquet` as true crop labor intensity.** H-2A job-order crop strings are noisy (FLCs and multi-crop filers list generic/aspirational crops that need not match realized harvest hours). Treat it strictly as a coarse filing-based sensitivity split, never a structural labor-share parameter.",
        "4. **DO NOT interpret `policy_2025`'s `0.623` offered-wage slope as pure market wage stickiness.** Explicitly note that `0.623` is estimated on the U.S. Skill-I schedule and does not separate Skill-I vs. Skill-II classification or the H-2A housing ACA deduction.",
        "5. **DO NOT include `mechanized` crops (`Potatoes`, `Carrots`, `Onions_Dry`) in 2022–2026 national Col. 1 price regressions** without noting the 2022–2023 Idaho potato drought spike (`2024–2026` mechanized FOB = `+0.005`, `p = 0.996`), and **DO NOT use unfiltered AMS Movement** (6 crops—Citrus, Carrots, Kiwifruit—and National Rail stopped reporting domestic truck movement in Apr–Sep 2025; use balanced `truck_air_boat` reporters).",
        "6. **DO NOT claim farms can absorb arbitrarily large permanent AEWR hikes forever.** Distinguish clearly between **14-month short-run incidence** (fixed orchards/acreage; price pass-through not identified, bounded by the cost share) and **long-run open-economy adjustment** (exit, consolidation, mechanization, import offshoring when large permanent hikes hit thin-margin H-2A-intensive growers).",
        "7. **DO NOT claim zero price pass-through or `ΔCS ≈ 0` as a finding.** No design here can detect full pass-through. Report the bound (`full_pass_through_bound.json`) and the precision of the designs instead.",
        "8. **DO NOT treat October 2025 as the start of treatment.** Job orders received before October 2 kept their old wage; use `treated_share_state_k.parquet` for timing.",
        "",
        "---",
        "",
        "## 4. Manuscript Integration Blueprint & Asset Pointers",
        "",
        "Recommended 4-subsection layout for the Downstream Food Prices & Consumer Incidence section:",
        "",
        "1. **Data & Supply-Chain Architecture (`AMS + BLS`, 100% Public through Nov. 2026):** Describe the 4-tier architecture (Farm Gate FOB/PPI $\\to$ Wholesale 10 Balanced Terminal Hubs $\\to$ Physical `AMS Movement` Volumes $\\to$ Retail `FVWRETAIL`, BLS AP, BLS 23-MSA CPI-U) and the harmonized `END_YM = 202611` cutoff (14 complete post-IFR months).",
        "2. **Main Results — Six Simple Zero-Shift-Share Designs (`Table tab:food_prices_simple`, `Fig. fig_food_prices_simple_designs.pdf`):** Lead with `S1` (Same-Hub Origin Pair = Law of One Price), `S5` (23-MSA BLS CPI-U DDD; little exposure contrast across regions), `S3` (East-vs.-West Summer DDD), `S2`/`S4`/`S6` (national & cross-crop checks), and the economic logic linking them: `S1` shows one price within a hub, `S3`/`S5` look for regional differences, national prices (`S2`/`S4`/`S6`/`Col. 1–2`) capture national equilibrium effects, and within-crop origin-state physical quantities (`AMS Movement`) show no detectable supply expansion. None of these can distinguish zero from full pass-through; present them together with the bound.",
        "3. **Continuous Shift-Share Ladder & Nonparametric Reconciliation (`Table tab:food_prices_main`, `Fig. fig_food_prices_elasticity_ladder.pdf`, `Fig. fig_food_prices_event_study.pdf`, `Fig. fig_food_prices_simple_designs.pdf` Panels C–D):** Present the nested 3-column continuous ladder, 2016–2023 Oct-2 placebos, and the 4-bin nonparametric decomposition exposing the `Bin 0` import-tariff step (Mexican tomato duty) and `Sweet_Potatoes` leverage, plus the 2010–2025Q3 FLS secular drift check (`i(year, us_share)`).",
        "4. **Economic Synthesis — Tradable Minimum-Wage Incidence & Welfare Closure (`Fig. fig_food_prices_h2a_heterogeneity_and_2025.pdf` Panel A, `outputs/reports/welfare_bounds.md`):** Contrast with `Rao & Risch (2026 QJE)`, `Clemens et al. (2025/2026)`, `Berger et al. (2025 Econometrica)`, `Dube & Lindner (2024 Handbook)`, and `Pérez Pérez (2026)`; explain why an H-2A cost change of this size is too small to see in prices; and state the incidence benchmark (`dΠ/da = -X(a)`) as a maintained assumption bounded by the cost share.",
        "",
        "### Retained Files for Manuscript Compilation",
        "- LaTeX Tables: `outputs/tables/table_food_prices_simple.tex` (`\\label{tab:food_prices_simple}`), `outputs/tables/table_food_prices_main.tex` (`\\label{tab:food_prices_main}`)",
        "- Figures (PDF/PNG): `outputs/figures/fig_food_prices_simple_designs.pdf`, `outputs/figures/fig_food_prices_elasticity_ladder.pdf`, `outputs/figures/fig_food_prices_event_study.pdf`, `outputs/figures/fig_food_prices_h2a_heterogeneity_and_2025.pdf`",
        "- Full technical report & provenance: `outputs/reports/food_prices.md`, `outputs/reports/food_prices_provenance.json`",
        "- Reproducible runner: `./scripts/run_food_prices.sh` (runs `01_build_panels.py`, `02_estimate_elasticities.R`, `02b_simple_designs.R`, `03_validate_and_report.py` from cached local parquets; zero live network pulls).",
        "",
    ]
    handoff_path = REPORTS / "food_prices_claude_handoff.md"
    handoff_path.write_text("\n".join(handoff_lines))

    # Provenance JSON
    tracked_outputs = [
        tbl_dir / "main_elasticities.csv",
        tbl_dir / "event_study_quarters.csv",
        tbl_dir / "mechanisms_and_asymmetry.csv",
        tbl_dir / "movement_quantities.csv",
        tbl_dir / "placebo_october_tests.csv",
        tbl_dir / "cost_share_heterogeneity.csv",
        tbl_dir / "high_h2a_audit.csv",
        tbl_dir / "high_h2a_event_study.csv",
        tbl_dir / "high_h2a_placebos.csv",
        tbl_dir / "simple_designs_estimates.csv",
        tbl_dir / "simple_designs_event_studies.csv",
        tbl_dir / "simple_designs_binscatter.csv",
        tex_simple_path,
        tex_path,
        fig1_pdf,
        fig1_png,
        fig2_pdf,
        fig2_png,
        fig3_pdf,
        fig3_png,
        fig4_pdf,
        fig4_png,
        report_path,
        handoff_path,
    ]
    prov = {
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "branch": "code/designs/food_prices",
        "harmonized_end_ym": 202611,
        "pi_offered_wage": 0.6229,
        "validation_checks_passed": len(checks),
        "checks": checks,
        "processed_manifest": json.loads((proc_dir / "build_manifest.json").read_text()),
        "outputs_sha256": {
            str(p.relative_to(ROOT)): sha256_file(p) for p in tracked_outputs
        },
    }
    prov_path = REPORTS / "food_prices_provenance.json"
    prov_path.write_text(json.dumps(prov, indent=2, sort_keys=True))
    print(f"[03] Wrote {tex_simple_path.name}, {tex_path.name}, {report_path.name}, {handoff_path.name}, and {prov_path.name}.")


if __name__ == "__main__":
    app.run()
