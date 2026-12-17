"""Stage 02: Estimate Track 1 15-region PPML/RI, crew transitions, hazard h(d), and Kim-Wooldridge CDF-DiD."""

import marimo

__generated_with = "0.18.4"
app = marimo.App(width="full")


@app.cell
def _():
    import datetime
    import json
    import os
    import time
    from pathlib import Path

    import jax
    import jax.numpy as jnp
    import numpy as np
    import polars as pl
    from scipy import stats as sp_stats

    jax.config.update("jax_enable_x64", True)

    from h2a.geography import (
        assert_geo_columns,
        harmonize_county_fips_2010,
        normalize_geo_code,
    )
    from h2a.paths import INTERMEDIATE, PROCESSED, ROOT

    work_env = os.environ.get("CREW_ADJUSTMENT_WORK")
    if not work_env:
        raise ValueError("CREW_ADJUSTMENT_WORK environment variable must be set")
    WORK_DIR = Path(work_env).resolve()
    if WORK_DIR == ROOT or ROOT in WORK_DIR.parents:
        raise ValueError("CREW_ADJUSTMENT_WORK must live outside the repository root")

    design = json.loads((ROOT / "code" / "designs" / "crew_adjustment" / "design.json").read_text(encoding="utf-8"))
    B_RI_DRAWS = int(design["ri_draws"])
    B_EXACT_NEWTON = int(design["exact_newton_ri_draws"])
    RI_SEED = int(design["ri_seed"])

    return (
        B_EXACT_NEWTON,
        B_RI_DRAWS,
        INTERMEDIATE,
        PROCESSED,
        RI_SEED,
        WORK_DIR,
        assert_geo_columns,
        datetime,
        harmonize_county_fips_2010,
        jax,
        jnp,
        json,
        normalize_geo_code,
        np,
        pl,
        sp_stats,
        time,
    )


@app.cell
def _(WORK_DIR, json, np, pl):
    multi_regs = json.loads((WORK_DIR / "multi_regions.json").read_text(encoding="utf-8"))["multi_regions"]
    panel_raw = pl.read_parquet(WORK_DIR / "transitions_r7_raw.parquet")
    panel_clean = pl.read_parquet(WORK_DIR / "transitions_r7_clean.parquet")
    fein_clean = pl.read_parquet(WORK_DIR / "transitions_fein_clean.parquet")

    def make_within_region_permutations(
        region_ids: np.ndarray,
        n_draws: int,
        seed: int,
    ) -> np.ndarray:
        """Generate (n_draws, G) index arrays permuting states strictly within each former region."""
        rng = np.random.default_rng(seed)
        g_count = len(region_ids)
        perm_idx = np.broadcast_to(
            np.arange(g_count, dtype=np.int32), (n_draws, g_count)
        ).copy()
        for reg in np.unique(region_ids):
            pos = np.flatnonzero(region_ids == reg)
            k = pos.size
            if k <= 1:
                continue
            keys = rng.random((n_draws, k))
            order = np.argsort(keys, axis=1)
            perm_idx[:, pos] = pos[order]
        return perm_idx

    def build_fe_design_matrix(cell_df: pl.DataFrame) -> np.ndarray:
        """Build indicator matrix for state_fips + aewr_region_id^t + size^t."""
        n = cell_df.height
        st_codes = cell_df["state_fips"].to_numpy()
        rt_codes = (cell_df["aewr_region_id"] + "_" + cell_df["t"].cast(pl.String)).to_numpy()
        zt_codes = (cell_df["size"].cast(pl.String) + "_" + cell_df["t"].cast(pl.String)).to_numpy()
        cols = []
        for arr in (st_codes, rt_codes, zt_codes):
            _, inv = np.unique(arr, return_inverse=True)
            k = int(inv.max()) + 1
            mat = np.zeros((n, k), dtype=np.float64)
            mat[np.arange(n), inv] = 1.0
            cols.append(mat)
        return np.hstack(cols)

    def fwl_residualize_weighted(X_fe: np.ndarray, targets: np.ndarray, weights: np.ndarray) -> np.ndarray:
        """Exact weighted FWL residualization M_FE(targets) via SVD orthonormal basis."""
        sw = np.sqrt(weights)[:, None]
        Xw = X_fe * sw
        Tw = targets * sw
        u, s, _ = np.linalg.svd(Xw, full_matrices=False)
        tol = s[0] * 1e-11 if s.size > 0 else 0.0
        u_eff = u[:, s > tol]
        res_w = Tw - u_eff @ (u_eff.T @ Tw)
        return res_w / sw

    return (
        build_fe_design_matrix,
        fein_clean,
        fwl_residualize_weighted,
        make_within_region_permutations,
        multi_regs,
        panel_clean,
        panel_raw,
    )


@app.cell
def _(
    INTERMEDIATE,
    PROCESSED,
    assert_geo_columns,
    datetime,
    harmonize_county_fips_2010,
    normalize_geo_code,
    pl,
):
    # Pillar 1 data: exact 2,921-county, 46-state, 15-region Track 1 panel (matching policy_2025/11_estimate_quantity.R)
    cp = (
        pl.read_parquet(
            PROCESSED / "county_year_panel.parquet",
            columns=["county_fips", "state_fips", "aewr_region_id", "emp_farm_2011", "year"],
        )
        .filter(pl.col("year") == 2011)
        .drop("year")
        .with_columns(
            pl.col("county_fips")
            .map_elements(harmonize_county_fips_2010, return_dtype=pl.String)
            .alias("county_fips"),
            pl.col("state_fips")
            .map_elements(lambda v: normalize_geo_code(v, "state_fips"), return_dtype=pl.String)
            .alias("state_fips"),
            pl.col("aewr_region_id")
            .map_elements(lambda v: normalize_geo_code(v, "aewr_region_id"), return_dtype=pl.String)
            .alias("aewr_region_id"),
        )
    )
    assert_geo_columns(cp, ["county_fips", "state_fips", "aewr_region_id"])

    track1_counties = (
        cp.filter(
            ~pl.col("state_fips").is_in(["02", "15", "11"])
            & pl.col("emp_farm_2011").is_finite()
            & (pl.col("emp_farm_2011") > 0)
        )
        .with_columns(pl.col("state_fips").n_unique().over("aewr_region_id").alias("_n_st_reg"))
        .filter(pl.col("_n_st_reg") > 1)
        .drop("_n_st_reg")
        .sort(["aewr_region_id", "state_fips", "county_fips"])
    )
    if track1_counties.height != 2921:
        raise ValueError(f"Expected 2,921 Track 1 counties, got {track1_counties.height}")
    if track1_counties["state_fips"].n_unique() != 46 or track1_counties["aewr_region_id"].n_unique() != 15:
        raise ValueError("Track 1 frame must span 46 states and 15 multi-state former regions")

    dec = (
        pl.scan_parquet(INTERMEDIATE / "h2a_disclosure_records.parquet")
        .select(["fiscal_year", "case_number", "decision_date"])
        .filter((pl.col("fiscal_year") >= 2012) & (pl.col("fiscal_year") <= 2026))
        .with_columns(pl.col("decision_date").cast(pl.String).str.strip_chars().alias("_dec_str"))
        .with_columns(
            pl.when(pl.col("_dec_str").is_not_null() & (pl.col("_dec_str") != ""))
            .then(pl.col("_dec_str").str.slice(0, 10))
            .otherwise(None)
            .alias("_dec_clean")
        )
        .group_by(["case_number", "fiscal_year"])
        .agg(pl.col("_dec_clean").drop_nulls().first().alias("decision_str"))
        .collect()
        .with_columns(pl.col("decision_str").str.to_date("%Y-%m-%d", strict=False).alias("decision_date"))
        .with_columns(
            pl.when(
                pl.col("decision_date").is_not_null()
                & ((pl.col("decision_date").dt.year() - pl.col("fiscal_year")).abs() > 1)
            )
            .then(None)
            .otherwise(pl.col("decision_date"))
            .alias("decision_date")
        )
        .select(["case_number", "fiscal_year", "decision_date"])
    )

    ws_raw = (
        pl.scan_parquet(INTERMEDIATE / "h2a_allocated_worksites.parquet")
        .select([
            "fiscal_year", "case_number", "county_fips_list",
            "adjusted_nbr_workers_certified", "period_begin_date",
            "period_end_date", "number_of_hours",
        ])
        .filter((pl.col("fiscal_year") >= 2012) & (pl.col("fiscal_year") <= 2026))
        .collect()
        .with_columns(
            pl.col("period_begin_date").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False).alias("begin"),
            pl.col("period_end_date").str.slice(0, 10).str.to_date("%Y-%m-%d", strict=False).alias("end"),
            pl.col("number_of_hours").cast(pl.Float64, strict=False).alias("nh_raw"),
        )
        .filter(pl.col("begin").is_not_null())
    )
    nh_pre_mean = float(ws_raw.filter(pl.col("fiscal_year") <= 2025)["nh_raw"].mean())

    ws_fy = (
        ws_raw.filter(pl.col("fiscal_year").is_in([2024, 2025, 2026]))
        .join(dec, on=["case_number", "fiscal_year"], how="left")
        .with_columns(
            pl.col("nh_raw").fill_null(nh_pre_mean).alias("nh"),
            pl.col("adjusted_nbr_workers_certified").cast(pl.Float64).alias("workers"),
            pl.date(pl.col("fiscal_year") - 1, 10, 1).alias("fy_start"),
            pl.date(pl.col("fiscal_year"), 9, 30).alias("fy_end"),
            pl.when(pl.col("county_fips_list").is_null() | (pl.col("county_fips_list") == ""))
            .then(pl.lit("00000"))
            .otherwise(pl.col("county_fips_list"))
            .alias("county_fips_list"),
        )
        .with_columns(
            (
                (pl.col("end") - pl.col("begin")).dt.total_days().cast(pl.Float64)
                / 7.0
                * pl.col("nh")
                * pl.col("workers")
            ).alias("hours"),
            (
                pl.col("decision_date").is_not_null()
                & (pl.col("decision_date") >= pl.col("fy_start"))
                & (pl.col("decision_date") <= pl.col("fy_end"))
            ).alias("w_full_fy"),
            pl.col("county_fips_list").str.split(",").alias("_cf_list"),
        )
        .with_columns((1.0 / pl.col("_cf_list").list.len().cast(pl.Float64)).alias("share"))
        .explode("_cf_list")
        .with_columns(
            pl.col("_cf_list")
            .str.strip_chars()
            .map_elements(harmonize_county_fips_2010, return_dtype=pl.String)
            .alias("county_fips")
        )
        .filter(pl.col("w_full_fy"))
        .group_by(["county_fips", "fiscal_year"])
        .agg(
            (pl.col("workers") * pl.col("share")).sum().alias("cert_full_fy"),
            (pl.col("hours") * pl.col("share")).sum().alias("hours_full_fy"),
        )
        .rename({"fiscal_year": "year"})
    )

    reg_sched = (
        pl.read_parquet(INTERMEDIATE / "aewr_rate_schedule.parquet")
        .filter(
            pl.col("occupation_scope").is_in(["nonrange_reference", "fls_common_soc_reference"])
            & (pl.col("worker_category") == "covered_workers")
        )
        .with_columns(
            pl.col("state_fips")
            .map_elements(lambda v: normalize_geo_code(v, "state_fips"), return_dtype=pl.String)
            .alias("state_fips")
        )
    )
    sw_sched = (
        pl.read_parquet(INTERMEDIATE / "aewr_occupation_skill_rates.parquet")
        .filter(
            (pl.col("soc_code") == "FIELD_LIVESTOCK_COMBINED")
            & (pl.col("source_sheet").str.strip_chars() == "Statewide 655.120(b)(1)(i)")
            & (pl.col("worker_category").cast(pl.String).str.strip_chars().str.to_uppercase() == "US")
            & (pl.col("skill_level").cast(pl.String) == "1")
        )
        .with_columns(
            pl.col("state_fips")
            .map_elements(lambda v: normalize_geo_code(v, "state_fips"), return_dtype=pl.String)
            .alias("state_fips")
        )
    )

    rate_frames = []
    for fy in (2024, 2025, 2026):
        d_apr1 = datetime.date(fy, 4, 1)
        if fy >= 2026:
            rf = (
                sw_sched.filter(
                    (pl.col("effective_start") <= d_apr1)
                    & (
                        pl.col("effective_end_exclusive").is_null()
                        | (pl.col("effective_end_exclusive") > d_apr1)
                    )
                )
                .select(["state_fips", pl.col("hourly_aewr").cast(pl.Float64).alias("x_us_skill_1")])
                .unique()
                .with_columns(pl.lit(fy).cast(pl.Int32).alias("year"))
            )
        else:
            rf = (
                reg_sched.filter(
                    (pl.col("effective_start") <= d_apr1)
                    & (
                        pl.col("effective_end_exclusive").is_null()
                        | (pl.col("effective_end_exclusive") > d_apr1)
                    )
                )
                .select(["state_fips", pl.col("aewr").cast(pl.Float64).alias("x_us_skill_1")])
                .unique()
                .with_columns(pl.lit(fy).cast(pl.Int32).alias("year"))
            )
        rate_frames.append(rf)
    track1_rates = pl.concat(rate_frames)

    track1_county_fy = (
        track1_counties.join(
            pl.DataFrame({"year": [2024, 2025, 2026]}).with_columns(pl.col("year").cast(pl.Int32)),
            how="cross",
        )
        .join(ws_fy, on=["county_fips", "year"], how="left")
        .with_columns(
            pl.col("cert_full_fy").fill_null(0.0),
            pl.col("hours_full_fy").fill_null(0.0),
        )
        .join(track1_rates, on=["state_fips", "year"], how="left")
        .with_columns(pl.col("x_us_skill_1").log().alias("ln_x_us_skill_1"))
    )

    track1_state_fy = (
        track1_county_fy.group_by(["aewr_region_id", "state_fips", "year"])
        .agg(
            pl.col("hours_full_fy").sum().alias("hours_full_fy"),
            pl.col("cert_full_fy").sum().alias("cert_full_fy"),
            pl.col("x_us_skill_1").first().alias("x_us_skill_1"),
            pl.col("ln_x_us_skill_1").first().alias("ln_x_us_skill_1"),
        )
        .sort(["aewr_region_id", "state_fips", "year"])
    )
    return track1_county_fy, track1_state_fy


@app.cell
def _(
    B_EXACT_NEWTON,
    B_RI_DRAWS,
    RI_SEED,
    WORK_DIR,
    jax,
    jnp,
    make_within_region_permutations,
    np,
    pl,
    sp_stats,
    time,
    track1_county_fy,
    track1_state_fy,
):
    # Pillar 1 estimation: Track 1 exact conditional Binomial Logit (= 2-period County + Region x Year PPML)
    def fit_ppml_2period_state_jax(y0, y1, dx, reg_idx, n_regs, active_mask):
        n_tot = (y0 + y1) * active_mask
        y1_m = y1 * active_mask
        reg_y1 = jax.ops.segment_sum(y1_m, reg_idx, n_regs)
        reg_n = jax.ops.segment_sum(n_tot, reg_idx, n_regs)
        p0_r = jnp.clip(reg_y1 / jnp.maximum(reg_n, 1e-12), 1e-9, 1.0 - 1e-9)
        gamma0 = jnp.log(p0_r / (1.0 - p0_r))
        theta0 = jnp.concatenate([jnp.array([0.0], dtype=jnp.float64), gamma0])

        def neg_ll_and_grad_hess(theta):
            beta = theta[0]
            gamma = theta[1:]
            eta = gamma[reg_idx] + beta * dx
            p = jax.nn.sigmoid(eta)
            res = y1_m - n_tot * p
            w = n_tot * p * (1.0 - p)
            g_beta = jnp.sum(res * dx)
            g_gamma = jax.ops.segment_sum(res, reg_idx, n_regs)
            grad = jnp.concatenate([jnp.array([g_beta]), g_gamma])
            h_bb = jnp.sum(w * dx * dx)
            h_bg = jax.ops.segment_sum(w * dx, reg_idx, n_regs)
            h_gg = jax.ops.segment_sum(w, reg_idx, n_regs)
            return grad, h_bb, h_bg, h_gg

        def newton_step(carry):
            it, theta, _gnorm = carry
            grad, h_bb, h_bg, h_gg = neg_ll_and_grad_hess(theta)
            h_gg_safe = jnp.where(h_gg > 0.0, h_gg, 1.0)
            inv_h_gg = jnp.where(h_gg > 0.0, 1.0 / h_gg_safe, 0.0)
            schur = h_bb - jnp.sum(h_bg * inv_h_gg * h_bg)
            rhs_b = grad[0] - jnp.sum(h_bg * inv_h_gg * grad[1:])
            step_b = rhs_b / jnp.maximum(schur, 1e-12)
            step_g = inv_h_gg * (grad[1:] - h_bg * step_b)
            step = jnp.concatenate([jnp.array([step_b]), step_g])
            max_step = jnp.max(jnp.abs(step))
            scale = jnp.minimum(1.0, 5.0 / jnp.maximum(max_step, 1e-12))
            theta_next = theta + scale * step
            gnorm_next = jnp.max(jnp.abs(grad)) / jnp.maximum(jnp.sum(n_tot), 1.0)
            return (it + 1, theta_next, gnorm_next)

        def cond_fn(carry):
            it, _, gnorm = carry
            return jnp.logical_and(it < 30, gnorm > 1e-14)

        _, theta_opt, final_gnorm = jax.lax.while_loop(
            cond_fn, newton_step, (0, theta0, jnp.float64(1.0))
        )
        return theta_opt[0], final_gnorm

    fit_ppml_jit = jax.jit(fit_ppml_2period_state_jax, static_argnames=("n_regs",))

    def analyze_track1_spec(spec_label, y_col, x_col, y_pre, y_post, log_rate=False):
        st_pre = track1_state_fy.filter(pl.col("year") == y_pre).select([
            "aewr_region_id", "state_fips", pl.col(y_col).alias("y0"), pl.col(x_col).alias("x0"),
        ])
        st_post = track1_state_fy.filter(pl.col("year") == y_post).select([
            "state_fips", pl.col(y_col).alias("y1"), pl.col(x_col).alias("x1"),
        ])
        if y_post == 2025:
            st_x26 = track1_state_fy.filter(pl.col("year") == 2026).select([
                "state_fips", pl.col(x_col).alias("x_placebo"),
            ])
            df_st = (
                st_pre.join(st_post.drop("x1"), on="state_fips", how="inner")
                .join(st_x26, on="state_fips", how="inner")
                .with_columns((pl.col("x_placebo") - pl.col("x0")).alias("dx"), pl.col("x_placebo").alias("x1"))
                .sort(["aewr_region_id", "state_fips"])
            )
        else:
            df_st = (
                st_pre.join(st_post, on="state_fips", how="inner")
                .with_columns((pl.col("x1") - pl.col("x0")).alias("dx"))
                .sort(["aewr_region_id", "state_fips"])
            )
        c_sub = (
            track1_county_fy.filter(pl.col("year").is_in([y_pre, y_post]))
            .group_by("county_fips")
            .agg(pl.col(y_col).sum().alias("_ysum"), pl.col("state_fips").first())
            .filter(pl.col("_ysum") > 0)
            .join(df_st.select(["state_fips", "x0", "x1"]), on="state_fips", how="left")
        )
        mean_p = float(0.5 * (c_sub["x0"].mean() + c_sub["x1"].mean()))

        y0 = jnp.asarray(df_st["y0"].to_numpy(), dtype=jnp.float64)
        y1 = jnp.asarray(df_st["y1"].to_numpy(), dtype=jnp.float64)
        dx = jnp.asarray(df_st["dx"].to_numpy(), dtype=jnp.float64)
        reg_strs = df_st["aewr_region_id"].to_numpy()
        st_strs = df_st["state_fips"].to_numpy()
        uniq_regs, reg_idx_np = np.unique(reg_strs, return_inverse=True)
        n_regs = len(uniq_regs)
        g_states = len(st_strs)
        reg_idx = jnp.asarray(reg_idx_np, dtype=jnp.int32)

        b_full, gnorm = fit_ppml_jit(y0, y1, dx, reg_idx, n_regs, jnp.ones(g_states))
        if float(gnorm) >= 1e-11:
            raise RuntimeError(f"Track 1 PPML failed convergence: gnorm={float(gnorm)}")
        b_full_f = float(b_full)

        # 46-state CV3J
        state_masks = 1.0 - jnp.eye(g_states, dtype=jnp.float64)
        b_loo_st, gn_st = jax.lax.map(lambda m: fit_ppml_jit(y0, y1, dx, reg_idx, n_regs, m), state_masks)
        if float(jnp.max(gn_st)) >= 1e-11:
            raise RuntimeError("Track 1 46-state LOO failed convergence")
        b_loo_st_np = np.asarray(b_loo_st)
        dev_st = b_loo_st_np - b_loo_st_np.mean()
        se_jk46 = float(np.sqrt((g_states - 1.0) / g_states * np.sum(dev_st**2)))
        p_jk46 = float(2.0 * sp_stats.t.sf(abs(b_full_f / se_jk46), df=g_states - 1))

        az_nm_mask = np.isin(st_strs, ["04", "35"])
        az_nm_var_share_46 = float(np.sum(dev_st[az_nm_mask] ** 2) / np.sum(dev_st**2))
        reg_sizes = np.bincount(reg_idx_np, minlength=n_regs)
        dyad_var_share_46 = float(np.sum(dev_st[reg_sizes[reg_idx_np] == 2] ** 2) / np.sum(dev_st**2))

        # 15-former-region CV3J
        reg_masks = (reg_idx[None, :] != jnp.arange(n_regs)[:, None]).astype(jnp.float64)
        b_loo_reg, gn_reg = jax.lax.map(lambda m: fit_ppml_jit(y0, y1, dx, reg_idx, n_regs, m), reg_masks)
        if float(jnp.max(gn_reg)) >= 1e-11:
            raise RuntimeError("Track 1 15-region LOO failed convergence")
        b_loo_reg_np = np.asarray(b_loo_reg)
        dev_reg = b_loo_reg_np - b_loo_reg_np.mean()
        se_jk15 = float(np.sqrt((n_regs - 1.0) / n_regs * np.sum(dev_reg**2)))
        p_jk15 = float(2.0 * sp_stats.t.sf(abs(b_full_f / se_jk15), df=n_regs - 1))
        az_nm_reg_pos = int(np.flatnonzero(uniq_regs == reg_strs[az_nm_mask][0])[0])
        az_nm_var_share_15 = float((dev_reg[az_nm_reg_pos] ** 2) / np.sum(dev_reg**2))
        dyad_var_share_15 = float(np.sum(dev_reg[reg_sizes == 2] ** 2) / np.sum(dev_reg**2))

        # Bell-McCaffrey effective df
        n_tot = y0 + y1
        p0_r = jax.ops.segment_sum(y1, reg_idx, n_regs) / jax.ops.segment_sum(n_tot, reg_idx, n_regs)
        w0 = n_tot * p0_r[reg_idx] * (1.0 - p0_r[reg_idx])
        dx_bar_r = jax.ops.segment_sum(w0 * dx, reg_idx, n_regs) / jax.ops.segment_sum(w0, reg_idx, n_regs)
        dx_dot = dx - dx_bar_r[reg_idx]
        I_r = np.asarray(jax.ops.segment_sum(w0 * dx_dot**2, reg_idx, n_regs))
        w_share_r = I_r / np.sum(I_r)
        bm_df = float((np.sum(w_share_r**2) ** 2) / np.sum(w_share_r**4))
        p_jk15_bm = float(2.0 * sp_stats.t.sf(abs(b_full_f / se_jk15), df=max(bm_df, 1.0)))

        # 100k restricted-null stratified G-space RI + 5k exact nonlinear Newton RI
        t0_ri = time.perf_counter()
        q0 = y1 - n_tot * p0_r[reg_idx]
        perm_idx = jnp.asarray(
            make_within_region_permutations(reg_idx_np, B_RI_DRAWS, RI_SEED),
            dtype=jnp.int32,
        )
        reg_w0_sum = jax.ops.segment_sum(w0, reg_idx, n_regs)

        @jax.jit
        def score_and_jk15_stat(d_vec):
            d_mean_r = jax.ops.segment_sum(w0 * d_vec, reg_idx, n_regs) / reg_w0_sum
            d_dot = d_vec - d_mean_r[reg_idx]
            s_r = jax.ops.segment_sum(d_dot * q0, reg_idx, n_regs)
            i_r = jax.ops.segment_sum(w0 * d_dot * d_dot, reg_idx, n_regs)
            s_tot = jnp.sum(s_r)
            i_tot = jnp.sum(i_r)
            b_sc = s_tot / jnp.maximum(i_tot, 1e-18)
            b_loo = (s_tot - s_r) / jnp.maximum(i_tot - i_r, 1e-18)
            se_loo = jnp.sqrt((n_regs - 1.0) / n_regs * jnp.sum((b_loo - jnp.mean(b_loo)) ** 2))
            t_loo = b_sc / jnp.maximum(se_loo, 1e-18)
            return b_sc, t_loo

        b_obs_sc, t_obs_sc = score_and_jk15_stat(dx)
        b_perm_sc, t_perm_sc = jax.vmap(lambda idx: score_and_jk15_stat(dx[idx]))(perm_idx)
        b_perm_sc, t_perm_sc = jax.block_until_ready((b_perm_sc, t_perm_sc))
        ri_ms = (time.perf_counter() - t0_ri) * 1000.0

        p_ri_unstud = float((1.0 + jnp.sum(jnp.abs(b_perm_sc) >= jnp.abs(b_obs_sc) - 1e-12)) / (B_RI_DRAWS + 1.0))
        p_ri_stud15 = float((1.0 + jnp.sum(jnp.abs(t_perm_sc) >= jnp.abs(t_obs_sc) - 1e-12)) / (B_RI_DRAWS + 1.0))

        b_perm_exact, _ = jax.vmap(
            lambda idx: fit_ppml_jit(y0, y1, dx[idx], reg_idx, n_regs, jnp.ones(g_states))
        )(perm_idx[:B_EXACT_NEWTON])
        p_ri_exact = float((1.0 + jnp.sum(jnp.abs(b_perm_exact) >= abs(b_full_f) - 1e-12)) / (B_EXACT_NEWTON + 1.0))

        scale = 1.0 if log_rate else mean_p
        el_b = b_full_f * scale
        el_se46 = se_jk46 * scale
        el_se15 = se_jk15 * scale
        t45 = float(sp_stats.t.ppf(0.975, df=g_states - 1))
        t14 = float(sp_stats.t.ppf(0.975, df=n_regs - 1))
        return {
            "spec": spec_label,
            "outcome": y_col,
            "treatment": x_col,
            "b": b_full_f,
            "se_jk46": se_jk46,
            "p_jk46": p_jk46,
            "se_jk15": se_jk15,
            "p_jk15": p_jk15,
            "bm_eff_df": bm_df,
            "p_jk15_bm": p_jk15_bm,
            "se_ratio_15_over_46": se_jk15 / se_jk46,
            "az_nm_var_share_46": az_nm_var_share_46,
            "az_nm_var_share_15": az_nm_var_share_15,
            "dyad_var_share_46": dyad_var_share_46,
            "dyad_var_share_15": dyad_var_share_15,
            "p_ri_100k_unstud": p_ri_unstud,
            "p_ri_100k_stud_jk15": p_ri_stud15,
            "p_ri_5k_exact_newton": p_ri_exact,
            "ri_100k_ms": ri_ms,
            "elasticity": el_b,
            "el_lo_jk46": el_b - t45 * el_se46,
            "el_hi_jk46": el_b + t45 * el_se46,
            "el_lo_jk15": el_b - t14 * el_se15,
            "el_hi_jk15": el_b + t14 * el_se15,
            "mde_jk46": 2.8 * el_se46,
            "mde_jk15": 2.8 * el_se15,
        }

    track1_summary = pl.DataFrame([
        analyze_track1_spec("B_primary_hours", "hours_full_fy", "x_us_skill_1", 2025, 2026, log_rate=False),
        analyze_track1_spec("B_primary_cert", "cert_full_fy", "x_us_skill_1", 2025, 2026, log_rate=False),
        analyze_track1_spec("B_primary_log_rate_hours", "hours_full_fy", "ln_x_us_skill_1", 2025, 2026, log_rate=True),
        analyze_track1_spec("B_primary_log_rate_cert", "cert_full_fy", "ln_x_us_skill_1", 2025, 2026, log_rate=True),
        analyze_track1_spec("placebo_fy24_25_hours", "hours_full_fy", "x_us_skill_1", 2024, 2025, log_rate=False),
        analyze_track1_spec("placebo_fy24_25_cert", "cert_full_fy", "x_us_skill_1", 2024, 2025, log_rate=False),
    ])
    track1_summary.write_csv(WORK_DIR / "track1_region_inference.csv")
    print(f"Pillar 1 complete: {track1_summary.height} Track 1 specifications estimated.")
    return (track1_summary,)


@app.cell
def _(
    B_RI_DRAWS,
    RI_SEED,
    WORK_DIR,
    build_fe_design_matrix,
    fein_clean,
    fwl_residualize_weighted,
    jax,
    jnp,
    make_within_region_permutations,
    multi_regs,
    np,
    panel_clean,
    panel_raw,
    pl,
    sp_stats,
    time,
):
    # Pillar 2: Employer crew-size transitions (state_rule_2026) — raw float comparator vs integer-rounded
    def analyze_crew_cells_gspace(
        trans_df: pl.DataFrame,
        sample_label: str,
        outcomes: list[str],
        weight_col: str | None = None,
    ) -> list[dict]:
        sub = trans_df.filter(pl.col("aewr_region_id").is_in(multi_regs))
        if weight_col is None:
            sub = sub.with_columns(pl.lit(1.0).alias("_wt"))
        elif weight_col == "cap100":
            sub = sub.with_columns(pl.col("w0").clip(upper_bound=100.0).alias("_wt"))
        else:
            sub = sub.with_columns(pl.col(weight_col).cast(pl.Float64).alias("_wt"))

        cell_df = (
            sub.group_by(["state_fips", "aewr_region_id", "t", "size", "dln"])
            .agg(
                [((pl.col(y) * pl.col("_wt")).sum() / pl.col("_wt").sum()).alias(y) for y in outcomes]
                + [pl.col("_wt").sum().alias("n")]
            )
            .sort(["aewr_region_id", "state_fips", "t", "size"])
        )
        st_table = (
            cell_df.filter(pl.col("t") == 2026)
            .select(["aewr_region_id", "state_fips", "dln"])
            .unique()
            .sort(["aewr_region_id", "state_fips"])
        )
        states = st_table["state_fips"].to_numpy()
        reg_of_st = st_table["aewr_region_id"].to_numpy()
        d_actual = st_table["dln"].to_numpy().astype(np.float64)
        uniq_regs, reg_idx_st = np.unique(reg_of_st, return_inverse=True)
        g_states = len(states)
        n_regs = len(uniq_regs)
        if g_states != 46 or n_regs != 15:
            raise ValueError(f"Expected 46 states / 15 regions, got {g_states}/{n_regs}")

        state_to_pos = {s: i for i, s in enumerate(states)}
        cell_st_pos = np.array([state_to_pos[s] for s in cell_df["state_fips"].to_numpy()], dtype=np.int32)
        cell_t = cell_df["t"].to_numpy()
        cell_reg = cell_df["aewr_region_id"].to_numpy()
        weights = cell_df["n"].to_numpy().astype(np.float64)
        n_obs_total = float(weights.sum())

        Z = np.zeros((cell_df.height, g_states), dtype=np.float64)
        mask_26 = cell_t == 2026
        Z[mask_26, cell_st_pos[mask_26]] = 1.0
        Y_mat = np.column_stack([cell_df[y].to_numpy().astype(np.float64) for y in outcomes])
        X_fe = build_fe_design_matrix(cell_df)

        res_full = fwl_residualize_weighted(X_fe, np.hstack([Z, Y_mat]), weights)
        Z_tilde = res_full[:, :g_states]
        Y_tilde = res_full[:, g_states:]
        A0 = (Z_tilde * weights[:, None]).T @ Z_tilde
        Q0 = (Z_tilde * weights[:, None]).T @ Y_tilde

        b_loo_46 = np.zeros((g_states, len(outcomes)), dtype=np.float64)
        for s_i, st_code in enumerate(states):
            keep = cell_df["state_fips"].to_numpy() != st_code
            w_k = weights[keep]
            res_k = fwl_residualize_weighted(X_fe[keep], np.hstack([Z[keep] @ d_actual[:, None], Y_mat[keep]]), w_k)
            xk = res_k[:, 0]
            yk = res_k[:, 1:]
            b_loo_46[s_i] = (xk * w_k) @ yk / np.sum(w_k * xk * xk)

        A0_loo = np.zeros((n_regs, g_states, g_states), dtype=np.float64)
        Q0_loo = np.zeros((n_regs, g_states, len(outcomes)), dtype=np.float64)
        for r_i, r_code in enumerate(uniq_regs):
            keep = cell_reg != r_code
            w_k = weights[keep]
            res_k = fwl_residualize_weighted(X_fe[keep], np.hstack([Z[keep], Y_mat[keep]]), w_k)
            Zk = res_k[:, :g_states]
            Yk = res_k[:, g_states:]
            A0_loo[r_i] = (Zk * w_k[:, None]).T @ Zk
            Q0_loo[r_i] = (Zk * w_k[:, None]).T @ Yk

        b_act = (d_actual @ Q0) / float(d_actual @ A0 @ d_actual)
        b_loo_15 = (
            np.einsum("g,rgo->ro", d_actual, Q0_loo)
            / np.einsum("g,rgh,h->r", d_actual, A0_loo, d_actual)[:, None]
        )

        t0_ri = time.perf_counter()
        perm_idx = jnp.asarray(
            make_within_region_permutations(reg_idx_st, B_RI_DRAWS, RI_SEED),
            dtype=jnp.int32,
        )
        d_j = jnp.asarray(d_actual, dtype=jnp.float64)
        A0_j = jnp.asarray(A0, dtype=jnp.float64)
        Q0_j = jnp.asarray(Q0, dtype=jnp.float64)
        A0_loo_j = jnp.asarray(A0_loo, dtype=jnp.float64)
        Q0_loo_j = jnp.asarray(Q0_loo, dtype=jnp.float64)

        @jax.jit
        def eval_perm_batch(idx_batch):
            D = d_j[idx_batch]
            num_full = D @ Q0_j
            den_full = jnp.sum((D @ A0_j) * D, axis=1, keepdims=True)
            b_full = num_full / jnp.maximum(den_full, 1e-18)
            num_loo = jnp.einsum("bg,rgo->bro", D, Q0_loo_j)
            den_loo = jnp.einsum("bg,rgh,bh->br", D, A0_loo_j, D)[:, :, None]
            b_loo = num_loo / jnp.maximum(den_loo, 1e-18)
            se_loo = jnp.sqrt(
                (n_regs - 1.0) / n_regs * jnp.sum((b_loo - jnp.mean(b_loo, axis=1, keepdims=True)) ** 2, axis=1)
            )
            return b_full, b_full / jnp.maximum(se_loo, 1e-18)

        b_perms_list = []
        t_perms_list = []
        for start in range(0, B_RI_DRAWS, 20_000):
            bp, tp = eval_perm_batch(perm_idx[start : start + 20_000])
            b_perms_list.append(np.asarray(bp))
            t_perms_list.append(np.asarray(tp))
        b_perms = np.vstack(b_perms_list)
        t_perms = np.vstack(t_perms_list)
        ri_ms = (time.perf_counter() - t0_ri) * 1000.0

        ar_pos = int(np.flatnonzero(states == "05")[0])
        ar_reg_pos = int(reg_idx_st[ar_pos])
        t45 = float(sp_stats.t.ppf(0.975, df=g_states - 1))
        t14 = float(sp_stats.t.ppf(0.975, df=n_regs - 1))

        rows = []
        for oi, y_name in enumerate(outcomes):
            b_val = float(b_act[oi])
            dev46 = b_loo_46[:, oi] - b_loo_46[:, oi].mean()
            se46 = float(np.sqrt((g_states - 1.0) / g_states * np.sum(dev46**2)))
            p46 = float(2.0 * sp_stats.t.sf(abs(b_val / se46), df=g_states - 1))
            ar_share_46 = float((dev46[ar_pos] ** 2) / np.sum(dev46**2))

            dev15 = b_loo_15[:, oi] - b_loo_15[:, oi].mean()
            se15 = float(np.sqrt((n_regs - 1.0) / n_regs * np.sum(dev15**2)))
            p15 = float(2.0 * sp_stats.t.sf(abs(b_val / se15), df=n_regs - 1))
            t_obs = b_val / se15
            ar_reg_share_15 = float((dev15[ar_reg_pos] ** 2) / np.sum(dev15**2))

            p_ri_unstud = float((1.0 + np.sum(np.abs(b_perms[:, oi]) >= abs(b_val) - 1e-12)) / (B_RI_DRAWS + 1.0))
            p_ri_stud15 = float((1.0 + np.sum(np.abs(t_perms[:, oi]) >= abs(t_obs) - 1e-12)) / (B_RI_DRAWS + 1.0))
            rows.append({
                "sample": sample_label,
                "outcome": y_name,
                "n": n_obs_total,
                "b_pp10": b_val * 10.0,
                "se_jk46_pp10": se46 * 10.0,
                "lo_jk46_pp10": (b_val - t45 * se46) * 10.0,
                "hi_jk46_pp10": (b_val + t45 * se46) * 10.0,
                "p_jk46": p46,
                "se_jk15_pp10": se15 * 10.0,
                "lo_jk15_pp10": (b_val - t14 * se15) * 10.0,
                "hi_jk15_pp10": (b_val + t14 * se15) * 10.0,
                "p_jk15": p15,
                "ar_var_share_46": ar_share_46,
                "ar_reg_var_share_15": ar_reg_share_15,
                "p_ri_100k_unstud": p_ri_unstud,
                "p_ri_100k_stud_jk15": p_ri_stud15,
                "ri_100k_ms": ri_ms,
            })
        return rows

    crew_outcomes = ["net", "keep", "up", "down_returning", "exit"]
    crew_rows = []
    crew_rows.extend(analyze_crew_cells_gspace(panel_raw, "all_raw_float_comparator", crew_outcomes))
    crew_rows.extend(analyze_crew_cells_gspace(panel_clean, "all_int_rounded", crew_outcomes))
    crew_rows.extend(analyze_crew_cells_gspace(panel_clean.filter(~pl.col("flc")), "no_contractors_int", ["net", "keep", "up"]))
    crew_rows.extend(analyze_crew_cells_gspace(panel_clean, "weighted_cap100_int", ["net", "keep", "up"], weight_col="cap100"))
    crew_rows.extend(analyze_crew_cells_gspace(panel_clean, "weighted_w0_full_int", ["net", "keep", "up"], weight_col="w0"))
    crew_rows.extend(analyze_crew_cells_gspace(fein_clean, "fein_fy24_26_int", ["net", "keep", "up", "exit"]))

    crew_summary = pl.DataFrame(crew_rows)
    crew_summary.write_csv(WORK_DIR / "crew_transitions_jk15_ri100k.csv")
    print(f"Pillar 2 complete: {crew_summary.height} crew-transition rows estimated.")
    return (crew_summary,)


@app.cell
def _(WORK_DIR, fein_clean, np, panel_clean, pl, sp_stats):
    # Pillar 3: Strictly pre-policy (FY2011-FY2025) spell-duration adjustment hazard h(d)
    pre = (
        panel_clean.filter(pl.col("t") <= 2025)
        .sort(["id", "state_fips", "t"])
        .select(["id", "state_fips", "t", "w0", "w1", "exit", "keep", "size", "flc", "n_cases"])
    )
    ids_arr = pre["id"].to_numpy()
    st_arr = pre["state_fips"].to_numpy()
    t_arr = pre["t"].to_numpy()
    keep_arr = pre["keep"].to_numpy()

    n_rows = len(t_arr)
    spell_d = np.ones(n_rows, dtype=np.int32)
    left_censored = np.zeros(n_rows, dtype=np.bool_)

    prev_key = None
    prev_t = -999
    prev_keep = False
    cur_d = 1
    cur_lc = False

    for i in range(n_rows):
        key = (ids_arr[i], st_arr[i])
        t_cur = int(t_arr[i])
        if key == prev_key and t_cur == prev_t + 1 and prev_keep:
            cur_d += 1
        else:
            cur_d = 1
            cur_lc = t_cur == 2011
        spell_d[i] = cur_d
        left_censored[i] = cur_lc
        prev_key = key
        prev_t = t_cur
        prev_keep = bool(keep_arr[i] == 1.0)

    spells = pre.with_columns(
        pl.Series("spell_d", spell_d),
        pl.Series("spell_d_cap", np.minimum(spell_d, 6)),
        pl.Series("left_censored", left_censored),
        (1.0 - pl.col("keep")).alias("changed_or_exit"),
        pl.when(pl.col("exit") == 0.0)
        .then((pl.col("w1") != pl.col("w0")).cast(pl.Float64))
        .otherwise(None)
        .alias("adj_cond_ret"),
        pl.when((pl.col("exit") == 0.0) & (pl.col("w1") != pl.col("w0")))
        .then((pl.col("w1").log() - pl.col("w0").log()).abs())
        .otherwise(None)
        .alias("abs_dln_cond_adj"),
        pl.when(pl.col("flc")).then(pl.lit("H-2ALC")).otherwise(pl.lit("Direct")).alias("emp_mode"),
        pl.when(pl.col("n_cases") == 1).then(pl.lit("1_case")).otherwise(pl.lit("multi_case")).alias("case_mode"),
    )

    size_labels = {1: "1-4", 2: "5-9", 3: "10-24", 4: "25-99", 5: "100+"}

    def summarize_hazard(df_sp: pl.DataFrame, group_cols: list[str], tag: str) -> pl.DataFrame:
        return (
            df_sp.group_by(group_cols + ["spell_d_cap"])
            .agg(
                pl.len().alias("n_at_risk"),
                (pl.col("exit") == 0.0).sum().alias("n_returning"),
                pl.col("adj_cond_ret").mean().alias("h_adj_cond_ret"),
                pl.col("changed_or_exit").mean().alias("h_any_or_exit"),
                pl.col("exit").mean().alias("h_exit"),
                pl.col("abs_dln_cond_adj").mean().alias("mean_abs_dln_adj"),
            )
            .with_columns(pl.lit(tag).alias("sample_tag"))
            .sort(group_cols + ["spell_d_cap"])
        )

    sp_clean = spells.filter(~pl.col("left_censored"))
    haz_by_size = summarize_hazard(sp_clean, ["size"], "non_left_censored_fy11_25")
    haz_by_size_all = summarize_hazard(spells, ["size"], "all_spells_fy11_25")
    haz_by_size_mode = summarize_hazard(sp_clean, ["emp_mode", "size"], "non_left_censored_by_mode")
    haz_by_size_case = summarize_hazard(sp_clean, ["case_mode", "size"], "non_left_censored_by_cases")
    haz_exact_small = summarize_hazard(
        sp_clean.filter(pl.col("w0").is_in([1.0, 2.0, 3.0, 4.0, 5.0])).with_columns(
            pl.col("w0").cast(pl.Int32).alias("exact_w0")
        ),
        ["exact_w0"],
        "exact_small_integers",
    )

    haz_by_size.write_csv(WORK_DIR / "stickiness_hazard_by_size.csv")
    haz_by_size_all.write_csv(WORK_DIR / "stickiness_hazard_by_size_all.csv")
    haz_by_size_mode.write_csv(WORK_DIR / "stickiness_hazard_by_mode_size.csv")
    haz_by_size_case.write_csv(WORK_DIR / "stickiness_hazard_by_cases_size.csv")
    haz_exact_small.write_csv(WORK_DIR / "stickiness_hazard_exact_small_int.csv")

    def cluster_slope_test(sub_df: pl.DataFrame) -> dict:
        s = sub_df.filter((pl.col("exit") == 0.0) & (pl.col("spell_d") <= 5))
        x = s["spell_d"].to_numpy().astype(np.float64)
        y = s["adj_cond_ret"].to_numpy().astype(np.float64)
        cid = s["id"].to_numpy()
        X = np.column_stack([np.ones_like(x), x])
        xtx_inv = np.linalg.inv(X.T @ X)
        beta = xtx_inv @ (X.T @ y)
        resid = y - X @ beta
        _, inv_c = np.unique(cid, return_inverse=True)
        n_cl = int(inv_c.max()) + 1
        scores = X * resid[:, None]
        cl_scores = np.zeros((n_cl, 2), dtype=np.float64)
        np.add.at(cl_scores, inv_c, scores)
        dof_adj = (n_cl / max(n_cl - 1, 1)) * ((len(y) - 1) / max(len(y) - 2, 1))
        vcov = dof_adj * (xtx_inv @ (cl_scores.T @ cl_scores) @ xtx_inv)
        se = float(np.sqrt(vcov[1, 1]))
        slope = float(beta[1])
        t_val = slope / se
        p_val = float(2.0 * sp_stats.t.sf(abs(t_val), df=max(n_cl - 1, 1)))
        by_d = {int(d): float(y[x == d].mean()) for d in range(1, 6)}
        return {
            "n_ret": len(y),
            "n_employers": n_cl,
            "h_d1": by_d[1],
            "h_d2": by_d[2],
            "h_d3": by_d[3],
            "h_d4": by_d[4],
            "h_d5": by_d[5],
            "slope_per_yr": slope,
            "se_cluster_emp": se,
            "t_stat": t_val,
            "p_val": p_val,
        }

    slope_rows = []
    for sz in range(1, 6):
        slope_rows.append({"group": "All", "size_bin": size_labels[sz], **cluster_slope_test(sp_clean.filter(pl.col("size") == sz))})
        for mode in ("Direct", "H-2ALC"):
            slope_rows.append({
                "group": mode,
                "size_bin": size_labels[sz],
                **cluster_slope_test(sp_clean.filter((pl.col("size") == sz) & (pl.col("emp_mode") == mode))),
            })
    hazard_slopes = pl.DataFrame(slope_rows)
    hazard_slopes.write_csv(WORK_DIR / "stickiness_hazard_slope_tests.csv")

    f25 = fein_clean.filter((pl.col("t") == 2025) & (pl.col("exit") == 0.0)).select(["id", "state_fips", pl.col("keep").alias("kept_24_25")])
    f26 = fein_clean.filter((pl.col("t") == 2026) & (pl.col("exit") == 0.0)).join(f25, on=["id", "state_fips"], how="inner")
    fein_haz = (
        f26.group_by(["size", "kept_24_25"])
        .agg(pl.len().alias("n_ret"), (1.0 - pl.col("keep")).mean().alias("h_adj_25_26"))
        .sort(["size", "kept_24_25"])
    )
    fein_haz.write_csv(WORK_DIR / "stickiness_fein_crosscheck.csv")
    print(f"Pillar 3 complete: {hazard_slopes.height} employer-clustered hazard slope tests computed.")
    return fein_haz, haz_by_size, hazard_slopes


@app.cell
def _(
    B_RI_DRAWS,
    RI_SEED,
    WORK_DIR,
    build_fe_design_matrix,
    fwl_residualize_weighted,
    jax,
    jnp,
    json,
    make_within_region_permutations,
    multi_regs,
    np,
    panel_clean,
    pl,
    sp_stats,
    time,
):
    # Pillar 4: Vectorized jax.vmap Kim-Wooldridge Nonlinear Logit QMLE CDF-DiD on DHS g_it
    CDF_CUTOFFS = [
        ("c_m2.00_exit", -2.0 + 1e-12),
        ("c_m1.00", -1.0),
        ("c_m0.50", -0.5),
        ("c_m0.25", -0.25),
        ("c_m0.10", -0.10),
        ("c_0_minus", -1e-9),
        ("c_0_plus", 1e-9),
        ("c_p0.10", 0.10),
        ("c_p0.25", 0.25),
        ("c_p0.50", 0.50),
        ("c_p1.00", 1.00),
    ]

    max_gn_records = {}

    def run_kim_wooldridge_cdf_did(
        trans_df: pl.DataFrame,
        run_label: str,
        weight_mode: str = "equal",
        placebo_2025: bool = False,
    ) -> tuple[pl.DataFrame, dict]:
        sub = trans_df.filter(pl.col("aewr_region_id").is_in(multi_regs))
        if placebo_2025:
            d26_map = sub.filter(pl.col("t") == 2026).select(["state_fips", pl.col("dln").alias("dln_26")]).unique()
            sub = (
                sub.filter(pl.col("t") <= 2025)
                .join(d26_map, on="state_fips", how="inner")
                .with_columns(
                    pl.when(pl.col("t") == 2025).then(pl.col("dln_26")).otherwise(pl.col("dln")).alias("dln")
                )
                .drop("dln_26")
            )
            post_year = 2025
        else:
            post_year = 2026

        if weight_mode == "equal":
            sub = sub.with_columns(pl.lit(1.0).alias("_wt"))
        elif weight_mode == "cap100":
            sub = sub.with_columns(pl.col("w0").clip(upper_bound=100.0).alias("_wt"))
        elif weight_mode == "w0_full":
            sub = sub.with_columns(pl.col("w0").cast(pl.Float64).alias("_wt"))
        else:
            raise ValueError(f"Unknown weight_mode: {weight_mode}")

        cdf_exprs = [
            ((pl.col("g_dhs") <= thresh).cast(pl.Float64) * pl.col("_wt")).sum().alias(f"S_{name}")
            for name, thresh in CDF_CUTOFFS
        ]
        cell_df = (
            sub.group_by(["state_fips", "aewr_region_id", "t", "size", "dln"])
            .agg(cdf_exprs + [pl.col("_wt").sum().alias("W")])
            .sort(["aewr_region_id", "state_fips", "t", "size"])
        )

        st_table = (
            cell_df.filter(pl.col("t") == post_year)
            .select(["aewr_region_id", "state_fips", "dln"])
            .unique()
            .sort(["aewr_region_id", "state_fips"])
        )
        states = st_table["state_fips"].to_numpy()
        reg_of_st = st_table["aewr_region_id"].to_numpy()
        d_actual = st_table["dln"].to_numpy().astype(np.float64)
        uniq_regs, reg_idx_st = np.unique(reg_of_st, return_inverse=True)
        g_states = len(states)
        n_regs = len(uniq_regs)

        state_to_pos = {s: i for i, s in enumerate(states)}
        cell_st_pos = np.array([state_to_pos[s] for s in cell_df["state_fips"].to_numpy()], dtype=np.int32)
        cell_t = cell_df["t"].to_numpy()
        reg_to_pos = {r: i for i, r in enumerate(uniq_regs)}
        cell_reg_pos = np.array([reg_to_pos[r] for r in cell_df["aewr_region_id"].to_numpy()], dtype=np.int32)
        W_np = cell_df["W"].to_numpy().astype(np.float64)
        S_np = np.column_stack([cell_df[f"S_{name}"].to_numpy().astype(np.float64) for name, _ in CDF_CUTOFFS])
        n_cuts = len(CDF_CUTOFFS)

        X_fe_raw = build_fe_design_matrix(cell_df)
        u_fe, s_fe, _ = np.linalg.svd(X_fe_raw, full_matrices=False)
        X_fe_basis = u_fe[:, s_fe > s_fe[0] * 1e-11]
        p_fe = X_fe_basis.shape[1]

        Z_np = np.zeros((cell_df.height, g_states), dtype=np.float64)
        mask_post = cell_t == post_year
        Z_np[mask_post, cell_st_pos[mask_post]] = 1.0
        x_treat_np = Z_np @ d_actual

        X_fe_j = jnp.asarray(X_fe_basis, dtype=jnp.float64)
        X_full_j = jnp.column_stack([jnp.asarray(x_treat_np, dtype=jnp.float64), X_fe_j])
        W_j = jnp.asarray(W_np, dtype=jnp.float64)
        S_j = jnp.asarray(S_np, dtype=jnp.float64)
        post_mask_j = jnp.asarray(mask_post, dtype=jnp.float64)
        cell_reg_j = jnp.asarray(cell_reg_pos, dtype=jnp.int32)

        fe_ridge_full = jnp.concatenate([jnp.array([0.0]), jnp.full((p_fe,), 1e-6, dtype=jnp.float64)])
        fe_ridge_null = jnp.full((p_fe,), 1e-6, dtype=jnp.float64)

        def solve_logit_qmle(X_mat, ridge_diag, S_col, W_vec, obs_mask, theta_init=None):
            Wm = W_vec * obs_mask
            Sm = S_col * obs_mask
            theta0 = jnp.zeros((X_mat.shape[1],), dtype=jnp.float64) if theta_init is None else theta_init

            def neg_obj(theta):
                eta = X_mat @ theta
                return jnp.sum(Wm * jnp.logaddexp(0.0, eta) - Sm * eta) + 0.5 * jnp.sum(ridge_diag * theta * theta)

            def step(carry):
                it, theta, _gnorm = carry
                eta = X_mat @ theta
                p = jax.nn.sigmoid(eta)
                g_neg = X_mat.T @ (Wm * p - Sm) + ridge_diag * theta
                w_irls = Wm * p * (1.0 - p)
                H = (X_mat.T * w_irls[None, :]) @ X_mat + jnp.diag(ridge_diag + 1e-10)
                delta = -jnp.linalg.solve(H, g_neg)
                alpha0 = jnp.minimum(1.0, 5.0 / jnp.maximum(jnp.max(jnp.abs(X_mat @ delta)), 1e-12))
                f0 = neg_obj(theta)
                slope = jnp.dot(g_neg, delta)

                def bt_cond(bt_c):
                    k, a = bt_c
                    return jnp.logical_and(
                        neg_obj(theta + a * delta) > f0 + 1e-4 * a * slope + 1e-12 * jnp.maximum(1.0, jnp.abs(f0)),
                        k < 15,
                    )

                _, alpha = jax.lax.while_loop(bt_cond, lambda c: (c[0] + 1, c[1] * 0.5), (0, alpha0))
                gnorm_new = jnp.max(jnp.abs(g_neg)) / jnp.maximum(jnp.sum(Wm), 1.0)
                return (it + 1, theta + alpha * delta, gnorm_new)

            _, theta_opt, final_gn = jax.lax.while_loop(
                lambda c: jnp.logical_and(c[0] < 50, c[2] > 1e-12),
                step,
                (0, theta0, jnp.float64(1.0)),
            )
            return theta_opt, final_gn

        @jax.jit
        def fit_all_cuts_logit(obs_mask, theta_inits):
            def fit_one(S_col, th0):
                theta, gn = solve_logit_qmle(X_full_j, fe_ridge_full, S_col, W_j, obs_mask, th0)
                beta = theta[0]
                p = jax.nn.sigmoid(jnp.clip(X_full_j @ theta, -25.0, 25.0))
                w_post = W_j * post_mask_j * obs_mask
                ape_per_10pct_cut = (
                    jnp.sum(w_post * p * (1.0 - p)) / jnp.maximum(jnp.sum(w_post), 1e-12)
                ) * beta * (-0.10) * 100.0
                base_cdf = jnp.sum(S_col * post_mask_j * obs_mask) / jnp.maximum(jnp.sum(w_post), 1e-12)
                return beta, ape_per_10pct_cut, base_cdf, gn, theta

            return jax.vmap(fit_one, in_axes=(1, 0))(S_j, theta_inits)

        t0_kw = time.perf_counter()
        ones_mask = jnp.ones((cell_df.height,), dtype=jnp.float64)
        zero_inits = jnp.zeros((n_cuts, 1 + p_fe), dtype=jnp.float64)
        _beta_full, ape_full, base_cdf_full, gn_full, theta_full = fit_all_cuts_logit(ones_mask, zero_inits)
        reg_obs_masks = (cell_reg_j[None, :] != jnp.arange(n_regs)[:, None]).astype(jnp.float64)
        _, ape_loo_15, _, gn_loo, _ = jax.lax.map(lambda m: fit_all_cuts_logit(m, theta_full), reg_obs_masks)
        kw_jk_s = time.perf_counter() - t0_kw

        max_gn_full = float(jnp.max(gn_full))
        max_gn_loo = float(jnp.max(gn_loo))
        if max_gn_full >= 1e-9 or max_gn_loo >= 1e-9:
            raise RuntimeError(f"Logit QMLE failed convergence in {run_label}: {max_gn_full}, {max_gn_loo}")

        ape_full_np = np.asarray(ape_full)
        ape_loo_np = np.asarray(ape_loo_15)
        base_cdf_np = np.asarray(base_cdf_full)
        se_ape_jk15 = np.sqrt(
            (n_regs - 1.0) / n_regs * np.sum((ape_loo_np - ape_loo_np.mean(axis=0, keepdims=True)) ** 2, axis=0)
        )
        p_ape_jk15 = 2.0 * sp_stats.t.sf(np.abs(ape_full_np / np.maximum(se_ape_jk15, 1e-12)), df=n_regs - 1)

        t0_ri = time.perf_counter()

        @jax.jit
        def fit_all_cuts_null():
            def fit_null_one(S_col):
                theta0, gn0 = solve_logit_qmle(X_fe_j, fe_ridge_null, S_col, W_j, ones_mask)
                p0 = jax.nn.sigmoid(jnp.clip(X_fe_j @ theta0, -25.0, 25.0))
                return W_j * p0 * (1.0 - p0), S_col - W_j * p0, gn0

            return jax.vmap(fit_null_one, in_axes=1)(S_j)

        w0_all, r0_all, gn0_all = fit_all_cuts_null()
        max_gn_null = float(jnp.max(gn0_all))
        if max_gn_null >= 1e-9:
            raise RuntimeError(f"Restricted-null Logit QMLE failed in {run_label}: {max_gn_null}")
        max_gn_records[run_label] = {"full": max_gn_full, "loo": max_gn_loo, "null": max_gn_null}

        w0_np = np.asarray(w0_all)
        r0_np = np.asarray(r0_all)
        Q0_kw = np.zeros((n_cuts, g_states), dtype=np.float64)
        A0_kw = np.zeros((n_cuts, g_states, g_states), dtype=np.float64)
        Q0_kw_loo = np.zeros((n_cuts, n_regs, g_states), dtype=np.float64)
        A0_kw_loo = np.zeros((n_cuts, n_regs, g_states, g_states), dtype=np.float64)
        ridge_eye = 1e-6 * np.eye(p_fe, dtype=np.float64)

        def fast_w_resid_z(Xf: np.ndarray, Zf: np.ndarray, wf: np.ndarray) -> np.ndarray:
            Xw = Xf * wf[:, None]
            coef = np.linalg.solve(Xf.T @ Xw + ridge_eye, Xw.T @ Zf)
            return Zf - Xf @ coef

        for ci in range(n_cuts):
            wc = np.maximum(w0_np[ci], 1e-12)
            Z_res = fast_w_resid_z(X_fe_basis, Z_np, wc)
            Q0_kw[ci] = Z_res.T @ r0_np[ci]
            A0_kw[ci] = (Z_res * wc[:, None]).T @ Z_res
            for ri in range(n_regs):
                keep = cell_reg_pos != ri
                wk = wc[keep]
                Zk_res = fast_w_resid_z(X_fe_basis[keep], Z_np[keep], wk)
                Q0_kw_loo[ci, ri] = Zk_res.T @ r0_np[ci, keep]
                A0_kw_loo[ci, ri] = (Zk_res * wk[:, None]).T @ Zk_res

        Y_cdf_rates = S_np / np.maximum(W_np[:, None], 1e-12)
        res_lin = fwl_residualize_weighted(X_fe_basis, np.hstack([x_treat_np[:, None], Y_cdf_rates]), W_np)
        x_lin = res_lin[:, 0]
        lin_pp10_cut = (((x_lin * W_np) @ res_lin[:, 1:]) / np.sum(W_np * x_lin * x_lin)) * (-10.0)

        perm_idx = jnp.asarray(
            make_within_region_permutations(reg_idx_st, B_RI_DRAWS, RI_SEED),
            dtype=jnp.int32,
        )
        d_j = jnp.asarray(d_actual, dtype=jnp.float64)
        Q0_j = jnp.asarray(Q0_kw, dtype=jnp.float64)
        A0_j = jnp.asarray(A0_kw, dtype=jnp.float64)
        Q0_loo_j = jnp.asarray(Q0_kw_loo, dtype=jnp.float64)
        A0_loo_j = jnp.asarray(A0_kw_loo, dtype=jnp.float64)

        @jax.jit
        def eval_kw_ri_chunk(D_mat):
            b_sc = jnp.einsum("bg,cg->bc", D_mat, Q0_j) / jnp.maximum(
                jnp.einsum("bg,cgh,bh->bc", D_mat, A0_j, D_mat), 1e-18
            )
            b_l = jnp.einsum("bg,crg->bcr", D_mat, Q0_loo_j) / jnp.maximum(
                jnp.einsum("bg,crgh,bh->bcr", D_mat, A0_loo_j, D_mat), 1e-18
            )
            se_l = jnp.sqrt(
                (n_regs - 1.0) / n_regs * jnp.sum((b_l - jnp.mean(b_l, axis=2, keepdims=True)) ** 2, axis=2)
            )
            return b_sc, b_sc / jnp.maximum(se_l, 1e-18)

        b_obs_sc, t_obs_sc = eval_kw_ri_chunk(d_j[None, :])
        b_obs_sc_np = np.asarray(b_obs_sc)[0]
        t_obs_sc_np = np.asarray(t_obs_sc)[0]

        ge_b = np.zeros(n_cuts, dtype=np.int64)
        ge_t = np.zeros(n_cuts, dtype=np.int64)
        sup_t_obs = float(np.max(np.abs(t_obs_sc_np)))
        ge_sup_t = 0
        for start in range(0, B_RI_DRAWS, 10_000):
            bp, tp = eval_kw_ri_chunk(d_j[perm_idx[start : start + 10_000]])
            bp_np = np.asarray(bp)
            tp_np = np.asarray(tp)
            ge_b += np.sum(np.abs(bp_np) >= np.abs(b_obs_sc_np)[None, :] - 1e-12, axis=0)
            ge_t += np.sum(np.abs(tp_np) >= np.abs(t_obs_sc_np)[None, :] - 1e-12, axis=0)
            ge_sup_t += int(np.sum(np.max(np.abs(tp_np), axis=1) >= sup_t_obs - 1e-12))

        p_ri_b = (1.0 + ge_b) / (B_RI_DRAWS + 1.0)
        p_ri_t = (1.0 + ge_t) / (B_RI_DRAWS + 1.0)
        p_uniform_ks = float((1.0 + ge_sup_t) / (B_RI_DRAWS + 1.0))
        ri_ms = (time.perf_counter() - t0_ri) * 1000.0

        t14 = float(sp_stats.t.ppf(0.975, df=n_regs - 1))
        rows = [
            {
                "run": run_label,
                "cutoff_name": cname,
                "cutoff_g": thresh,
                "post_cdf_baseline": float(base_cdf_np[ci]),
                "kw_ape_pp_per_10pct_cut": float(ape_full_np[ci]),
                "kw_se_jk15_pp": float(se_ape_jk15[ci]),
                "kw_lo_jk15_pp": float(ape_full_np[ci] - t14 * se_ape_jk15[ci]),
                "kw_hi_jk15_pp": float(ape_full_np[ci] + t14 * se_ape_jk15[ci]),
                "kw_p_jk15": float(p_ape_jk15[ci]),
                "linear_fwl_pp_per_10pct_cut": float(lin_pp10_cut[ci]),
                "p_ri_100k_unstud": float(p_ri_b[ci]),
                "p_ri_100k_stud_jk15": float(p_ri_t[ci]),
                "p_uniform_ks_sup_t_100k": p_uniform_ks,
            }
            for ci, (cname, thresh) in enumerate(CDF_CUTOFFS)
        ]
        meta = {
            "run": run_label,
            "n_cells": cell_df.height,
            "total_weight": float(W_np.sum()),
            "sup_t_obs": sup_t_obs,
            "p_uniform_ks_sup_t_100k": p_uniform_ks,
            "kw_jk15_sec": kw_jk_s,
            "ri_100k_ms": ri_ms,
        }
        return pl.DataFrame(rows), meta

    cdf_runs = [
        ("equal_emp_fy11_26", panel_clean, "equal", False),
        ("weighted_cap100_fy11_26", panel_clean, "cap100", False),
        ("weighted_w0_full_fy11_26", panel_clean, "w0_full", False),
        ("small_sticky_1_4_fy11_26", panel_clean.filter(pl.col("size") == 1), "equal", False),
        ("medium_5_24_fy11_26", panel_clean.filter(pl.col("size").is_in([2, 3])), "equal", False),
        ("large_fluid_25plus_fy11_26", panel_clean.filter(pl.col("size") >= 4), "equal", False),
        ("placebo_equal_fy11_25", panel_clean, "equal", True),
        ("placebo_small_1_4_fy11_25", panel_clean.filter(pl.col("size") == 1), "equal", True),
    ]
    cdf_dfs = []
    cdf_metas = []
    for label, df_in, wmode, is_plac in cdf_runs:
        df_out, meta_out = run_kim_wooldridge_cdf_did(df_in, label, weight_mode=wmode, placebo_2025=is_plac)
        cdf_dfs.append(df_out)
        cdf_metas.append(meta_out)

    cdf_all = pl.concat(cdf_dfs)
    cdf_meta_df = pl.DataFrame(cdf_metas)
    cdf_all.write_csv(WORK_DIR / "cdf_did_kim_wooldridge.csv")
    cdf_meta_df.write_csv(WORK_DIR / "cdf_did_uniform_ks.csv")
    (WORK_DIR / "estimation_diagnostics.json").write_text(
        json.dumps({"cdf_did_max_grad_norms": max_gn_records}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Pillar 4 complete: {cdf_all.height} CDF-DiD rows across {cdf_meta_df.height} specifications.")
    return cdf_all, cdf_meta_df


if __name__ == "__main__":
    app.run()
