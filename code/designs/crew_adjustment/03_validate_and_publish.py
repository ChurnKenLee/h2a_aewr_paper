"""Stage 03: Fail-closed validation, fixture parity checks, and publication of crew_adjustment products."""

import marimo

__generated_with = "0.18.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import datetime as dt
    import hashlib
    import json
    import os
    import shutil
    from pathlib import Path

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import polars as pl

    from h2a.geography import assert_geo_columns
    from h2a.paths import OUTPUTS, ROOT

    work_env = os.environ.get("CREW_ADJUSTMENT_WORK")
    if not work_env:
        raise ValueError("CREW_ADJUSTMENT_WORK environment variable must be set")
    WORK_DIR = Path(work_env).resolve()
    if WORK_DIR == ROOT or ROOT in WORK_DIR.parents:
        raise ValueError("CREW_ADJUSTMENT_WORK must live outside the repository root")

    BRANCH_DIR = ROOT / "code" / "designs" / "crew_adjustment"
    FIXTURE_DIR = BRANCH_DIR / "tests" / "fixtures"
    design = json.loads((BRANCH_DIR / "design.json").read_text(encoding="utf-8"))
    TOL = float(design["equivalence_tolerance"])
    bootstrap_mode = os.environ.get("CA_BOOTSTRAP_FIXTURES") == "1"

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

    def sha256_file(path: Path) -> str:
        with path.open("rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()

    return (
        BRANCH_DIR,
        FIXTURE_DIR,
        OUTPUTS,
        ROOT,
        TOL,
        WORK_DIR,
        assert_geo_columns,
        bootstrap_mode,
        design,
        dt,
        json,
        np,
        pl,
        plt,
        sha256_file,
        shutil,
    )


@app.cell
def _(
    FIXTURE_DIR,
    OUTPUTS,
    ROOT,
    TOL,
    WORK_DIR,
    assert_geo_columns,
    bootstrap_mode,
    design,
    json,
    np,
    pl,
    sha256_file,
    shutil,
):
    checks = []

    def record_check(name: str, passed: bool, detail: str) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
        if not passed:
            raise AssertionError(f"Validation failed [{name}]: {detail}")

    # 1. Bit-for-bit SHA-256 invariance of all 9 active policy_2025 inputs + 2 reusable filer caches
    vintage = json.loads((ROOT / "code" / "designs" / "policy_2025" / "sources" / "input_vintage.json").read_text(encoding="utf-8"))
    n_inp_ok = 0
    for entry in vintage["inputs"]:
        actual = sha256_file(ROOT / entry["path"])
        record_check(f"policy2025_input_{entry['path']}", actual == entry["sha256"], f"sha256={actual[:12]}")
        n_inp_ok += 1
    n_cache_ok = 0
    for entry in vintage["reusable_caches"]:
        actual = sha256_file(ROOT / entry["destination"])
        record_check(f"policy2025_cache_{entry['destination']}", actual == entry["sha256"], f"sha256={actual[:12]}")
        n_cache_ok += 1
    policy2025_all_9_inputs_intact = (n_inp_ok == 9) and (n_cache_ok == 2)
    record_check("policy2025_all_9_inputs_intact", policy2025_all_9_inputs_intact, f"{n_inp_ok}/9 inputs, {n_cache_ok}/2 caches")

    # 2. Canonical string FIPS & unique transition keys
    panel_clean = pl.read_parquet(WORK_DIR / "transitions_r7_clean.parquet")
    assert_geo_columns(panel_clean, ["state_fips", "aewr_region_id"])
    dup_keys = panel_clean.select(["id", "state_fips", "t"]).is_duplicated().any()
    record_check("transitions_r7_unique_keys_and_geo", (not dup_keys) and (panel_clean.height > 0), f"rows={panel_clean.height}")

    # 3. Expected row counts across all 9 canonical ledgers
    expected_rows = design["expected_rows"]
    tables = {}
    for _stem, exp_n in expected_rows.items():
        df = pl.read_csv(WORK_DIR / f"{_stem}.csv")
        tables[_stem] = df
        record_check(f"row_count_{_stem}", df.height == exp_n, f"got={df.height}, expected={exp_n}")

    # 4. Convergence gate (< 1e-9 gradient norm on all 8 Kim-Wooldridge Logit QMLE runs)
    diag = json.loads((WORK_DIR / "estimation_diagnostics.json").read_text(encoding="utf-8"))
    worst_gn = max(
        max(v["full"], v["loo"], v["null"])
        for v in diag["cdf_did_max_grad_norms"].values()
    )
    record_check("logit_qmle_convergence", worst_gn < 1e-9, f"worst_grad_norm={worst_gn:.3e}")

    # 5. Independent < 1e-10 parity check against published policy_2025/quantity_estimates.csv
    p25_q = pl.read_csv(OUTPUTS / "tables" / "policy_2025" / "quantity_estimates.csv")
    t1_map = {
        "B_primary_hours": ("B_primary", "hours", "fy2025_2026"),
        "B_primary_cert": ("B_primary", "cert", "fy2025_2026"),
        "B_primary_log_rate_hours": ("B_primary_log_rate", "hours", "fy2025_2026"),
        "B_primary_log_rate_cert": ("B_primary_log_rate", "cert", "fy2025_2026"),
        "placebo_fy24_25_hours": ("placebo_fy2024_fy2025", "hours", "placebo_fy2024_2025"),
        "placebo_fy24_25_cert": ("placebo_fy2024_fy2025", "cert", "placebo_fy2024_2025"),
    }
    t1_by_spec = {r["spec"]: r for r in tables["track1_region_inference"].to_dicts()}
    max_t1_diff = 0.0
    for our_spec, (p_spec, p_out, p_con) in t1_map.items():
        ref = p25_q.filter(
            (pl.col("specification") == p_spec)
            & (pl.col("outcome") == p_out)
            & (pl.col("contrast") == p_con)
            & (pl.col("window") == "full_fy")
        ).row(0, named=True)
        ours = t1_by_spec[our_spec]
        d_b = abs(ours["b"] - float(ref["estimate"]))
        d_se = abs(ours["se_jk46"] - float(ref["se_jackknife"]))
        d_el = abs(ours["elasticity"] - float(ref["elasticity"]))
        max_t1_diff = max(max_t1_diff, d_b, d_se, d_el)
        record_check(
            f"policy2025_parity_{our_spec}",
            max(d_b, d_se, d_el) < TOL,
            f"d_b={d_b:.2e}, d_se46={d_se:.2e}, d_el={d_el:.2e}",
        )

    # 6. Independent NumPy lstsq spot-check on all_int_rounded (net, up) directly from transitions_r7_clean
    multi_regs = json.loads((WORK_DIR / "multi_regions.json").read_text(encoding="utf-8"))["multi_regions"]
    sub = panel_clean.filter(pl.col("aewr_region_id").is_in(multi_regs))
    cell_chk = (
        sub.group_by(["state_fips", "aewr_region_id", "t", "size", "dln"])
        .agg(
            pl.col("net").mean().alias("net"),
            pl.col("up").mean().alias("up"),
            pl.len().cast(pl.Float64).alias("n"),
        )
        .sort(["aewr_region_id", "state_fips", "t", "size"])
    )
    n_c = cell_chk.height
    fe_cols = []
    for arr in (
        cell_chk["state_fips"].to_numpy(),
        (cell_chk["aewr_region_id"] + "_" + cell_chk["t"].cast(pl.String)).to_numpy(),
        (cell_chk["size"].cast(pl.String) + "_" + cell_chk["t"].cast(pl.String)).to_numpy(),
    ):
        _, inv = np.unique(arr, return_inverse=True)
        mat = np.zeros((n_c, int(inv.max()) + 1), dtype=np.float64)
        mat[np.arange(n_c), inv] = 1.0
        fe_cols.append(mat)
    X_indep = np.hstack([cell_chk["dln"].to_numpy()[:, None]] + fe_cols)
    sw = np.sqrt(cell_chk["n"].to_numpy())
    _crew_idx = {(r["sample"], r["outcome"]): r for r in tables["crew_transitions_jk15_ri100k"].to_dicts()}
    for y_nm in ("net", "up"):
        coef_ind, *_ = np.linalg.lstsq(X_indep * sw[:, None], cell_chk[y_nm].to_numpy() * sw, rcond=None)
        b_ind_pp10 = float(coef_ind[0] * 10.0)
        b_our_pp10 = float(_crew_idx[("all_int_rounded", y_nm)]["b_pp10"])
        diff_ind = abs(b_ind_pp10 - b_our_pp10)
        record_check(f"independent_lstsq_{y_nm}", diff_ind < TOL, f"diff={diff_ind:.2e}")

    # 7. Exact 1e-10 fixture parity (ignoring non-deterministic timing columns)
    TIMING_COLS = {"ri_100k_ms", "kw_jk15_sec"}
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    if bootstrap_mode:
        for _stem in expected_rows:
            shutil.copy2(WORK_DIR / f"{_stem}.csv", FIXTURE_DIR / f"{_stem}.csv")
        record_check("fixture_bootstrap_mode", True, f"Bootstrapped {len(expected_rows)} reference fixtures")
    else:
        for _stem, df_cur in tables.items():
            fpath = FIXTURE_DIR / f"{_stem}.csv"
            if not fpath.exists():
                raise FileNotFoundError(f"Missing reference fixture {fpath}; run with CA_BOOTSTRAP_FIXTURES=1")
            df_fix = pl.read_csv(fpath)
            record_check(f"fixture_shape_{_stem}", df_cur.shape == df_fix.shape, f"{df_cur.shape} vs {df_fix.shape}")
            max_diff = 0.0
            for col in df_cur.columns:
                if col in TIMING_COLS:
                    continue
                if df_cur[col].dtype.is_numeric():
                    a = df_cur[col].to_numpy().astype(np.float64)
                    b = df_fix[col].to_numpy().astype(np.float64)
                    nan_match = np.array_equal(np.isnan(a), np.isnan(b))
                    if not nan_match:
                        raise AssertionError(f"NaN mismatch in {_stem}.{col}")
                    valid = ~np.isnan(a)
                    if np.any(valid):
                        max_diff = max(max_diff, float(np.max(np.abs(a[valid] - b[valid]))))
                else:
                    if df_cur[col].to_list() != df_fix[col].to_list():
                        raise AssertionError(f"String mismatch in {_stem}.{col}")
            record_check(f"fixture_parity_{_stem}", max_diff < TOL, f"max_abs_diff={max_diff:.2e}")

    print(f"All {len(checks)} fail-closed validation checks PASSED (max policy_2025 parity diff={max_t1_diff:.2e}).")
    return checks, max_t1_diff, tables


@app.cell
def _(OUTPUTS, WORK_DIR, checks, tables, np, plt, shutil):
    # Publish ONLY after validation cell succeeds!
    out_csv_dir = OUTPUTS / "tables" / "crew_adjustment"
    out_tab_dir = OUTPUTS / "tables"
    out_fig_dir = OUTPUTS / "figures"
    out_rep_dir = OUTPUTS / "reports"
    for d in (out_csv_dir, out_tab_dir, out_fig_dir, out_rep_dir):
        d.mkdir(parents=True, exist_ok=True)

    published_files = []
    for stem in tables:
        dst = out_csv_dir / f"{stem}.csv"
        shutil.copy2(WORK_DIR / f"{stem}.csv", dst)
        published_files.append(dst)

    def stars(p: float) -> str:
        if p < 0.01:
            return "***"
        if p < 0.05:
            return "**"
        if p < 0.10:
            return "*"
        return ""

    # --- Table 1: Track 1 15-Region Inference & 100k RI ---
    spec_labels = {
        "B_primary_hours": "PPML certified hours (linear \\$/hr)",
        "B_primary_log_rate_hours": "PPML certified hours ($\\ln$ statutory rate)",
        "B_primary_cert": "PPML certified positions (linear \\$/hr)",
        "B_primary_log_rate_cert": "PPML certified positions ($\\ln$ statutory rate)",
        "placebo_fy24_25_hours": "Placebo FY2024--FY2025: certified hours",
        "placebo_fy24_25_cert": "Placebo FY2024--FY2025: certified positions",
    }
    by_spec = {r["spec"]: r for r in tables["track1_region_inference"].to_dicts()}

    def fmt_t1(r: dict) -> str:
        se_drop = (1.0 - r["se_ratio_15_over_46"]) * 100.0
        return (
            f"{spec_labels[r['spec']]} & {r['elasticity']:.3f}{stars(r['p_jk15'])} & "
            f"[{r['el_lo_jk46']:.2f}, {r['el_hi_jk46']:.2f}] & "
            f"[{r['el_lo_jk15']:.2f}, {r['el_hi_jk15']:.2f}] & "
            f"-{se_drop:.1f}\\% & {r['mde_jk46']:.2f} $\\rightarrow$ {r['mde_jk15']:.2f} & "
            f"{r['p_ri_100k_stud_jk15']:.3f} & {r['p_ri_5k_exact_newton']:.3f} & "
            f"{r['az_nm_var_share_15']*100:.1f}\\% \\\\"
        )

    _t1 = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Track 1 County H-2A Quantity Response: 15-Former-Region Jackknife and 100,000-Draw Stratified Randomization Inference}",
        r"\label{tab:crew_adjustment_track1_region_inference}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccccccc}",
        r"\toprule",
        r"Specification & Elasticity & 46-State 95\% CI & 15-Region 95\% CI & SE Change & MDE (46 $\rightarrow$ 15) & $p_{\text{RI,100k}}$ (Stud.) & $p_{\text{RI,5k}}$ (Exact) & AZ--NM Share \\",
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Panel A: Complete FY2025--FY2026 County PPML (2,921 counties, 46 states, 15 former AEWR regions)}} \\",
    ]
    for sp in ("B_primary_hours", "B_primary_log_rate_hours", "B_primary_cert", "B_primary_log_rate_cert"):
        _t1.append(fmt_t1(by_spec[sp]))
    _t1.extend([
        r"\midrule",
        r"\multicolumn{9}{l}{\textit{Panel B: Pre-Policy Placebo (FY2024--FY2025, FY2026 within-region doses assigned to FY2025)}} \\",
        fmt_t1(by_spec["placebo_fy24_25_hours"]),
        fmt_t1(by_spec["placebo_fy24_25_cert"]),
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"",
        r"\begin{minipage}{0.98\linewidth}",
        r"\vspace{0.4em}\footnotesize",
        r"\textit{Notes:} Exact algebraic reproduction of Track 1 county PPML (\texttt{policy\_2025}, County and Former-Region $\times$ FY fixed effects) comparing published delete-one-state jackknife (46 states, $t(45)$) against design-consistent delete-one-former-region jackknife (15 multi-state regions, $t(14)$). Under Former-Region $\times$ FY fixed effects, five regions are two-state dyads (AZ--NM, OR--WA, NC--VA, OK--TX, IA--MO; 37.8\% of sample hours); deleting either state removes the exact same pairwise contrast twice, mechanically inflating 46-state jackknife variance by more than $2\times$ on dyads. $p_{\text{RI,100k}}$ (Stud.) reports two-sided 100,000-draw within-former-region restricted-null $G$-space Fisher randomization $p$-values studentized by the 15-region jackknife; $p_{\text{RI,5k}}$ (Exact) reports 5,000 exact nonlinear Newton PPML permutations (unstudentized, matching the 100k unstudentized $G$-space $p$-values within 0.004). AZ--NM Share is the share of 15-region jackknife variance carried by the AZ--NM region (Bell--McCaffrey effective degrees of freedom $= 1.29$ for primary hours, $p_{\text{BM}} = 0.715$). Stars denote 15-region jackknife significance ($^{*}p<0.10$, $^{**}p<0.05$, $^{***}p<0.01$).",
        r"\end{minipage}",
        r"\end{table}",
    ])
    p_t1 = out_tab_dir / "table_crew_adjustment_track1_region_inference.tex"
    p_t1.write_text("\n".join(_t1) + "\n", encoding="utf-8")
    published_files.append(p_t1)

    # --- Table 2: Crew Transitions + Kim-Wooldridge CDF-DiD ---
    crew_idx = {(r["sample"], r["outcome"]): r for r in tables["crew_transitions_jk15_ri100k"].to_dicts()}
    ks_idx = {r["run"]: r for r in tables["cdf_did_uniform_ks"].to_dicts()}
    cdf_idx = {(r["run"], r["cutoff_name"]): r for r in tables["cdf_did_kim_wooldridge"].to_dicts()}
    d26 = tables["audit_float_dust_keep_impact"].filter(tables["audit_float_dust_keep_impact"]["t"] == 2026)
    u_min = float(d26["keep_understatement"].min()) * 100.0
    u_max = float(d26["keep_understatement"].max()) * 100.0

    def fmt_crew(sample: str, outcome: str, label: str) -> str:
        r = crew_idx[(sample, outcome)]
        b_cut = -r["b_pp10"]
        return (
            f"{label} & {b_cut:+.2f}{stars(r['p_jk15'])} & [{r['se_jk15_pp10']:.2f}] & "
            f"[{-r['hi_jk15_pp10']:+.2f}, {-r['lo_jk15_pp10']:+.2f}] & {r['p_jk15']:.4f} & "
            f"{r['p_ri_100k_stud_jk15']:.4f} & {r['ar_reg_var_share_15']*100:.1f}\\% \\\\"
        )

    def fmt_cdf(run: str, cname: str, flip_to_upper: bool = True) -> str:
        r = cdf_idx[(run, cname)]
        val = -r["kw_ape_pp_per_10pct_cut"] if flip_to_upper else r["kw_ape_pp_per_10pct_cut"]
        return f"{val:+.2f}{stars(r['p_ri_100k_stud_jk15'])} [{r['kw_se_jk15_pp']:.2f}]"

    cdf_run_rows = [
        ("equal_emp_fy11_26", "All employers (equal-weighted)"),
        ("small_sticky_1_4_fy11_26", "Small farms: 1--4 baseline workers"),
        ("medium_5_24_fy11_26", "Medium farms: 5--24 baseline workers"),
        ("large_fluid_25plus_fy11_26", "Large farms: 25+ baseline workers"),
        ("weighted_cap100_fy11_26", "Worker-weighted (capped at 100)"),
        ("weighted_w0_full_fy11_26", "Worker-weighted (uncapped $w_0$)"),
        ("placebo_equal_fy11_25", "Placebo FY2024--25: all employers"),
        ("placebo_small_1_4_fy11_25", "Placebo FY2024--25: small 1--4 farms"),
    ]

    _t2 = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Employer Crew-Size Transitions and Distributional CDF-DiD (Integer-Rounded Counts, 15-Region Jackknife, and 100k Stratified RI)}",
        r"\label{tab:crew_adjustment_transitions_cdf_did}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"\multicolumn{7}{l}{\textit{Panel A: Linear Crew-Size Transitions (\texttt{state\_rule\_2026}, pp shift per 10\% AEWR cut, 15-region CV3J)}} \\",
        r"Sample / Outcome & Effect (pp) & JK15 SE & 95\% JK15 CI & $p_{\text{JK15}}$ & $p_{\text{RI,100k}}$ (Stud.) & AR Reg.\ Share \\",
        r"\midrule",
        fmt_crew("all_int_rounded", "net", "All employers: Raised minus lowered (main)"),
        fmt_crew("all_int_rounded", "keep", "All employers: Kept exact count ($\\Delta w = 0$)"),
        fmt_crew("all_int_rounded", "up", "All employers: Raised count ($\\Delta w > 0$)"),
        fmt_crew("all_int_rounded", "down_returning", "All employers: Lowered, returning ($\\Delta w < 0$)"),
        fmt_crew("all_int_rounded", "exit", "All employers: Did not return (exit)"),
        fmt_crew("no_contractors_int", "up", "Direct growers only (no H-2ALCs): Raised count"),
        fmt_crew("fein_fy24_26_int", "up", "FEIN-linked FY2024--FY2026: Raised count"),
        fmt_crew("weighted_cap100_int", "up", "Worker-weighted (cap 100): Raised count"),
        fmt_crew("weighted_w0_full_int", "up", "Worker-weighted (uncapped $w_0$): Raised count"),
        r"\midrule",
        r"\multicolumn{7}{l}{\textit{Panel B: Kim--Wooldridge Nonlinear Logit QMLE CDF-DiD on DHS Arc-Change $g_{it}$ (pp per 10\% AEWR cut)}} \\",
        r"Sample / Weighting & $\Delta\Pr(\text{Exit})$ & $\Delta\Pr(g > 0)$ & $\Delta\Pr(g > +0.10)$ & $\Delta\Pr(g > +0.25)$ & $\sup_c |t_{\text{JK15}}|$ & Uniform KS $p_{\text{100k}}$ \\",
        r"\midrule",
    ]
    for rkey, rlbl in cdf_run_rows:
        km = ks_idx[rkey]
        wt_val = round(km["total_weight"])
        wt_str = f"$W={wt_val / 1e6:.2f}\\text{{M}}$" if rkey.startswith("weighted_") else f"$N={wt_val:,}$".replace(",", "{,}")
        _t2.append(
            f"{rlbl} ({wt_str}) & "
            f"{fmt_cdf(rkey, 'c_m2.00_exit', flip_to_upper=False)} & "
            f"{fmt_cdf(rkey, 'c_0_plus', flip_to_upper=True)} & "
            f"{fmt_cdf(rkey, 'c_p0.10', flip_to_upper=True)} & "
            f"{fmt_cdf(rkey, 'c_p0.25', flip_to_upper=True)} & "
            f"{km['sup_t_obs']:.2f} & {km['p_uniform_ks_sup_t_100k']:.4f} \\\\"
        )
    _t2.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"",
        r"\begin{minipage}{0.98\linewidth}",
        r"\vspace{0.4em}\footnotesize",
        f"\\textit{{Notes:}} All employer worker counts are rounded to exact integers (\\texttt{{round(0)}}) before differencing to remove IEEE-754 allocation dust ($\\le 3.64 \\times 10^{{-11}}$) present in 14.4\\%--16.9\\% of FY2022--FY2026 cases/year, which otherwise understates FY2026 returning keep rates by {u_min:.1f}--{u_max:.1f} pp across size bins. Signs report the percentage-point shift per 10\\% larger AEWR \\emph{{cut}} ($\\Delta\\ln\\text{{AEWR}} = -0.10$). All models absorb state, former-region $\\times$ year, and size-bin $\\times$ year fixed effects across 46 states (15 former regions). Panel A reports exact 15-region jackknife (CV3J, $t(14)$) SEs, 100,000-draw within-region restricted-null $G$-space studentized RI $p$-values, and the share of 15-region variance carried by Arkansas's region. Panel B fits nonlinear Binomial Logit QMLE CDF-DiD (Kim--Wooldridge) across an 11-point grid on DHS arc-change $g_{{it}} = (w_1 - w_0)/[0.5(w_1 + w_0)] \\in [-2, +2]$, reporting average partial effects (pp per 10\\% cut) with 15-region jackknife SEs in brackets and the uniform Kolmogorov--Smirnov 100k studentized RI $p$-value over all 11 cutoffs. Crucially, the FY2024--25 pre-policy placebo on small 1--4 farms already exhibits $+1.34$ to $+1.40$ pp expansion at $g > 0$ and $g > +0.25$, accounting for three-quarters of the nominal FY2026 small-farm expansion ($+1.70$ to $+1.92$ pp), while medium 5--24 ($p_{{\\text{{KS}}}} = 0.457$), large 25+ ($p_{{\\text{{KS}}}} = 0.771$), and cap-100 worker-weighted ($p_{{\\text{{KS}}}} = 0.488$) distributions are flat null. Under uncapped $w_0$ weighting, the left-tail exit shift ($+0.87$ pp) is driven by a handful of idiosyncratic large firm exits (e.g., Hamilton Growers, 1,072 $\\rightarrow$ 0 in GA). Panel A stars denote 15-region jackknife $p$-values; Panel B stars denote pointwise 100k studentized RI $p$-values ($^{{*}}p<0.10$, $^{{**}}p<0.05$, $^{{***}}p<0.01$).",
        r"\end{minipage}",
        r"\end{table}",
    ])
    p_t2 = out_tab_dir / "table_crew_adjustment_transitions_cdf_did.tex"
    p_t2.write_text("\n".join(_t2) + "\n", encoding="utf-8")
    published_files.append(p_t2)

    # --- Table 3: Stickiness Spell-Duration Hazard h(d) ---
    size_map = {1: "1--4", 2: "5--9", 3: "10--24", 4: "25--99", 5: "100+"}
    haz_size = tables["stickiness_hazard_by_size"]
    jump_idx = {
        (int(r["size"]), int(r["spell_d_cap"])): (
            r["mean_abs_dln_adj"],
            round(r["n_returning"] * r["h_adj_cond_ret"]),
        )
        for r in haz_size.to_dicts()
    }
    fein_idx = {(int(r["size"]), int(r["kept_24_25"])): r["h_adj_25_26"] for r in tables["stickiness_fein_crosscheck"].to_dicts()}
    slope_rows = tables["stickiness_hazard_slope_tests"].to_dicts()

    _t3 = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Decomposing Crew-Size Stickiness: Pre-Policy Adjustment Hazard $h(d)$ by Inaction Spell Duration (FY2011--FY2025)}",
        r"\label{tab:crew_adjustment_stickiness_hazard}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lcccccccccc}",
        r"\toprule",
        r"Group / Size Bin & $N_{\text{ret}}$ & $h(1)$ & $h(2)$ & $h(3)$ & $h(4)$ & $h(5)$ & Slope/yr & Cluster $t$ & Jump $d{=}1\!\rightarrow\!5$ & FEIN $d{=}1/d{\ge}2$ \\",
        r"\midrule",
        r"\multicolumn{11}{l}{\textit{Panel A: All Returning Employers (Non-Left-Censored Spells, FY2011--FY2025)}} \\",
    ]
    for sz_num, sz_lbl in size_map.items():
        r = next(x for x in slope_rows if x["group"] == "All" and x["size_bin"] == sz_lbl.replace("--", "-"))
        j1, _ = jump_idx[(sz_num, 1)]
        j5, n_adj5 = jump_idx[(sz_num, 5)]
        jmp_str = f"{j1:.2f} $\\rightarrow$ {j5:.2f}" if n_adj5 >= 10 else f"{j1:.2f} $\\rightarrow$ {jump_idx[(sz_num, 4)][0]:.2f}$^{{\\dagger}}$"
        _t3.append(
            f"All: {sz_lbl} workers & {int(r['n_ret']):,} & "
            f"{r['h_d1']*100:.1f}\\% & {r['h_d2']*100:.1f}\\% & {r['h_d3']*100:.1f}\\% & "
            f"{r['h_d4']*100:.1f}\\% & {r['h_d5']*100:.1f}\\% & "
            f"{r['slope_per_yr']*100:+.1f} pp & {r['t_stat']:.1f} & "
            f"{jmp_str} & {fein_idx[(sz_num, 0)]*100:.1f}\\% / {fein_idx[(sz_num, 1)]*100:.1f}\\% \\\\"
        )
    _t3.extend([
        r"\midrule",
        r"\multicolumn{11}{l}{\textit{Panel B: Direct Growers vs.\ H-2ALC Contractors Within Size Bins (Non-Left-Censored Spells, FY2011--FY2025)}} \\",
    ])
    for grp_key, grp_lbl in (("Direct", "Direct"), ("H-2ALC", "H-2ALC")):
        for sz_num, sz_lbl in size_map.items():
            r = next(x for x in slope_rows if x["group"] == grp_key and x["size_bin"] == sz_lbl.replace("--", "-"))
            _t3.append(
                f"{grp_lbl}: {sz_lbl} workers & {int(r['n_ret']):,} & "
                f"{r['h_d1']*100:.1f}\\% & {r['h_d2']*100:.1f}\\% & {r['h_d3']*100:.1f}\\% & "
                f"{r['h_d4']*100:.1f}\\% & {r['h_d5']*100:.1f}\\% & "
                f"{r['slope_per_yr']*100:+.1f} pp & {r['t_stat']:.1f} & --- & --- \\\\"
            )
    _t3.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"",
        r"\begin{minipage}{0.98\linewidth}",
        r"\vspace{0.4em}\footnotesize",
        r"\textit{Notes:} Sample covers all strictly pre-reform (FY2011--FY2025) non-left-censored returning employer-state inaction spells using integer-rounded worker counts. $h(d) = \Pr(\Delta w_{it} \neq 0 \mid \text{returning}, \text{frozen } d \text{ years})$ is the empirical adjustment hazard after $d$ consecutive unchanged years. Under homogeneous fixed-cost $(S,s)$ inaction bands with persistent productivity drift, $h(d)$ is strictly \emph{increasing} in $d$; instead, $h(d)$ falls steeply and monotonically in every size bin and within both direct growers and H-2ALCs (all 15 employer-clustered linear trend tests negative, $p \le 4.2 \times 10^{-5}$; $p < 10^{-53}$ in all five pooled bins). Jump $d{=}1 \rightarrow 5$ reports mean conditional log adjustment size $\mathbb{E}[|\Delta\ln w| \mid \Delta w \neq 0, d]$, which also declines with duration ($^{\dagger}$for 100+ workers, $d{=}5$ contains only 3 adjusters, so the endpoint reports $d{=}4$ with 11 adjusters). FEIN $d{=}1 / d{\ge}2$ cross-checks FY2025$\rightarrow$FY2026 adjustment rates on tax-ID-matched employers who changed ($d{=}1$) vs.\ kept ($d{\ge}2$) crew size in FY2024$\rightarrow$FY2025. Together, these diagnostics establish that the 54\% aggregate exact-keep rate reflects permanent employer-volatility heterogeneity and small-integer discreteness rather than uniform fixed adjustment costs.",
        r"\end{minipage}",
        r"\end{table}",
    ])
    p_t3 = out_tab_dir / "table_crew_adjustment_stickiness_hazard.tex"
    p_t3.write_text("\n".join(_t3) + "\n", encoding="utf-8")
    published_files.append(p_t3)

    # --- Figure 1: Hazard h(d) & Conditional Jump Size ---
    _fig1, _ax1 = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=300)
    sz_lbls = {1: "1–4 workers", 2: "5–9 workers", 3: "10–24 workers", 4: "25–99 workers", 5: "100+ workers"}
    colors = {1: "#2b5c8f", 2: "#4f86b5", 3: "#2a9d8f", 4: "#e07a5f", 5: "#b22222"}
    markers = {1: "o", 2: "s", 3: "^", 4: "D", 5: "v"}
    for sz in (1, 2, 3, 4, 5):
        _sub = haz_size.filter((haz_size["size"] == sz) & (haz_size["spell_d_cap"] <= 5)).sort("spell_d_cap")
        d = _sub["spell_d_cap"].to_numpy()
        h = _sub["h_adj_cond_ret"].to_numpy() * 100.0
        n_r = _sub["n_returning"].to_numpy()
        n_adj = np.round(n_r * _sub["h_adj_cond_ret"].to_numpy())
        se_h = np.sqrt(np.maximum((h / 100.0) * (1.0 - h / 100.0) / np.maximum(n_r, 1), 0.0)) * 100.0
        jmp = _sub["mean_abs_dln_adj"].to_numpy()
        _ax1[0].errorbar(d, h, yerr=1.96 * se_h, label=sz_lbls[sz], color=colors[sz], marker=markers[sz], markersize=5, linewidth=1.6, capsize=2.5)
        ok = n_adj >= 10
        _ax1[1].plot(d[ok], jmp[ok], label=sz_lbls[sz], color=colors[sz], marker=markers[sz], markersize=5, linewidth=1.6)
    _ax1[0].set_title("(a) Adjustment Hazard $h(d)$ by Spell Duration", pad=8)
    _ax1[0].set_xlabel("Consecutive unchanged years before transition ($d$)")
    _ax1[0].set_ylabel("Adjustment probability given return (%)")
    _ax1[0].set_xticks([1, 2, 3, 4, 5])
    _ax1[0].set_ylim(15, 100)
    _ax1[0].grid(axis="y", linestyle=":", alpha=0.45)
    _ax1[1].set_title("(b) Conditional Jump Size $\\mathbb{E}[|\\Delta\\ln w| \\mid \\Delta w \\neq 0, d]$", pad=8)
    _ax1[1].set_xlabel("Consecutive unchanged years before transition ($d$)")
    _ax1[1].set_ylabel("Mean absolute log crew change (adjusters)")
    _ax1[1].set_xticks([1, 2, 3, 4, 5])
    _ax1[1].set_ylim(0.10, 0.64)
    _ax1[1].grid(axis="y", linestyle=":", alpha=0.45)
    _h1, _l1 = _ax1[0].get_legend_handles_labels()
    _fig1.legend(_h1, _l1, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.06), columnspacing=1.2, handletextpad=0.5)
    _fig1.tight_layout(w_pad=2.2, rect=(0.0, 0.05, 1.0, 1.0))
    for ext in ("pdf", "png"):
        p_f1 = out_fig_dir / f"fig_crew_adjustment_hazard_stickiness.{ext}"
        _fig1.savefig(p_f1, bbox_inches="tight")
        published_files.append(p_f1)
    plt.close(_fig1)

    # --- Figure 2: Kim-Wooldridge CDF-DiD ---
    cutoff_order = [
        ("c_m2.00_exit", "-2.0\n(Exit)"), ("c_m1.00", "-1.0"), ("c_m0.50", "-0.5"),
        ("c_m0.25", "-0.25"), ("c_m0.10", "-0.10"), ("c_0_minus", "0-"),
        ("c_0_plus", "0+"), ("c_p0.10", "+0.10"), ("c_p0.25", "+0.25"),
        ("c_p0.50", "+0.50"), ("c_p1.00", "+1.0"),
    ]
    x_pos = np.arange(len(cutoff_order))
    x_lbls = [lbl for _, lbl in cutoff_order]
    ks_map = {r["run"]: r["p_uniform_ks_sup_t_100k"] for r in tables["cdf_did_uniform_ks"].to_dicts()}
    cdf_all = tables["cdf_did_kim_wooldridge"]

    def get_upper(run_name: str):
        by_c = {r["cutoff_name"]: r for r in cdf_all.filter(cdf_all["run"] == run_name).to_dicts()}
        return (
            np.array([-by_c[c]["kw_ape_pp_per_10pct_cut"] for c, _ in cutoff_order]),
            np.array([-by_c[c]["kw_hi_jk15_pp"] for c, _ in cutoff_order]),
            np.array([-by_c[c]["kw_lo_jk15_pp"] for c, _ in cutoff_order]),
        )

    _fig2, _ax2 = plt.subplots(1, 2, figsize=(10.2, 4.0), dpi=300, sharey=True)
    e_eq, lo_eq, hi_eq = get_upper("equal_emp_fy11_26")
    e_pl, _, _ = get_upper("placebo_equal_fy11_25")
    _ax2[0].axhline(0.0, color="#333333", linewidth=0.9, linestyle="--")
    _ax2[0].axvline(5.5, color="#888888", linewidth=0.8, linestyle=":")
    _ax2[0].fill_between(x_pos, lo_eq, hi_eq, color="#1f5a99", alpha=0.18)
    _ax2[0].plot(x_pos, e_eq, color="#1f5a99", marker="o", markersize=4.8, linewidth=1.8, label=f"FY2026 equal-employer (KS $p = {ks_map['equal_emp_fy11_26']:.3f}$)")
    _ax2[0].plot(x_pos, e_pl, color="#777777", marker="s", markersize=4.2, linewidth=1.3, linestyle="--", label=f"FY2025 placebo (KS $p = {ks_map['placebo_equal_fy11_25']:.3f}$)")
    _ax2[0].set_title("(a) Equal-Employer Distribution vs. Pre-Policy Placebo", pad=8)
    _ax2[0].set_ylabel("Shift in $\\Pr(g_{it} > c)$ per 10% AEWR cut (pp)")
    _ax2[0].set_xticks(x_pos)
    _ax2[0].set_xticklabels(x_lbls, rotation=35, ha="right")
    _ax2[0].set_xlabel("DHS arc-change cutoff $c$")
    _ax2[0].grid(axis="y", linestyle=":", alpha=0.45)
    _ax2[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=1)

    e_sm, lo_sm, hi_sm = get_upper("small_sticky_1_4_fy11_26")
    e_sm_pl, _, _ = get_upper("placebo_small_1_4_fy11_25")
    e_md, _, _ = get_upper("medium_5_24_fy11_26")
    e_lg, _, _ = get_upper("large_fluid_25plus_fy11_26")
    e_w1, _, _ = get_upper("weighted_cap100_fy11_26")
    _ax2[1].axhline(0.0, color="#333333", linewidth=0.9, linestyle="--")
    _ax2[1].axvline(5.5, color="#888888", linewidth=0.8, linestyle=":")
    _ax2[1].fill_between(x_pos, lo_sm, hi_sm, color="#b22222", alpha=0.14)
    _ax2[1].plot(x_pos, e_sm, color="#b22222", marker="o", markersize=4.8, linewidth=1.8, label=f"Small 1–4 FY26 (KS $p = {ks_map['small_sticky_1_4_fy11_26']:.3f}$)")
    _ax2[1].plot(x_pos, e_sm_pl, color="#b22222", marker="x", markersize=4.8, linewidth=1.2, linestyle="--", alpha=0.75, label=f"Small 1–4 FY25 placebo (KS $p = {ks_map['placebo_small_1_4_fy11_25']:.3f}$)")
    _ax2[1].plot(x_pos, e_md, color="#2a9d8f", marker="^", markersize=4.4, linewidth=1.3, label=f"Medium 5–24 FY26 (KS $p = {ks_map['medium_5_24_fy11_26']:.3f}$)")
    _ax2[1].plot(x_pos, e_lg, color="#555555", marker="D", markersize=4.0, linewidth=1.3, linestyle="-.", label=f"Large 25+ FY26 (KS $p = {ks_map['large_fluid_25plus_fy11_26']:.3f}$)")
    _ax2[1].plot(x_pos, e_w1, color="#d97706", marker="s", markersize=3.8, linewidth=1.3, linestyle=":", label=f"Worker-wt cap 100 (KS $p = {ks_map['weighted_cap100_fy11_26']:.3f}$)")
    _ax2[1].set_title("(b) Size-Bin & Worker-Weighted Decomposition", pad=8)
    _ax2[1].set_xticks(x_pos)
    _ax2[1].set_xticklabels(x_lbls, rotation=35, ha="right")
    _ax2[1].set_xlabel("DHS arc-change cutoff $c$")
    _ax2[1].grid(axis="y", linestyle=":", alpha=0.45)
    _ax2[1].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.34), ncol=2, fontsize=7.6, columnspacing=0.9, handletextpad=0.4)
    _ax2[0].set_ylim(-4.8, 5.2)
    _fig2.tight_layout(w_pad=1.6)
    for ext in ("pdf", "png"):
        p_f2 = out_fig_dir / f"fig_crew_adjustment_kw_cdf_did.{ext}"
        _fig2.savefig(p_f2, bbox_inches="tight")
        published_files.append(p_f2)
    plt.close(_fig2)

    # --- Markdown Report ---
    def md_tbl(df, cols, floatfmt=".4f"):
        return df.select(cols).to_pandas().to_markdown(index=False, floatfmt=floatfmt)

    rep_lines = [
        "# Employer Crew-Size Adjustment, 15-Former-Region Inference, and Distributional CDF-DiD (2010--2026)",
        "",
        f"Standalone post-inspection production branch (`code/designs/crew_adjustment/`). All **{len(checks)}** fail-closed structural, `policy_2025` SHA-256 invariance, independent cross-check, and `1e-10` fixture checks passed.",
        "",
        "## 1. Track 1 County Quantity PPML: 46-State vs. 15-Former-Region CV3J & 100k Stratified RI",
        "",
        md_tbl(
            tables["track1_region_inference"],
            [
                "spec", "elasticity", "el_lo_jk46", "el_hi_jk46", "el_lo_jk15", "el_hi_jk15",
                "se_ratio_15_over_46", "mde_jk46", "mde_jk15", "p_ri_100k_stud_jk15",
                "p_ri_5k_exact_newton", "az_nm_var_share_15",
            ],
        ),
        "",
        "## 2. Employer Crew-Size Transitions (`state_rule_2026`, Integer-Rounded vs. Raw Float)",
        "",
        md_tbl(
            tables["crew_transitions_jk15_ri100k"],
            [
                "sample", "outcome", "b_pp10", "se_jk46_pp10", "p_jk46",
                "se_jk15_pp10", "p_jk15", "p_ri_100k_unstud", "p_ri_100k_stud_jk15",
                "ar_reg_var_share_15",
            ],
        ),
        "",
        "## 3. Pre-Policy Inaction-Spell Adjustment Hazard $h(d)$ (FY2011--FY2025)",
        "",
        md_tbl(
            tables["stickiness_hazard_slope_tests"],
            ["group", "size_bin", "n_ret", "h_d1", "h_d2", "h_d3", "h_d4", "h_d5", "slope_per_yr", "t_stat", "p_val"],
        ),
        "",
        "## 4. Kim--Wooldridge Nonlinear Logit QMLE CDF-DiD on DHS Arc-Changes $g_{it}$",
        "",
        md_tbl(
            tables["cdf_did_uniform_ks"],
            ["run", "n_cells", "total_weight", "sup_t_obs", "p_uniform_ks_sup_t_100k"],
        ),
        "",
        "## 5. Worker-Count Float-Dust Keep-Rate Audit (FY2025--FY2026)",
        "",
        md_tbl(
            tables["audit_float_dust_keep_impact"],
            ["t", "size", "n_ret", "keep_raw_float", "keep_int_rounded", "keep_understatement"],
        ),
        "",
    ]
    p_rep = out_rep_dir / "crew_adjustment.md"
    p_rep.write_text("\n".join(rep_lines), encoding="utf-8")
    published_files.append(p_rep)
    return out_rep_dir, published_files


@app.cell
def _(BRANCH_DIR, ROOT, WORK_DIR, checks, design, dt, json, max_t1_diff, out_rep_dir, published_files, sha256_file):
    inputs_ver = json.loads((WORK_DIR / "inputs_verified.json").read_text(encoding="utf-8"))
    code_files = sorted(
        p for p in [
            BRANCH_DIR / "01_build_transitions.py",
            BRANCH_DIR / "02_estimate_crew_adjustment.py",
            BRANCH_DIR / "03_validate_and_publish.py",
            BRANCH_DIR / "design.json",
            ROOT / "scripts" / "run_crew_adjustment.sh",
        ]
    )
    prov = {
        "design_id": design["id"],
        "status": design["status"],
        "recorded_at": dt.datetime.now(dt.UTC).isoformat(),
        "validation_checks_passed": len(checks),
        "max_policy2025_parity_diff": max_t1_diff,
        "inputs_verified": inputs_ver["entries"],
        "code_sha256": [
            {"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p)} for p in code_files
        ],
        "published_outputs": [
            {"path": str(p.relative_to(ROOT)), "sha256": sha256_file(p), "bytes": p.stat().st_size}
            for p in published_files
        ],
    }
    p_prov = out_rep_dir / "crew_adjustment_provenance.json"
    p_prov.write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    print(f"Published {len(published_files) + 1} byte-verified artifacts; provenance written to {p_prov}.")
    return (p_prov,)


if __name__ == "__main__":
    app.run()
