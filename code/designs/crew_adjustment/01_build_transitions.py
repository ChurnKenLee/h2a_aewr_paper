"""Stage 01: Verify cached inputs, audit worker-count float dust, and build transition panels."""

import marimo

__generated_with = "0.18.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import datetime as dt
    import hashlib
    import json
    import os
    from pathlib import Path

    import numpy as np
    import polars as pl
    import us

    from h2a.geography import normalize_geo_code
    from h2a.paths import INTERMEDIATE, PROCESSED, ROOT

    work_env = os.environ.get("CREW_ADJUSTMENT_WORK")
    if not work_env:
        raise ValueError("CREW_ADJUSTMENT_WORK environment variable must be set")
    WORK_DIR = Path(work_env).resolve()
    if WORK_DIR == ROOT or ROOT in WORK_DIR.parents:
        raise ValueError("CREW_ADJUSTMENT_WORK must live outside the repository root")
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    return (
        INTERMEDIATE,
        PROCESSED,
        ROOT,
        WORK_DIR,
        dt,
        hashlib,
        json,
        normalize_geo_code,
        np,
        pl,
        us,
    )


@app.cell
def _(ROOT, WORK_DIR, dt, hashlib, json):
    # Verify bit-for-bit SHA-256 invariance of all 9 active policy_2025 inputs + 2 reusable filer caches
    vintage_path = ROOT / "code" / "designs" / "policy_2025" / "sources" / "input_vintage.json"
    vintage = json.loads(vintage_path.read_text(encoding="utf-8"))

    def sha256_file(path):
        with path.open("rb") as fh:
            return hashlib.file_digest(fh, "sha256").hexdigest()

    verified_inputs = []
    for entry in vintage["inputs"]:
        fpath = ROOT / entry["path"]
        actual = sha256_file(fpath)
        if actual != entry["sha256"]:
            raise ValueError(f"Frozen policy_2025 input hash mismatch: {entry['path']}")
        verified_inputs.append({"path": entry["path"], "sha256": actual, "kind": "policy2025_input"})

    for entry in vintage["reusable_caches"]:
        fpath = ROOT / entry["destination"]
        actual = sha256_file(fpath)
        if actual != entry["sha256"]:
            raise ValueError(f"Frozen policy_2025 cache hash mismatch: {entry['destination']}")
        verified_inputs.append({"path": entry["destination"], "sha256": actual, "kind": "policy2025_cache"})

    (WORK_DIR / "inputs_verified.json").write_text(
        json.dumps(
            {
                "recorded_at": dt.datetime.now(dt.UTC).isoformat(),
                "policy2025_inputs_verified": len(vintage["inputs"]),
                "policy2025_caches_verified": len(vintage["reusable_caches"]),
                "entries": verified_inputs,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"Verified {len(vintage['inputs'])}/9 policy_2025 inputs and "
        f"{len(vintage['reusable_caches'])}/2 reusable filer caches bit-for-bit."
    )
    return (verified_inputs,)


@app.cell
def _(INTERMEDIATE, PROCESSED, WORK_DIR, dt, json, normalize_geo_code, pl):
    # Build canonical state x year statutory AEWR series (FY2010-FY2025 FLS + FY2026 Oct 2 US Skill-I)
    cty = pl.read_parquet(
        PROCESSED / "county_year_panel.parquet",
        columns=["state_fips", "aewr_region_id", "year", "aewr"],
    ).with_columns(
        pl.col("state_fips")
        .map_elements(lambda v: normalize_geo_code(v, "state_fips"), return_dtype=pl.String)
        .alias("state_fips"),
        pl.col("aewr_region_id")
        .map_elements(lambda v: normalize_geo_code(v, "aewr_region_id"), return_dtype=pl.String)
        .alias("aewr_region_id"),
    )

    st_reg = (
        cty.select(["state_fips", "aewr_region_id"])
        .filter(pl.col("aewr_region_id").is_not_null())
        .unique()
        .sort("state_fips")
    )
    if st_reg["state_fips"].is_duplicated().any():
        raise ValueError("Non-unique state_fips -> aewr_region_id mapping")

    reg_counts = st_reg.group_by("aewr_region_id").len()
    multi_regs = sorted(reg_counts.filter(pl.col("len") > 1)["aewr_region_id"].to_list())
    if len(multi_regs) != 15:
        raise ValueError(f"Expected 15 multi-state former AEWR regions, got {len(multi_regs)}")

    pre_rates = (
        cty.filter((pl.col("year").is_between(2010, 2025)) & pl.col("aewr").is_finite())
        .select(["state_fips", pl.col("year").cast(pl.Int32), pl.col("aewr").cast(pl.Float64)])
        .unique()
    )

    d0 = dt.date(2026, 4, 1)
    r26_raw = pl.read_parquet(INTERMEDIATE / "aewr_occupation_skill_rates.parquet")
    r26 = (
        r26_raw.filter(
            (pl.col("soc_code") == "FIELD_LIVESTOCK_COMBINED")
            & (pl.col("source_sheet").str.strip_chars() == "Statewide 655.120(b)(1)(i)")
            & (pl.col("worker_category").cast(pl.String).str.strip_chars().str.to_uppercase() == "US")
            & (pl.col("skill_level").cast(pl.String) == "1")
            & (pl.col("effective_start").cast(pl.Date) <= d0)
            & (
                pl.col("effective_end_exclusive").is_null()
                | (pl.col("effective_end_exclusive").cast(pl.Date) > d0)
            )
        )
        .select(
            pl.col("state_fips")
            .map_elements(lambda v: normalize_geo_code(v, "state_fips"), return_dtype=pl.String)
            .alias("state_fips"),
            pl.lit(2026).cast(pl.Int32).alias("year"),
            pl.col("hourly_aewr").cast(pl.Float64).alias("aewr"),
        )
        .unique()
    )
    if r26["state_fips"].is_duplicated().any():
        raise ValueError("Duplicate FY2026 state_fips rates")

    rates = (
        pl.concat([pre_rates, r26])
        .join(st_reg.select("state_fips"), on="state_fips", how="inner")
        .sort(["state_fips", "year"])
    )
    if rates.select(["state_fips", "year"]).is_duplicated().any():
        raise ValueError("Duplicate (state_fips, year) in statutory rate schedule")

    dose = (
        rates.join(
            rates.select(
                "state_fips",
                (pl.col("year") + 1).alias("year"),
                pl.col("aewr").alias("lag_aewr"),
            ),
            on=["state_fips", "year"],
            how="inner",
        )
        .select(
            "state_fips",
            pl.col("year").cast(pl.Int32).alias("t"),
            (pl.col("aewr").log() - pl.col("lag_aewr").log()).alias("dln"),
        )
        .join(st_reg, on="state_fips", how="inner")
        .sort(["state_fips", "t"])
    )

    dose.write_parquet(WORK_DIR / "rates_state_year.parquet")
    (WORK_DIR / "multi_regions.json").write_text(
        json.dumps({"multi_regions": multi_regs}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Built statutory state-year dose panel: {dose.height} rows, {len(multi_regs)} multi-state regions.")
    return dose, multi_regs, st_reg


@app.cell
def _(INTERMEDIATE, WORK_DIR, dose, normalize_geo_code, pl, us):
    # State abbreviation -> canonical 2-digit string FIPS via `us` + h2a.geography
    abbr_rows = []
    for st_obj in us.STATES:
        if st_obj.abbr and st_obj.fips:
            abbr_rows.append({
                "worksite_state": st_obj.abbr,
                "state_fips": normalize_geo_code(st_obj.fips, "state_fips"),
            })
    xw_st = pl.DataFrame(abbr_rows)

    # Modal worksite state per (fiscal_year, case_number), deterministic tie-break on worksite_state
    ws_modal = (
        pl.read_parquet(
            INTERMEDIATE / "h2a_disclosure_records.parquet",
            columns=["fiscal_year", "case_number", "worksite_state"],
        )
        .group_by(["fiscal_year", "case_number", "worksite_state"])
        .len()
        .sort(
            ["fiscal_year", "case_number", "len", "worksite_state"],
            descending=[False, False, True, False],
            nulls_last=True,
        )
        .unique(subset=["fiscal_year", "case_number"], keep="first", maintain_order=True)
        .select(["fiscal_year", "case_number", "worksite_state"])
    )

    fc_raw = pl.read_parquet(
        INTERMEDIATE / "policy_2025" / "filer" / "filer_cases.parquet",
        columns=["fiscal_year", "case_number", "certified_workers", "labor_contractor", "fein"],
    )
    ids = pl.read_parquet(
        INTERMEDIATE / "policy_2025" / "filer" / "filer_ids.parquet",
        columns=["fiscal_year", "case_number", "filer_R7"],
    )

    # Audit IEEE-754 float dust in filer_cases.certified_workers across FY2010-FY2026
    dust_by_fy = (
        fc_raw.filter((pl.col("fiscal_year").is_between(2010, 2026)) & (pl.col("certified_workers") > 0))
        .with_columns((pl.col("certified_workers") - pl.col("certified_workers").round(0)).abs().alias("dust"))
        .group_by("fiscal_year")
        .agg(
            pl.len().alias("n_cases"),
            (pl.col("dust") > 0.0).sum().alias("n_nonint"),
            (pl.col("dust") > 0.0).mean().alias("share_nonint"),
            pl.col("dust").max().alias("max_dust"),
            (pl.col("dust") > 1e-6).sum().alias("n_dust_gt_1e6"),
        )
        .sort("fiscal_year")
    )
    if dust_by_fy.height != 17:
        raise ValueError(f"Expected 17 fiscal years in float-dust audit, got {dust_by_fy.height}")
    if int(dust_by_fy["n_dust_gt_1e6"].sum()) != 0:
        raise ValueError("Unexpected non-integer worker count > 1e-6 from integer")
    dust_by_fy.write_csv(WORK_DIR / "audit_float_dust_by_fy.csv")

    fc = (
        fc_raw.join(ids, on=["fiscal_year", "case_number"], how="inner")
        .join(ws_modal, on=["fiscal_year", "case_number"], how="left")
        .join(xw_st, on="worksite_state", how="inner")
        .filter(pl.col("certified_workers") > 0)
        .with_columns(
            pl.col("certified_workers").round(0).alias("certified_workers_int"),
            pl.col("fein").fill_null("").str.replace_all(r"[^0-9]", "").alias("_fein_digits"),
        )
        .with_columns(
            pl.when(pl.col("_fein_digits").str.len_chars() == 9)
            .then(pl.col("_fein_digits"))
            .otherwise(None)
            .alias("fein9")
        )
        .drop("_fein_digits")
    )

    def build_transitions(id_col: str, yr_range: tuple[int, int], round_workers: bool) -> pl.DataFrame:
        wcol = "certified_workers_int" if round_workers else "certified_workers"
        u = (
            fc.filter(pl.col(id_col).is_not_null() & pl.col("fiscal_year").is_between(yr_range[0], yr_range[1]))
            .with_columns(pl.col(id_col).cast(pl.String).alias("id"))
            .group_by(["id", "state_fips", pl.col("fiscal_year").cast(pl.Int32).alias("year")])
            .agg(
                pl.col(wcol).sum().alias("w"),
                pl.len().alias("n_cases"),
                (pl.col("labor_contractor").fill_null(False)).any().alias("flc"),
            )
        )
        if u.select(["id", "state_fips", "year"]).is_duplicated().any():
            raise ValueError(f"Duplicate (id, state_fips, year) keys for {id_col}")

        base = u.select(
            "id",
            "state_fips",
            (pl.col("year") + 1).alias("t"),
            pl.col("w").alias("w0"),
            "n_cases",
            "flc",
        ).filter(pl.col("t") <= yr_range[1])

        nxt = u.select("id", "state_fips", pl.col("year").alias("t"), pl.col("w").alias("w1"))

        tr = (
            base.join(nxt, on=["id", "state_fips", "t"], how="left")
            .with_columns(
                pl.col("w1").is_null().cast(pl.Float64).alias("exit"),
                pl.col("w1").fill_null(0.0).alias("w1"),
            )
            .with_columns(
                (pl.col("w1") == pl.col("w0")).cast(pl.Float64).alias("keep"),
                (pl.col("w1") > pl.col("w0")).cast(pl.Float64).alias("up"),
                ((pl.col("w1") < pl.col("w0")) & (pl.col("exit") == 0.0)).cast(pl.Float64).alias("down_returning"),
                pl.when(pl.col("w1") > pl.col("w0"))
                .then(1.0)
                .when(pl.col("w1") < pl.col("w0"))
                .then(-1.0)
                .otherwise(0.0)
                .alias("net"),
                ((pl.col("w1") - pl.col("w0")) / (0.5 * (pl.col("w1") + pl.col("w0")))).alias("g_dhs"),
                pl.when(pl.col("w0") <= 4.0)
                .then(1)
                .when(pl.col("w0") <= 9.0)
                .then(2)
                .when(pl.col("w0") <= 24.0)
                .then(3)
                .when(pl.col("w0") <= 99.0)
                .then(4)
                .otherwise(5)
                .cast(pl.Int32)
                .alias("size"),
            )
            .join(dose, on=["state_fips", "t"], how="inner")
            .sort(["id", "state_fips", "t"])
        )
        if tr.select(["id", "state_fips", "t"]).is_duplicated().any():
            raise ValueError(f"Duplicate transition keys for {id_col}")
        return tr

    panel_raw = build_transitions("filer_R7", (2010, 2026), round_workers=False)
    panel_clean = build_transitions("filer_R7", (2010, 2026), round_workers=True)
    fein_clean = build_transitions("fein9", (2024, 2026), round_workers=True)

    # Exact float-dust keep-rate understatement by year and size bin (FY2025-FY2026)
    dust_impact = (
        panel_raw.filter((pl.col("exit") == 0.0) & pl.col("t").is_in([2025, 2026]))
        .group_by(["t", "size"])
        .agg(pl.len().alias("n_ret"), pl.col("keep").mean().alias("keep_raw_float"))
        .join(
            panel_clean.filter((pl.col("exit") == 0.0) & pl.col("t").is_in([2025, 2026]))
            .group_by(["t", "size"])
            .agg(pl.col("keep").mean().alias("keep_int_rounded")),
            on=["t", "size"],
            how="inner",
        )
        .with_columns((pl.col("keep_int_rounded") - pl.col("keep_raw_float")).alias("keep_understatement"))
        .sort(["t", "size"])
    )
    if dust_impact.height != 10:
        raise ValueError(f"Expected 10 rows in dust_impact, got {dust_impact.height}")

    dust_impact.write_csv(WORK_DIR / "audit_float_dust_keep_impact.csv")
    panel_raw.write_parquet(WORK_DIR / "transitions_r7_raw.parquet")
    panel_clean.write_parquet(WORK_DIR / "transitions_r7_clean.parquet")
    fein_clean.write_parquet(WORK_DIR / "transitions_fein_clean.parquet")

    print(
        f"Stage 01 complete: R7 clean={panel_clean.height:,} transitions, "
        f"FEIN clean={fein_clean.height:,} transitions; "
        f"FY26 keep understatement={dust_impact.filter(pl.col('t') == 2026)['keep_understatement'].min()*100:.2f}--"
        f"{dust_impact.filter(pl.col('t') == 2026)['keep_understatement'].max()*100:.2f} pp."
    )
    return dust_by_fy, dust_impact, fein_clean, panel_clean, panel_raw


if __name__ == "__main__":
    app.run()
