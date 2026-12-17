# Purpose: Acquire and normalize a filtered IPUMS USA ACS 1-year extract
# (2008-2024) for agricultural wage workers WITH nativity, citizenship,
# arrival year, education, ethnicity, and group-quarters flags.
# Preserves the existing acs_1year_wages extract untouched.
# Outputs: data/intermediate/acs_ag_wages_nativity_micro.parquet.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import hashlib
    import json
    import os
    import time
    from datetime import UTC, datetime

    import marimo as mo
    import polars as pl
    import requests
    from dotenv import load_dotenv

    from h2a.geography import assert_geo_columns, geo_expr
    from h2a.paths import CODE, INTERMEDIATE, RAW, ROOT

    return (
        CODE,
        INTERMEDIATE,
        RAW,
        ROOT,
        UTC,
        assert_geo_columns,
        datetime,
        geo_expr,
        hashlib,
        json,
        load_dotenv,
        mo,
        os,
        pl,
        requests,
        time,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Submit and cache a compact IPUMS USA ACS 1-year extract (`us2008a`--`us2024a`)
    case-selected on agricultural occupations (`OCC2010` in `6040, 6050, 9640`)
    including `CITIZEN`, `BPL`, `YRIMMIG`, `GQ`, `HISPAN`, `EDUC`, and wage
    fields. Leaves the repository's existing `acs_1year_for_wages.parquet`
    untouched.
    """)


@app.cell
def _(CODE, RAW, ROOT, UTC, datetime, hashlib, json, load_dotenv, os, requests, time):
    load_dotenv(ROOT / ".env")
    ipums_key = os.getenv("IPUMS_API_KEY", "").strip()
    acs_raw_dir = RAW / "acs"
    acs_raw_dir.mkdir(parents=True, exist_ok=True)
    csv_gz_path = acs_raw_dir / "acs_1year_ag_nativity_2008_2024.csv.gz"
    meta_path = acs_raw_dir / "acs_1year_ag_nativity_2008_2024_manifest.json"
    spec_path = CODE / "json" / "acs_1year_ag_wages_nativity_extract_spec.json"

    acquire_flag = os.getenv("H2A_ACQUIRE_ACS_NATIVITY", "0") == "1"
    if not csv_gz_path.exists() or acquire_flag:
        if not csv_gz_path.exists() and not acquire_flag:
            raise RuntimeError(
                f"Missing {csv_gz_path}. Set H2A_ACQUIRE_ACS_NATIVITY=1 to request "
                "and download the filtered IPUMS USA agricultural nativity extract."
            )
        if not ipums_key:
            raise RuntimeError("IPUMS_API_KEY must be set in .env or the environment.")

        samples = {f"us{yr}a": {} for yr in range(2008, 2025)}
        extract_spec = {
            "description": "H-2A Paper ACS 1-year 2008-2024 ag workers wages + nativity + GQ",
            "dataFormat": "csv",
            "dataStructure": {"rectangular": {"on": "P"}},
            "caseSelectWho": "individuals",
            "samples": samples,
            "variables": {
                "YEAR": {},
                "STATEFIP": {},
                "PUMA": {},
                "GQ": {},
                "PERWT": {},
                "AGE": {},
                "SEX": {},
                "RACE": {},
                "HISPAN": {},
                "EDUC": {},
                "BPL": {},
                "CITIZEN": {},
                "YRIMMIG": {},
                "EMPSTAT": {},
                "CLASSWKR": {},
                "OCC2010": {"caseSelections": {"general": ["6040", "6050", "9640"]}},
                "OCCSOC": {},
                "INDNAICS": {},
                "INCWAGE": {},
                "WKSWORK1": {},
                "WKSWORK2": {},
                "UHRSWORK": {},
            },
        }
        spec_path.write_text(json.dumps(extract_spec, indent=2) + "\n", encoding="utf-8")

        hdrs = {"Authorization": ipums_key, "Content-Type": "application/json"}
        sub = requests.post(
            "https://api.ipums.org/extracts?collection=usa&version=2",
            headers=hdrs,
            json=extract_spec,
            timeout=60,
        )
        if sub.status_code >= 400:
            raise RuntimeError(f"IPUMS USA submit failed ({sub.status_code}): {sub.text}")
        extract_num = sub.json()["number"]
        print(f"Submitted IPUMS USA extract #{extract_num} (us2008a..us2024a)", flush=True)

        status_url = f"https://api.ipums.org/extracts/{extract_num}?collection=usa&version=2"
        deadline = time.time() + 1800
        download_url = None
        while time.time() < deadline:
            st = requests.get(status_url, headers={"Authorization": ipums_key}, timeout=30)
            st.raise_for_status()
            st_json = st.json()
            state = st_json.get("status")
            print(f"  IPUMS USA #{extract_num} status: {state}", flush=True)
            if state == "completed":
                download_url = st_json["downloadLinks"]["data"]["url"]
                break
            if state in {"failed", "canceled"}:
                raise RuntimeError(f"IPUMS USA extract #{extract_num} ended with status={state}")
            time.sleep(15)
        if not download_url:
            raise TimeoutError(f"Timed out waiting for IPUMS USA extract #{extract_num}")

        tmp_gz = acs_raw_dir / ".acs_1year_ag_nativity_2008_2024.csv.gz.tmp"
        with requests.get(
            download_url, headers={"Authorization": ipums_key}, stream=True, timeout=300
        ) as dl:
            dl.raise_for_status()
            with tmp_gz.open("wb") as fout:
                for chunk in dl.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        fout.write(chunk)
        tmp_gz.replace(csv_gz_path)
        with csv_gz_path.open("rb") as fobj:
            sha256 = hashlib.file_digest(fobj, "sha256").hexdigest()
        meta = {
            "collection": "usa",
            "extract_number": extract_num,
            "samples": sorted(samples.keys()),
            "retrieved_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "bytes": csv_gz_path.stat().st_size,
            "sha256": sha256,
        }
        meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
        print(f"Downloaded {csv_gz_path.name} ({meta['bytes']:,} bytes)", flush=True)
    else:
        print(f"Using cached {csv_gz_path}", flush=True)
    return (csv_gz_path,)


@app.cell
def _(INTERMEDIATE, assert_geo_columns, csv_gz_path, geo_expr, pl):
    raw = pl.read_csv(csv_gz_path, infer_schema_length=50_000)
    raw = raw.rename({c: c.lower() for c in raw.columns})

    cleaned = (
        raw.filter(
            (pl.col("classwkr") == 2)
            & (pl.col("incwage") > 0)
            & (pl.col("incwage") < 999998)
            & (pl.col("uhrswork") > 0)
            & (pl.col("perwt") > 0)
        )
        .with_columns(
            geo_expr("statefip", "state_fips"),
            pl.col("puma").cast(pl.String).str.zfill(5).alias("puma"),
            pl.col("year").cast(pl.Int32),
            pl.col("perwt").cast(pl.Float64),
            pl.col("indnaics").cast(pl.String).fill_null("").str.strip_chars().alias("indnaics"),
            pl.col("occ2010").cast(pl.Int32),
            pl.col("gq").cast(pl.Int32),
            pl.col("citizen").cast(pl.Int32),
            pl.col("yrimmig").cast(pl.Int32),
            pl.col("bpl").cast(pl.Int32),
            pl.col("hispan").cast(pl.Int32),
            pl.col("educ").cast(pl.Int32),
            # Exact midpoint mapping matching code/b01_derived/05_01_acs_ag_wage.R
            pl.when(
                pl.col("wkswork1").cast(pl.Float64, strict=False).is_not_null()
                & (pl.col("wkswork1").cast(pl.Float64, strict=False) > 0)
            )
            .then(pl.col("wkswork1").cast(pl.Float64, strict=False))
            .when(pl.col("wkswork2").cast(pl.Int32, strict=False) == 1)
            .then(7.0)
            .when(pl.col("wkswork2").cast(pl.Int32, strict=False) == 2)
            .then(20.0)
            .when(pl.col("wkswork2").cast(pl.Int32, strict=False) == 3)
            .then(33.0)
            .when(pl.col("wkswork2").cast(pl.Int32, strict=False) == 4)
            .then(44.0)
            .when(pl.col("wkswork2").cast(pl.Int32, strict=False) == 5)
            .then(48.5)
            .when(pl.col("wkswork2").cast(pl.Int32, strict=False) == 6)
            .then(51.0)
            .otherwise(None)
            .alias("weeks_worked"),
        )
        .with_columns(
            (pl.col("incwage").cast(pl.Float64) / (pl.col("weeks_worked") * pl.col("uhrswork").cast(pl.Float64))).alias("hourly_wage"),
            pl.col("occ2010").is_in([6040, 6050]).alias("aewr_occ_core"),
            (
                (pl.col("occ2010") == 9640)
                & pl.col("indnaics").str.contains(r"^(111|112|1151|1152)")
            ).alias("aewr_occ_packer_ag"),
            pl.col("indnaics").str.starts_with("111").alias("ind_crop"),
            pl.col("indnaics").str.starts_with("112").alias("ind_animal"),
            pl.col("indnaics").str.starts_with("115").alias("ind_ag_support"),
            # Group quarters: GQ in (1, 2, 5) are households; GQ == 3 institutional (prisons/etc.); GQ == 4 non-institutional (dormitories/H-2A barracks)
            pl.col("gq").is_in([1, 2, 5]).alias("in_household"),
            (pl.col("gq") == 3).alias("is_inst_gq"),
            (pl.col("gq") == 4).alias("is_noninst_gq"),
            # IPUMS USA CITIZEN: 0=N/A (US born), 1=Born abroad of US parents, 2=Naturalized, 3=Not a citizen
            pl.col("citizen").is_in([0, 1]).alias("us_born"),
            pl.col("citizen").is_in([0, 1, 2]).alias("us_citizen"),
            (
                pl.col("gq").is_in([1, 2, 5])
                & (
                    pl.col("citizen").is_in([0, 1, 2])
                    | (
                        (pl.col("citizen") == 3)
                        & (pl.col("yrimmig") > 0)
                        & ((pl.col("year") - pl.col("yrimmig")) >= 3)
                    )
                )
            ).alias("settled_domestic_hh"),
            (
                (pl.col("citizen") == 3)
                & (
                    (pl.col("gq") == 4)
                    | ((pl.col("yrimmig") > 0) & ((pl.col("year") - pl.col("yrimmig")) <= 2))
                )
            ).alias("recent_noncitizen_or_gq"),
            (pl.col("hispan").is_between(1, 4)).alias("is_hispanic"),
            (pl.col("educ") < 6).alias("less_than_hs"),
        )
        .filter(
            (pl.col("aewr_occ_core") | pl.col("aewr_occ_packer_ag"))
            & pl.col("hourly_wage").is_finite()
            & (pl.col("hourly_wage") > 0)
        )
    )

    assert_geo_columns(cleaned, ["state_fips"])
    out_path = INTERMEDIATE / "acs_ag_wages_nativity_micro.parquet"
    tmp_out = out_path.with_name(f".{out_path.name}.tmp")
    cleaned.write_parquet(tmp_out, compression="zstd")
    tmp_out.replace(out_path)
    print(
        f"Wrote {cleaned.height:,} ACS ag wage rows (2008-2024) to {out_path} | "
        f"us_born_hh={cleaned.filter(pl.col('us_born') & pl.col('in_household')).height:,}, "
        f"settled_hh={cleaned.filter(pl.col('settled_domestic_hh')).height:,}, "
        f"recent_or_gq={cleaned.filter(pl.col('recent_noncitizen_or_gq')).height:,}",
        flush=True,
    )


if __name__ == "__main__":
    app.run()
