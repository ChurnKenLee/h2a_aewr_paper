# Purpose: Acquire and normalize IPUMS CPS Outgoing Rotation Group (ORG)
# monthly earnings microdata (Jan 2019 - Oct 2026) for agricultural and
# low-wage comparison workers.
# Inputs: IPUMS CPS API (IPUMS_API_KEY in .env) or cached CSV extract under data/raw/cps/.
# Outputs: data/intermediate/cps_morg_ag_wages.parquet.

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
    Acquire IPUMS CPS Basic Monthly Outgoing Rotation Group (`ELIGORG == 1`)
    earnings microdata from January 2019 through October 2026 (excluding ASEC
    supplements), cache the compressed CSV under `data/raw/cps/`, and produce a
    normalized worker-level Parquet with direct hourly wages, agricultural
    occupation/industry flags, low-wage non-ag comparison flags, and
    citizenship/nativity/settlement indicators.
    """)


@app.cell
def _(CODE, RAW, ROOT, UTC, datetime, hashlib, json, load_dotenv, os, requests, time):
    load_dotenv(ROOT / ".env")
    ipums_key = os.getenv("IPUMS_API_KEY", "").strip()
    cps_raw_dir = RAW / "cps"
    cps_raw_dir.mkdir(parents=True, exist_ok=True)
    csv_gz_path = cps_raw_dir / "cps_morg_2019_2026_10.csv.gz"
    meta_path = cps_raw_dir / "cps_morg_2019_2026_10_manifest.json"
    spec_path = CODE / "json" / "cps_morg_ag_wages_extract_spec.json"

    acquire_flag = os.getenv("H2A_ACQUIRE_CPS", "0") == "1"
    if not csv_gz_path.exists() or acquire_flag:
        if not csv_gz_path.exists() and not acquire_flag:
            raise RuntimeError(
                f"Missing {csv_gz_path}. Set H2A_ACQUIRE_CPS=1 to request and "
                "download the IPUMS CPS ORG extract."
            )
        if not ipums_key:
            raise RuntimeError("IPUMS_API_KEY must be set in .env or the environment.")

        hdrs = {"Authorization": ipums_key, "Content-Type": "application/json"}
        # Discover exact non-ASEC Basic Monthly CPS samples from 2019-01 through 2026-10
        samples_list = []
        next_url = "https://api.ipums.org/metadata/cps/samples?version=2&pageSize=250"
        while next_url:
            resp = requests.get(next_url, headers={"Authorization": ipums_key}, timeout=30)
            resp.raise_for_status()
            payload = resp.json()
            for item in payload.get("data", []):
                name = str(item.get("name", ""))
                desc = str(item.get("description", ""))
                if any(name.startswith(f"cps{yr}_") for yr in range(2019, 2027)):
                    if "ASEC" in desc.upper():
                        continue
                    samples_list.append(name)
            next_url = payload.get("links", {}).get("nextPage")
        samples_list = sorted(set(samples_list))
        if len(samples_list) < 90:
            raise RuntimeError(f"Unexpected CPS sample count: {len(samples_list)}")

        extract_spec = {
            "description": "H-2A Paper CPS-MORG 2019-01 to 2026-10 hourly wages and nativity",
            "dataFormat": "csv",
            "dataStructure": {"rectangular": {"on": "P"}},
            "caseSelectWho": "individuals",
            "samples": {s: {} for s in samples_list},
            "variables": {
                "YEAR": {},
                "MONTH": {},
                "STATEFIP": {},
                "METFIPS": {},
                "COUNTY": {},
                "WTFINL": {},
                "EARNWT": {},
                "ELIGORG": {"caseSelections": {"general": ["1"]}},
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
                "OCC2010": {},
                "IND": {},
                "IND1990": {},
                "PAIDHOUR": {},
                "HOURWAGE": {},
                "HOURWAGE2": {},
                "EARNWEEK": {},
                "EARNWEEK2": {},
                "UHRSWORKORG": {},
                "UHRSWORKT": {},
            },
        }
        spec_path.write_text(json.dumps(extract_spec, indent=2) + "\n", encoding="utf-8")

        sub = requests.post(
            "https://api.ipums.org/extracts?collection=cps&version=2",
            headers=hdrs,
            json=extract_spec,
            timeout=60,
        )
        if sub.status_code >= 400:
            raise RuntimeError(f"IPUMS CPS submit failed ({sub.status_code}): {sub.text}")
        sub_json = sub.json()
        extract_num = sub_json["number"]
        print(f"Submitted IPUMS CPS extract #{extract_num} ({len(samples_list)} monthly samples)", flush=True)

        status_url = f"https://api.ipums.org/extracts/{extract_num}?collection=cps&version=2"
        deadline = time.time() + 1800
        download_url = None
        while time.time() < deadline:
            st = requests.get(status_url, headers={"Authorization": ipums_key}, timeout=30)
            st.raise_for_status()
            st_json = st.json()
            state = st_json.get("status")
            print(f"  IPUMS CPS #{extract_num} status: {state}", flush=True)
            if state == "completed":
                download_url = st_json["downloadLinks"]["data"]["url"]
                break
            if state in {"failed", "canceled"}:
                raise RuntimeError(f"IPUMS CPS extract #{extract_num} ended with status={state}")
            time.sleep(15)
        if not download_url:
            raise TimeoutError(f"Timed out waiting for IPUMS CPS extract #{extract_num}")

        tmp_gz = cps_raw_dir / ".cps_morg_2019_2026_10.csv.gz.tmp"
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
            "collection": "cps",
            "extract_number": extract_num,
            "n_samples": len(samples_list),
            "first_sample": samples_list[0],
            "last_sample": samples_list[-1],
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

    # Harmonize CPS direct hourly wage:
    # - PAIDHOUR == 2: paid by the hour -> use HOURWAGE2 (or HOURWAGE), NIU/topcoded >= 999.9
    # - Otherwise: EARNWEEK2 (or EARNWEEK) / usual weekly hours (UHRSWORKORG if 1..99 else UHRSWORKT if 1..99)
    hw_col = "hourwage2" if "hourwage2" in raw.columns else "hourwage"
    ew_col = "earnweek2" if "earnweek2" in raw.columns else "earnweek"

    # Official IPUMS CPS YRIMMIG interval codebook (verified from Extract #4 DDI XML):
    # maps integer code -> (lower_year, upper_year). Code 0 = NIU (U.S.-born).
    yrimmig_bounds = {
        1: (1900, 1949),
        2: (1950, 1959),
        3: (1960, 1964),
        4: (1965, 1969),
        5: (1970, 1974),
        6: (1975, 1979),
        7: (1980, 1981),
        8: (1982, 1983),
        9: (1984, 1985),
        10: (1986, 1987),
        11: (1988, 1989),
        12: (1990, 1991),
        13: (1992, 1993),
        14: (1992, 1994),
        15: (1992, 1995),
        16: (1994, 1995),
        17: (1994, 1996),
        18: (1994, 1997),
        19: (1996, 1997),
        20: (1996, 1998),
        21: (1996, 1999),
        22: (1998, 1998),
        23: (1998, 1999),
        24: (1998, 2000),
        25: (1998, 2001),
        26: (2000, 2001),
        27: (2000, 2002),
        28: (2000, 2003),
        29: (2002, 2003),
        30: (2002, 2004),
        31: (2002, 2005),
        32: (2004, 2005),
        33: (2004, 2006),
        34: (2004, 2007),
        35: (2006, 2007),
        36: (2006, 2008),
        37: (2006, 2009),
        38: (2008, 2009),
        39: (2008, 2010),
        40: (2008, 2011),
        41: (2010, 2011),
        42: (2010, 2012),
        43: (2010, 2013),
        44: (2012, 2013),
        45: (2012, 2014),
        46: (2012, 2015),
        47: (2014, 2015),
        48: (2014, 2016),
        49: (2014, 2017),
        50: (2016, 2017),
        51: (2016, 2018),
        52: (2016, 2019),
        53: (2018, 2019),
        54: (2018, 2020),
        55: (2018, 2021),
        56: (2020, 2021),
        57: (2020, 2022),
        58: (2020, 2023),
        59: (2022, 2023),
        60: (2022, 2024),
        61: (2022, 2025),
        62: (2024, 2026),
    }
    yrimmig_min_map = {k: v[0] for k, v in yrimmig_bounds.items()}
    yrimmig_max_map = {k: v[1] for k, v in yrimmig_bounds.items()}

    cleaned = (
        raw.filter(pl.col("eligorg") == 1)
        .with_columns(
            geo_expr("statefip", "state_fips"),
            pl.col("year").cast(pl.Int32),
            pl.col("month").cast(pl.Int32),
            (((pl.col("month") - 1) // 3) + 1).cast(pl.Int32).alias("qtr"),
            pl.col("earnwt").cast(pl.Float64),
            pl.col("wtfinl").cast(pl.Float64),
            pl.col("occ2010").cast(pl.Int32),
            pl.col("ind").cast(pl.Int32),
            pl.col("ind1990").cast(pl.Int32),
            pl.col("classwkr").cast(pl.Int32),
            pl.col("citizen").cast(pl.Int32),
            pl.col("yrimmig").cast(pl.Int32),
            pl.col("yrimmig")
            .cast(pl.Int32)
            .replace_strict(yrimmig_min_map, default=None, return_dtype=pl.Int32)
            .alias("yrimmig_min_year"),
            pl.col("yrimmig")
            .cast(pl.Int32)
            .replace_strict(yrimmig_max_map, default=None, return_dtype=pl.Int32)
            .alias("yrimmig_max_year"),
            pl.col("bpl").cast(pl.Int32),
            pl.col("hispan").cast(pl.Int32),
            pl.col("educ").cast(pl.Int32),
            pl.col("age").cast(pl.Int32),
            pl.col("sex").cast(pl.Int32),
            pl.col("paidhour").cast(pl.Int32),
            pl.col(hw_col).cast(pl.Float64).alias("_hw_raw"),
            pl.col("hourwage").cast(pl.Float64).alias("_hw1_raw"),
            pl.col(ew_col).cast(pl.Float64).alias("_ew_raw"),
            pl.col("earnweek").cast(pl.Float64).alias("_ew1_raw"),
            pl.col("uhrsworkorg").cast(pl.Int32),
            pl.col("uhrsworkt").cast(pl.Int32),
        )
        .with_columns(
            pl.when((pl.col("_hw_raw") > 0) & (pl.col("_hw_raw") < 999.0))
            .then(pl.col("_hw_raw"))
            .when((pl.col("_hw1_raw") > 0) & (pl.col("_hw1_raw") < 999.0))
            .then(pl.col("_hw1_raw"))
            .otherwise(None)
            .alias("direct_hourwage"),
            pl.when((pl.col("_ew_raw") > 0) & (pl.col("_ew_raw") < 9999.0))
            .then(pl.col("_ew_raw"))
            .when((pl.col("_ew1_raw") > 0) & (pl.col("_ew1_raw") < 9999.0))
            .then(pl.col("_ew1_raw"))
            .otherwise(None)
            .alias("weekly_earnings"),
            pl.when((pl.col("uhrsworkorg") >= 1) & (pl.col("uhrsworkorg") <= 99))
            .then(pl.col("uhrsworkorg").cast(pl.Float64))
            .when((pl.col("uhrsworkt") >= 1) & (pl.col("uhrsworkt") <= 99))
            .then(pl.col("uhrsworkt").cast(pl.Float64))
            .otherwise(None)
            .alias("usual_weekly_hours"),
        )
        .with_columns(
            pl.when((pl.col("paidhour") == 2) & pl.col("direct_hourwage").is_not_null())
            .then(pl.col("direct_hourwage"))
            .when(
                pl.col("weekly_earnings").is_not_null()
                & pl.col("usual_weekly_hours").is_not_null()
                & (pl.col("usual_weekly_hours") > 0)
            )
            .then(pl.col("weekly_earnings") / pl.col("usual_weekly_hours"))
            .otherwise(None)
            .alias("hourly_wage"),
            pl.col("classwkr").is_in([21, 22, 23]).alias("is_private_wage"),
            # Agricultural worker definitions (matching 05_01_acs_ag_wage.R + CPS Census ind codes)
            # Census 2012/2017 IND: 0170=Crop production, 0180=Animal production, 0290=Support activities for ag/forestry
            # IND1990: 010=Ag prod crops, 011=Ag prod livestock, 020=Landscape/hort, 030=Ag services nec
            pl.col("occ2010").is_in([6040, 6050]).alias("ag_occ_core"),
            (
                (pl.col("occ2010") == 9640)
                & (pl.col("ind").is_in([170, 180, 290]) | pl.col("ind1990").is_in([10, 11, 30]))
            ).alias("ag_occ_packer"),
            (pl.col("ind") == 170).alias("ind_crop"),
            (pl.col("ind") == 180).alias("ind_animal"),
            (pl.col("ind") == 290).alias("ind_ag_support"),
            # Low-wage non-ag falsification placebo: food prep (4000-4160), janitors/maids (4220-4230), retail cashiers (4720)
            (
                (
                    pl.col("occ2010").is_between(4000, 4160)
                    | pl.col("occ2010").is_in([4220, 4230, 4720])
                )
                & ~pl.col("ind").is_in([170, 180, 290])
            ).alias("low_wage_nonag_placebo"),
            # Nativity & settlement status (using official DDI YRIMMIG interval bounds):
            # - settled_domestic: U.S. citizen OR non-citizen whose arrival interval ended >= 3 years ago
            # - recent_noncitizen: non-citizen whose arrival interval upper bound is within 3 years of survey year
            pl.col("citizen").is_in([1, 2, 3]).alias("us_born"),
            pl.col("citizen").is_in([1, 2, 3, 4]).alias("us_citizen"),
            (
                pl.col("citizen").is_in([1, 2, 3, 4])
                | (
                    (pl.col("citizen") == 5)
                    & pl.col("yrimmig_max_year").is_not_null()
                    & ((pl.col("year") - pl.col("yrimmig_max_year")) >= 3)
                )
            ).alias("settled_domestic"),
            (
                (pl.col("citizen") == 5)
                & pl.col("yrimmig_max_year").is_not_null()
                & ((pl.col("year") - pl.col("yrimmig_max_year")) <= 2)
            ).alias("recent_noncitizen"),
            (pl.col("hispan").is_between(100, 612)).alias("is_hispanic"),
            (pl.col("educ") < 73).alias("less_than_hs"),
        )
        .with_columns(
            (pl.col("ag_occ_core") | pl.col("ag_occ_packer")).alias("is_aewr_ag_occ"),
            (
                pl.col("ag_occ_core")
                | pl.col("ag_occ_packer")
                | pl.col("ind_crop")
                | pl.col("ind_animal")
                | pl.col("ind_ag_support")
            ).alias("is_any_ag"),
        )
        .filter(
            (pl.col("is_any_ag") | pl.col("low_wage_nonag_placebo"))
            & pl.col("hourly_wage").is_not_null()
            & (pl.col("hourly_wage") >= 2.0)
            & (pl.col("hourly_wage") <= 150.0)
            & (pl.col("earnwt") > 0)
        )
        .drop("_hw_raw", "_hw1_raw", "_ew_raw", "_ew1_raw")
    )

    assert_geo_columns(cleaned, ["state_fips"])
    out_path = INTERMEDIATE / "cps_morg_ag_wages.parquet"
    tmp_out = out_path.with_name(f".{out_path.name}.tmp")
    cleaned.write_parquet(tmp_out, compression="zstd")
    tmp_out.replace(out_path)
    n_ag = cleaned.filter(pl.col("is_aewr_ag_occ")).height
    n_any_ag = cleaned.filter(pl.col("is_any_ag")).height
    print(
        f"Wrote {cleaned.height:,} CPS-MORG rows ({n_ag:,} AEWR-occ ag, "
        f"{n_any_ag:,} any-ag) to {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    app.run()
