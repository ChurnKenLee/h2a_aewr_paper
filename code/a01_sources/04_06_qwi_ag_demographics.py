# Purpose: Unified Census QWI agricultural employment and earnings producer
# (2007-2026Q1) across NAICS 111, 112, and 115 sliced by all-workers (sa),
# ethnicity (rh: Hispanic / Non-Hispanic), and education (se: Less than HS /
# High School). Supersedes retired 04_03_qwi_quarterly_employment.py and
# 04_04_qwi_quarterly_earnings.py.
# Outputs: data/intermediate/qwi_county_ag_demographics_earnings.parquet.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import concurrent.futures
    import json
    import os
    import time

    import marimo as mo
    import polars as pl
    import requests
    from dotenv import load_dotenv
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry

    from h2a.geography import assert_geo_columns
    from h2a.paths import CACHE, INTERMEDIATE, ROOT
    from h2a.qwi import QWI_DEMOGRAPHICS_FIELDS, parse_qwi_demographics_payload

    return (
        CACHE,
        HTTPAdapter,
        INTERMEDIATE,
        QWI_DEMOGRAPHICS_FIELDS,
        ROOT,
        Retry,
        assert_geo_columns,
        concurrent,
        json,
        load_dotenv,
        mo,
        os,
        parse_qwi_demographics_payload,
        pl,
        requests,
        time,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Fetch county-quarter private QWI earnings and turnover indicators
    (`EarnS`, `EmpS`, `EarnBeg`, `Emp`, `HirA`, `Sep` plus status flags) from
    `2007-Q1` to `2026-Q2` for NAICS `111`, `112`, and `115` across:
    - `qwi/sa`: all workers (`sex=0, agegrp=A00`)
    - `qwi/rh`: Hispanic (`ethnicity=A2`) and Non-Hispanic (`ethnicity=A1`)
    - `qwi/se`: Less than high school (`education=E1`) and High school (`education=E2`)

    Responses are cached per state/industry/slice under
    `data/intermediate/cache/qwi_ag_demographics/`.
    """)


@app.cell
def _(CACHE, INTERMEDIATE, QWI_DEMOGRAPHICS_FIELDS, ROOT, load_dotenv, os):
    load_dotenv(ROOT / ".env")
    census_api_key = os.getenv("CENSUS_API_KEY", "").strip()
    acquire_flag = os.getenv("H2A_ACQUIRE_QWI_DEMO", "0") == "1"
    refresh_cache = os.getenv("H2A_REFRESH_QWI_DEMO", "0") == "1"

    cache_dir = CACHE / "qwi_ag_demographics"
    cache_dir.mkdir(parents=True, exist_ok=True)
    output_path = INTERMEDIATE / "qwi_county_ag_demographics_earnings.parquet"

    first_year = 2007
    last_year = 2026
    industries = ("111", "112", "115")
    states = [
        "01", "02", "04", "05", "06", "08", "09", "10", "11", "12", "13",
        "15", "16", "17", "18", "19", "20", "21", "22", "23", "24", "25",
        "26", "27", "28", "29", "30", "31", "32", "33", "34", "35", "36",
        "37", "38", "39", "40", "41", "42", "44", "45", "46", "47", "48",
        "49", "50", "51", "53", "54", "55", "56",
    ]
    slices = (
        ("sa", "all", "all", {"sex": "0", "agegrp": "A00"}),
        ("rh", "ethnicity", "hispanic", {"race": "A0", "ethnicity": "A2"}),
        ("rh", "ethnicity", "non_hispanic", {"race": "A0", "ethnicity": "A1"}),
        ("se", "education", "less_than_hs", {"sex": "0", "education": "E1"}),
        ("se", "education", "high_school", {"sex": "0", "education": "E2"}),
    )
    qwi_fields = QWI_DEMOGRAPHICS_FIELDS
    return (
        acquire_flag,
        cache_dir,
        census_api_key,
        first_year,
        industries,
        last_year,
        output_path,
        qwi_fields,
        refresh_cache,
        slices,
        states,
    )


@app.cell
def _(
    HTTPAdapter,
    Retry,
    acquire_flag,
    assert_geo_columns,
    cache_dir,
    census_api_key,
    concurrent,
    first_year,
    industries,
    json,
    last_year,
    output_path,
    parse_qwi_demographics_payload,
    pl,
    qwi_fields,
    refresh_cache,
    requests,
    slices,
    states,
):
    def make_session() -> requests.Session:
        retry = Retry(
            total=5,
            backoff_factor=1.0,
            status_forcelist=(429, 500, 502, 503, 504),
            allowed_methods=("GET",),
        )
        sess = requests.Session()
        sess.mount("https://", HTTPAdapter(max_retries=retry))
        return sess

    def fetch_one(task):
        st, ind, endpoint, slice_type, slice_val, extra = task
        cache_file = cache_dir / f"qwi_{endpoint}_{slice_val}_{st}_{ind}_{first_year}_{last_year}.json"
        if cache_file.exists() and not refresh_cache:
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
        else:
            if not acquire_flag:
                raise RuntimeError(
                    f"Missing QWI cache {cache_file.name}. Set H2A_ACQUIRE_QWI_DEMO=1 "
                    "to fetch from Census QWI API."
                )
            if not census_api_key:
                raise RuntimeError("CENSUS_API_KEY must be set in .env or the environment.")
            params = {
                "get": ",".join(qwi_fields),
                "for": "county:*",
                "in": f"state:{st}",
                "time": f"from {first_year}-Q1 to {last_year}-Q2",
                "industry": ind,
                "ownercode": "A05",
                "seasonadj": "U",
                **extra,
                "key": census_api_key,
            }
            url = f"https://api.census.gov/data/timeseries/qwi/{endpoint}"
            sess = make_session()
            try:
                resp = sess.get(url, params=params, timeout=120)
            finally:
                sess.close()
            if resp.status_code == 204 or not resp.content.strip():
                payload = []
            elif resp.status_code == 200:
                payload = resp.json()
            else:
                raise RuntimeError(
                    f"QWI HTTP {resp.status_code} for {endpoint}/{slice_val} state={st} ind={ind}"
                )
            cache_file.write_text(json.dumps(payload), encoding="utf-8")

        if not isinstance(payload, list) or len(payload) < 2:
            return None

        return parse_qwi_demographics_payload(payload, ind, slice_type, slice_val)

    tasks = [
        (st, ind, ep, stype, sval, extra)
        for st in states
        for ind in industries
        for (ep, stype, sval, extra) in slices
    ]
    print(f"Processing {len(tasks)} QWI state-industry-slice tasks...", flush=True)

    frames = []
    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for res in pool.map(fetch_one, tasks):
            done += 1
            if res is not None and not res.is_empty():
                frames.append(res)
            if done % 100 == 0 or done == len(tasks):
                print(f"  Completed {done}/{len(tasks)} QWI tasks", flush=True)

    if not frames:
        raise RuntimeError("No QWI demographic rows returned.")

    combined = pl.concat(frames, how="vertical_relaxed")
    # Deduplicate any harmonized-county collisions (e.g., 46102 -> 46113) by preferring non-null EarnS
    keys = ["county_fips", "year", "qtr", "industry_code", "slice_type", "slice_value"]
    combined = (
        combined.sort(
            [*keys, "qwi_stable_monthly_earnings_status"],
            nulls_last=True,
        )
        .unique(subset=keys, keep="first")
        .sort(keys)
    )
    assert_geo_columns(combined, ["county_fips", "state_fips"])
    tmp_out = output_path.with_name(f".{output_path.name}.tmp")
    combined.write_parquet(tmp_out, compression="zstd")
    tmp_out.replace(output_path)
    print(f"Wrote {combined.height:,} QWI demographic rows to {output_path}", flush=True)


if __name__ == "__main__":
    app.run()
