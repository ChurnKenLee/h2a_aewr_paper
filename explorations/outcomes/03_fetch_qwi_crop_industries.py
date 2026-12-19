# Purpose: Pull Census QWI county-quarter employment flows and earnings for
# crop industries at NAICS 3 and 4 digits (fruit, vegetables, greenhouse, crop
# support and others), with hires, new hires, separations, turnover, job
# creation and destruction, and earnings of hires and separations.
# Exploratory; does not touch qwi_county_ag_demographics_earnings.parquet.
# Provider: U.S. Census Bureau QWI API,
#           https://api.census.gov/data/timeseries/qwi/{sa,rh,se}
# Credentials: CENSUS_API_KEY in .env. Live requests need
#              H2A_ACQUIRE_OUTCOMES=1.
# Requests: 51 states x 10 industries x 5 slices = 2,550 GETs, each cached as
#           one JSON file; a cached response is never requested again.
# Outputs: data/raw/outcomes/qwi_crop_industries/*.json, MANIFEST.csv;
#          data/intermediate/outcomes/qwi_crop_industries_county_quarter.parquet
#          keyed by county_fips, year, qtr, industry_code, slice_type,
#          slice_value.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import concurrent.futures
    import json
    import os
    import sys

    import polars as pl

    from h2a.geography import assert_geo_columns, geo_expr
    from h2a.paths import INTERMEDIATE, RAW, ROOT

    sys.path.insert(0, str(ROOT / "explorations" / "outcomes"))
    import fetch_helpers

    return (
        INTERMEDIATE,
        RAW,
        assert_geo_columns,
        concurrent,
        fetch_helpers,
        geo_expr,
        json,
        os,
        pl,
    )


@app.cell
def _(INTERMEDIATE, RAW, os):
    raw_dir = RAW / "outcomes" / "qwi_crop_industries"
    out_path = INTERMEDIATE / "outcomes" / "qwi_crop_industries_county_quarter.parquet"
    census_api_key = os.getenv("CENSUS_API_KEY", "").strip()

    first_quarter = "2010-Q1"
    last_quarter = "2026-Q4"
    # 50 states and DC, as two-digit strings.
    states = [
        "01", "02", "04", "05", "06", "08", "09", "10", "11", "12", "13", "15", "16",
        "17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29",
        "30", "31", "32", "33", "34", "35", "36", "37", "38", "39", "40", "41", "42",
        "44", "45", "46", "47", "48", "49", "50", "51", "53", "54", "55", "56",
    ]  # fmt: skip
    # 111 crop production, 112 animal production, 115 support activities;
    # 1111 oilseed and grain, 1112 vegetable and melon, 1113 fruit and tree
    # nut, 1114 greenhouse and nursery, 1119 other crop, 1151 support for crop
    # production, 1152 support for animal production.
    industries = ["111", "112", "115", "1111", "1112", "1113", "1114", "1119", "1151", "1152"]
    # (endpoint, slice type, slice value, extra predicates), as in
    # code/a01_sources/04_06_qwi_ag_demographics.py.
    slices = [
        ("sa", "all", "all", {"sex": "0", "agegrp": "A00"}),
        ("rh", "ethnicity", "hispanic", {"race": "A0", "ethnicity": "A2"}),
        ("rh", "ethnicity", "non_hispanic", {"race": "A0", "ethnicity": "A1"}),
        ("se", "education", "less_than_hs", {"sex": "0", "education": "E1"}),
        ("se", "education", "high_school", {"sex": "0", "education": "E2"}),
    ]
    value_fields = [
        "Emp", "EmpEnd", "EmpS", "HirA", "HirN", "Sep", "SepBeg", "FrmJbGn", "FrmJbLs",
        "TurnOvrS", "EarnS", "EarnBeg", "EarnHirAS", "EarnHirNS", "EarnSepS", "Payroll",
    ]  # fmt: skip
    # Status flags: 1 marks a published value; 5 and -1 mark suppressed or
    # unavailable cells.
    flag_fields = [
        "sEmp", "sEmpS", "sHirA", "sHirN", "sSep", "sEarnS", "sEarnBeg", "sEarnHirAS",
        "sEarnHirNS", "sTurnOvrS", "sPayroll",
    ]  # fmt: skip
    return (
        census_api_key,
        first_quarter,
        flag_fields,
        industries,
        last_quarter,
        out_path,
        raw_dir,
        slices,
        states,
        value_fields,
    )


@app.cell
def _(
    census_api_key,
    concurrent,
    fetch_helpers,
    first_quarter,
    flag_fields,
    industries,
    json,
    last_quarter,
    raw_dir,
    slices,
    states,
    value_fields,
):
    tasks = [
        (state, industry, endpoint, slice_type, slice_value, extra)
        for state in states
        for industry in industries
        for (endpoint, slice_type, slice_value, extra) in slices
    ]

    def cache_name(task):
        state, industry, endpoint, _, slice_value, _ = task
        return f"qwi_{endpoint}_{slice_value}_{state}_{industry}.json"

    def request_parts(task):
        state, industry, endpoint, _, _, extra = task
        params = {
            "get": ",".join(value_fields + flag_fields),
            "for": "county:*",
            "in": f"state:{state}",
            "time": f"from {first_quarter} to {last_quarter}",
            "industry": industry,
            "ownercode": "A05",
            "seasonadj": "U",
            **extra,
        }
        return f"https://api.census.gov/data/timeseries/qwi/{endpoint}", params

    _missing = [task for task in tasks if not (raw_dir / cache_name(task)).exists()]
    print(f"[qwi_crop_industries] {len(tasks)} requests in total; {len(_missing)} not cached")
    print(f"[qwi_crop_industries] destination: {raw_dir}")
    print("[qwi_crop_industries] cached responses are kept; 6 parallel GETs, 4 retries each")

    fetch_failures = []
    if _missing and not fetch_helpers.acquire_enabled():
        print("[qwi_crop_industries] dry plan only. Set H2A_ACQUIRE_OUTCOMES=1 to request.")
    elif _missing and not census_api_key:
        print("[qwi_crop_industries] CENSUS_API_KEY is not set; nothing requested.")
    elif _missing:
        raw_dir.mkdir(parents=True, exist_ok=True)

        def fetch_one(task):
            url, params = request_parts(task)
            session = fetch_helpers.make_session()
            try:
                response = session.get(url, params={**params, "key": census_api_key}, timeout=180)
            except fetch_helpers.requests.RequestException as error:
                return task, f"{type(error).__name__}"
            finally:
                session.close()
            if response.status_code == 204 or not response.content.strip():
                payload = []
            elif response.status_code == 200:
                try:
                    payload = response.json()
                except ValueError:
                    return task, "response was not JSON"
            else:
                return task, f"HTTP {response.status_code}"
            (raw_dir / cache_name(task)).write_text(json.dumps(payload), encoding="utf-8")
            return task, None

        _done = 0
        _fetched = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as _pool:
            for _task, _error in _pool.map(fetch_one, _missing):
                _done += 1
                if _error is None:
                    _url, _params = request_parts(_task)
                    _query = "&".join(f"{k}={v}" for k, v in _params.items())
                    _fetched[cache_name(_task)] = f"{_url}?{_query}"
                else:
                    fetch_failures.append((cache_name(_task), _error))
                if _done % 250 == 0 or _done == len(_missing):
                    print(f"  completed {_done}/{len(_missing)}", flush=True)
        # Manifest URLs carry the query without the key.
        fetch_helpers.record_files(raw_dir, _fetched)
        print(f"[qwi_crop_industries] fetched {len(_fetched)}; failed {len(fetch_failures)}")
        for _name, _error in fetch_failures[:20]:
            print(f"  failed {_name}: {_error}")
    return cache_name, fetch_failures, tasks


@app.cell
def _(
    assert_geo_columns,
    cache_name,
    fetch_failures,
    flag_fields,
    geo_expr,
    json,
    out_path,
    pl,
    raw_dir,
    tasks,
    value_fields,
):
    _ = fetch_failures
    _frames = []
    _cached = 0
    for _task in tasks:
        _state, _industry, _endpoint, _slice_type, _slice_value, _extra = _task
        _path = raw_dir / cache_name(_task)
        if not _path.exists():
            continue
        _cached += 1
        _payload = json.loads(_path.read_text(encoding="utf-8"))
        if not isinstance(_payload, list) or len(_payload) < 2:
            continue
        # Every cell arrives as text or null; declare text so a null first
        # row cannot fix the wrong type.
        _frame = pl.DataFrame(
            _payload[1:], schema={str(name): pl.String for name in _payload[0]}, orient="row"
        )
        _frames.append(
            _frame.select(
                (pl.col("state").str.zfill(2) + pl.col("county").str.zfill(3)).alias("_raw_fips"),
                pl.col("time").str.slice(0, 4).cast(pl.Int32).alias("year"),
                pl.col("time").str.slice(6, 1).cast(pl.Int32).alias("qtr"),
                pl.lit(_industry).alias("industry_code"),
                pl.lit(_slice_type).alias("slice_type"),
                pl.lit(_slice_value).alias("slice_value"),
                *[
                    pl.col(name).cast(pl.Float64, strict=False).alias(f"qwi_{name}")
                    for name in value_fields
                ],
                *[
                    pl.col(name).cast(pl.Int32, strict=False).alias(f"qwi_{name}_status")
                    for name in flag_fields
                ],
            )
        )
    print(f"[qwi_crop_industries] cached responses on disk: {_cached} of {len(tasks)}")
    if _frames:
        _keys = ["county_fips", "year", "qtr", "industry_code", "slice_type", "slice_value"]
        qwi = pl.concat(_frames)
        _codes = qwi.select("_raw_fips").unique().with_columns(
            geo_expr("_raw_fips", "county_fips", vintage_2010=True)
        )
        qwi = (
            qwi.join(_codes, on="_raw_fips", how="left")
            .with_columns(pl.col("county_fips").str.slice(0, 2).alias("state_fips"))
            # 46102 and 46113 are one county in the 2010 vintage: keep the row
            # with a stable-earnings value, as 04_06 does.
            .sort([*_keys, "qwi_EarnS"], nulls_last=True)
            .unique(subset=_keys, keep="first")
            .drop("_raw_fips")
            .sort(_keys)
        )
        assert_geo_columns(qwi, ["county_fips", "state_fips"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        qwi.write_parquet(out_path)
        print(f"wrote {out_path.name}: {qwi.height} rows, {qwi.width} columns")
    return


if __name__ == "__main__":
    app.run()
