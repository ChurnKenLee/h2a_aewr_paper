# Purpose: Pull the 2026 NASS QuickStats values the on-disk bulk extract
# (vintage 2026-02-14) lacks: county and state cash rents for 2026, and
# state-level survey estimates for vegetables and for fruit and tree nuts in
# 2025 and 2026 (acres planted and harvested, production, utilization).
# Exploratory; data/raw/quickstats is not touched.
# Provider: USDA NASS QuickStats API, https://quickstats.nass.usda.gov/api
# Credentials: USDA_QUICKSTATS_API_KEY in .env. Live requests need
#              H2A_ACQUIRE_OUTCOMES=1.
# Requests: per query one count request and, if rows exist, one data request
#           (the API returns at most 50,000 rows per request); 6 queries.
# Outputs: data/raw/outcomes/quickstats_2026/*.json, MANIFEST.csv;
#          data/intermediate/outcomes/quickstats_2026_pull.parquet, one row
#          per published QuickStats record, with the query label.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import os
    import sys

    import polars as pl

    from h2a.geography import geo_expr
    from h2a.paths import INTERMEDIATE, RAW, ROOT

    sys.path.insert(0, str(ROOT / "explorations" / "outcomes"))
    import fetch_helpers

    return INTERMEDIATE, RAW, fetch_helpers, geo_expr, json, os, pl


@app.cell
def _(INTERMEDIATE, RAW, os):
    raw_dir = RAW / "outcomes" / "quickstats_2026"
    out_path = INTERMEDIATE / "outcomes" / "quickstats_2026_pull.parquet"
    api_key = os.getenv("USDA_QUICKSTATS_API_KEY", "").strip()
    api_url = "https://quickstats.nass.usda.gov/api/api_GET/"
    count_url = "https://quickstats.nass.usda.gov/api/get_counts/"
    row_limit = 50_000

    # label -> QuickStats filters
    queries = {
        "cash_rent_county_2026": {
            "commodity_desc": "RENT",
            "agg_level_desc": "COUNTY",
            "year": "2026",
        },
        "cash_rent_state_2026": {
            "commodity_desc": "RENT",
            "agg_level_desc": "STATE",
            "year": "2026",
        },
        "vegetables_state_2025": {
            "source_desc": "SURVEY",
            "sector_desc": "CROPS",
            "group_desc": "VEGETABLES",
            "agg_level_desc": "STATE",
            "year": "2025",
        },
        "vegetables_state_2026": {
            "source_desc": "SURVEY",
            "sector_desc": "CROPS",
            "group_desc": "VEGETABLES",
            "agg_level_desc": "STATE",
            "year": "2026",
        },
        "fruit_tree_nuts_state_2025": {
            "source_desc": "SURVEY",
            "sector_desc": "CROPS",
            "group_desc": "FRUIT & TREE NUTS",
            "agg_level_desc": "STATE",
            "year": "2025",
        },
        "fruit_tree_nuts_state_2026": {
            "source_desc": "SURVEY",
            "sector_desc": "CROPS",
            "group_desc": "FRUIT & TREE NUTS",
            "agg_level_desc": "STATE",
            "year": "2026",
        },
    }
    return api_key, api_url, count_url, out_path, queries, raw_dir, row_limit


@app.cell
def _(api_key, api_url, count_url, fetch_helpers, json, queries, raw_dir, row_limit):
    _missing = [label for label in queries if not (raw_dir / f"{label}.json").exists()]
    print(f"[quickstats_2026] {len(queries)} queries; {len(_missing)} not cached")
    print(f"[quickstats_2026] destination: {raw_dir}")
    print("[quickstats_2026] cached responses are kept; up to 2 GETs per query, 4 retries")
    for _label, _filters in queries.items():
        _state = "need" if _label in _missing else "have"
        print(f"  {_state}  {_label}: {_filters}")

    fetch_notes = {}
    if _missing and not fetch_helpers.acquire_enabled():
        print("[quickstats_2026] dry plan only. Set H2A_ACQUIRE_OUTCOMES=1 to request.")
    elif _missing and not api_key:
        print("[quickstats_2026] USDA_QUICKSTATS_API_KEY is not set; nothing requested.")
    elif _missing:
        raw_dir.mkdir(parents=True, exist_ok=True)
        _session = fetch_helpers.make_session()
        _fetched = {}
        for _label in _missing:
            _filters = queries[_label]
            _query = "&".join(f"{k}={v}" for k, v in _filters.items())
            _count_response = _session.get(
                count_url, params={**_filters, "key": api_key}, timeout=120
            )
            if _count_response.status_code != 200:
                fetch_notes[_label] = f"count request failed: HTTP {_count_response.status_code}"
                continue
            _count = int(_count_response.json().get("count", 0))
            if _count == 0:
                # Recorded as an empty response: the series is not published yet.
                _payload = {"data": []}
            elif _count > row_limit:
                fetch_notes[_label] = f"{_count} rows exceed the {row_limit} limit; split the query"
                continue
            else:
                _response = _session.get(
                    api_url, params={**_filters, "format": "JSON", "key": api_key}, timeout=300
                )
                if _response.status_code != 200:
                    fetch_notes[_label] = f"data request failed: HTTP {_response.status_code}"
                    continue
                _payload = _response.json()
            (raw_dir / f"{_label}.json").write_text(json.dumps(_payload), encoding="utf-8")
            _fetched[f"{_label}.json"] = f"{api_url}?{_query}"
            fetch_notes[_label] = f"{_count} rows"
        _session.close()
        # Manifest URLs carry the filters without the key.
        fetch_helpers.record_files(raw_dir, _fetched)
        for _label, _note in fetch_notes.items():
            print(f"  {_label}: {_note}")
    return (fetch_notes,)


@app.cell
def _(fetch_notes, geo_expr, json, out_path, pl, queries, raw_dir):
    _ = fetch_notes
    _frames = []
    for _label in queries:
        _path = raw_dir / f"{_label}.json"
        if not _path.exists():
            continue
        _rows = json.loads(_path.read_text(encoding="utf-8")).get("data", [])
        print(f"  {_label}: {len(_rows)} records")
        if not _rows:
            continue
        _frames.append(
            pl.DataFrame(_rows, infer_schema_length=None)
            .with_columns(pl.all().cast(pl.String))
            .with_columns(pl.lit(_label).alias("query"))
        )
    if _frames:
        pull = pl.concat(_frames, how="diagonal").rename(
            {"Value": "value_text", "CV (%)": "cv_pct_text"}, strict=False
        )
        # Published values carry thousands separators; "(D)", "(NA)" and the
        # like stay null in value and readable in value_text.
        pull = pull.with_columns(
            pl.col("value_text")
            .str.strip_chars()
            .str.replace_all(",", "")
            .cast(pl.Float64, strict=False)
            .alias("value"),
            pl.col("year").cast(pl.Int32),
            pl.col("state_fips_code").str.zfill(2).alias("state_fips"),
            # 998 is "other (combined) counties", not a county.
            pl.when(
                (pl.col("agg_level_desc") == "COUNTY")
                & pl.col("county_code").str.contains(r"^\d{1,3}$")
                & (pl.col("county_code") != "998")
            )
            .then(pl.col("state_fips_code").str.zfill(2) + pl.col("county_code").str.zfill(3))
            .otherwise(None)
            .alias("_raw_fips"),
        )
        _codes = (
            pull.select("_raw_fips")
            .drop_nulls()
            .unique()
            .with_columns(geo_expr("_raw_fips", "county_fips", vintage_2010=True))
        )
        if _codes.height:
            pull = pull.join(_codes, on="_raw_fips", how="left")
        else:
            pull = pull.with_columns(pl.lit(None, dtype=pl.String).alias("county_fips"))
        pull = pull.drop("_raw_fips")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pull.write_parquet(out_path)
        print(f"wrote {out_path.name}: {pull.height} rows, {pull.width} columns")
    return


if __name__ == "__main__":
    app.run()
