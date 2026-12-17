# Purpose: Acquire and parse comprehensive BLS food and agricultural price
# panels (Average Price `ap`, CPI-U `cu`, and PPI Commodity `wp`) for 2004-2026
# directly via the official BLS Public Data API v2 (`BLS_API_KEY` in `.env`).
# Inputs: BLS_API_KEY in .env (for live calls) and cached BLS API v2 batch JSON
#         under data/raw/bls_food_prices/{ap,cu,wp}/bls_v2/.
# Outputs: data/intermediate/bls_ap_food_prices.parquet,
#          data/intermediate/bls_cpi_food_prices.parquet,
#          data/intermediate/bls_ppi_food_prices.parquet,
#          and data/raw/bls_food_prices/manifest.json.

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

    import polars as pl
    import requests
    from dotenv import load_dotenv

    from h2a.paths import INTERMEDIATE, RAW, ROOT

    return (
        INTERMEDIATE,
        RAW,
        ROOT,
        UTC,
        datetime,
        hashlib,
        json,
        load_dotenv,
        os,
        pl,
        requests,
        time,
    )


@app.cell
def _(INTERMEDIATE, RAW, ROOT, load_dotenv, os):
    load_dotenv(ROOT / ".env")

    raw_dir = RAW / "bls_food_prices"
    manifest_path = raw_dir / "manifest.json"

    acquire_live = os.getenv("H2A_ACQUIRE_BLS_FOOD_PRICES", "0") == "1"
    refresh_existing = os.getenv("H2A_BLS_REFRESH", "0") == "1"
    start_year = int(os.getenv("H2A_BLS_START_YEAR", "2004"))
    end_year = int(os.getenv("H2A_BLS_END_YEAR", "2026"))

    raw_families = os.getenv("H2A_BLS_FAMILIES", "ap,cu,wp")
    selected_families = [
        item.strip() for item in raw_families.split(",") if item.strip()
    ]
    valid_families = {"ap", "cu", "wp"}
    unknown = [fam for fam in selected_families if fam not in valid_families]
    if unknown:
        raise ValueError(
            f"Unknown H2A_BLS_FAMILIES entries: {unknown}. "
            f"Supported: {sorted(valid_families)}"
        )

    bls_api_key = os.getenv("BLS_API_KEY", "").strip()
    if acquire_live and not bls_api_key:
        raise RuntimeError(
            "BLS_API_KEY must be set in .env or the environment when "
            "H2A_ACQUIRE_BLS_FOOD_PRICES=1."
        )

    # --- Official BLS Geographic Area Codes ---
    # U.S. City Average + 4 Census Regions (Northeast, Midwest, South, West)
    region_areas = ("0000", "0100", "0200", "0300", "0400")
    # 9 Census Divisions (2018 geographic revision)
    division_areas = (
        "0110",  # New England
        "0120",  # Middle Atlantic
        "0230",  # East North Central
        "0240",  # West North Central
        "0350",  # South Atlantic
        "0360",  # East South Central
        "0370",  # West South Central
        "0480",  # Mountain
        "0490",  # Pacific
    )
    # 23 self-representing BLS CPI metropolitan areas (2018 revision)
    msa_areas = (
        "S11A",  # Boston-Cambridge-Newton, MA-NH
        "S12A",  # New York-Newark-Jersey City, NY-NJ-PA
        "S12B",  # Philadelphia-Camden-Wilmington, PA-NJ-DE-MD
        "S23A",  # Chicago-Naperville-Elgin, IL-IN-WI
        "S23B",  # Detroit-Warren-Dearborn, MI
        "S24A",  # Minneapolis-St. Paul-Bloomington, MN-WI
        "S24B",  # St. Louis, MO-IL
        "S35A",  # Washington-Arlington-Alexandria, DC-VA-MD-WV
        "S35B",  # Miami-Fort Lauderdale-West Palm Beach, FL
        "S35C",  # Atlanta-Sandy Springs-Roswell, GA
        "S35D",  # Tampa-St. Petersburg-Clearwater, FL
        "S35E",  # Baltimore-Columbia-Towson, MD
        "S37A",  # Dallas-Fort Worth-Arlington, TX
        "S37B",  # Houston-The Woodlands-Sugar Land, TX
        "S48A",  # Phoenix-Mesa-Scottsdale, AZ
        "S48B",  # Denver-Aurora-Lakewood, CO
        "S49A",  # Los Angeles-Long Beach-Anaheim, CA
        "S49B",  # San Francisco-Oakland-Hayward, CA
        "S49C",  # Riverside-San Bernardino-Ontario, CA
        "S49D",  # Seattle-Tacoma-Bellevue, WA
        "S49E",  # San Diego-Carlsbad, CA
        "S49F",  # Urban Hawaii
        "S49G",  # Urban Alaska
    )

    # --- 1. BLS Average Price Data (`ap`) — Comprehensive Food Item Catalog ---
    # Covers cereals/bakery, beef/pork/poultry/seafood, eggs/dairy, ALL fresh &
    # processed fruits/vegetables, sugar/fats/beverages/snacks across U.S. + 4 regions.
    ap_food_items = (
        # Cereals & bakery
        "701111", "701311", "701312", "701321", "701322",
        "702111", "702112", "702211", "702212", "702213",
        "702221", "702411", "702421", "702611",
        # Beef & veal
        "703111", "703112", "703113", "703211", "703212", "703213",
        "703311", "703312", "703411", "703421", "703422", "703423",
        "703425", "703431", "703432", "703511", "703512", "703613",
        "FC1101", "FC2101", "FC3101", "FC4101",
        # Pork, other meats, poultry, seafood
        "704111", "704211", "704212", "704311", "704312", "704313",
        "704314", "704321", "704411", "704412", "704413",
        "FD2101", "FD3101", "FD4101",
        "705111", "705121", "705141", "705142",
        "706111", "706211", "706212", "706311", "FF1101",
        "707111",
        # Eggs & dairy
        "708111", "708112",
        "709111", "709112", "709211", "709212", "FJ1101", "FJ4101",
        "710111", "710122", "710211", "710212", "710411",
        # Fresh fruits & vegetables
        "711111", "711211", "711311", "711312", "711411", "711412",
        "711413", "711414", "711415", "711416", "711417", "711418",
        "712111", "712112", "712211", "712311",
        "712401", "712402", "712403", "712404", "712406", "712407",
        "712408", "712409", "712410", "712411", "712412",
        "FL2101",
        # Processed produce, sugar, fats, beverages, snacks
        "713111", "713311", "713312",
        "714111", "714221", "714233",
        "715211", "715212", "715311",
        "716111", "716113", "716114", "716116", "716121",
        "717111", "717112", "717113", "717114",
        "717311", "717312", "717324", "717325", "717326", "717411",
        "718311",
        "FN1101", "FN1102", "FP0101", "FS1101",
    )

    # --- 2. BLS CPI-U (`cu`) — Complete Food & Beverage Hierarchy ---
    cu_all_food_items = (
        "SAF", "SAF1", "SAF11", "SAF111", "SAF112", "SAF113",
        "SAF114", "SAF115", "SAF116",
        "SEFA", "SEFA01", "SEFA02", "SEFA03",
        "SEFB", "SEFB01", "SEFB02", "SEFB03", "SEFB04",
        "SEFC", "SEFC01", "SEFC02", "SEFC03", "SEFC04",
        "SEFD", "SEFD01", "SEFD02", "SEFD03", "SEFD04",
        "SEFE", "SEFE01",
        "SEFF", "SEFF01", "SEFF02",
        "SEFG", "SEFG01", "SEFG02",
        "SEFH",
        "SEFJ", "SEFJ01", "SEFJ02", "SEFJ03", "SEFJ04",
        "SEFK", "SEFK01", "SEFK02", "SEFK03", "SEFK04",
        "SEFL", "SEFL01", "SEFL02", "SEFL03", "SEFL04",
        "SEFM", "SEFM01", "SEFM02", "SEFM03",
        "SEFN", "SEFN01", "SEFN02", "SEFN03",
        "SEFP", "SEFP01", "SEFP02",
        "SEFR", "SEFR01", "SEFR02", "SEFR03",
        "SEFS", "SEFS01", "SEFS02", "SEFS03",
        "SEFT", "SEFT01", "SEFT02", "SEFT03", "SEFT04", "SEFT05", "SEFT06",
        "SEFV", "SEFV01", "SEFV02", "SEFV03", "SEFV04",
    )
    # Food & produce hierarchy published at Census Division & MSA granularity
    cu_subregional_items = (
        "SAF", "SAF1", "SAF11", "SAF111", "SAF112", "SAF113",
        "SAF114", "SAF115", "SEFJ", "SEFK", "SEFL", "SEFM", "SEFV",
    )

    # --- 3. BLS PPI Commodity (`wp`) — Farm Products & Processed Foods ---
    wp_series_ids = sorted(
        {
            # Major Farm Products (01) aggregates
                "WPU01", "WPU011", "WPU0111", "WPU011101", "WPU011102",
                "WPU011103", "WPU0113", "WPU011301", "WPU011302",
                "WPU011303", "WPU011306", "WPU0119", "WPU011901",
                "WPU012", "WPU0121", "WPU0122", "WPU0123", "WPU0124", "WPU0125",
                "WPU013", "WPU0131", "WPU0132", "WPU0133",
                "WPU014", "WPU0141", "WPU0142",
                "WPU015", "WPU016", "WPU0161", "WPU017", "WPU0171",
                "WPU018", "WPU0183", "WPU019",
                # Seasonally adjusted Farm & Food headlines
                "WPS01", "WPS011", "WPS0111", "WPS0113", "WPS02", "WPS024",
                # Citrus sub-items (01110101..01110109)
                *[f"WPU011101{i:02d}" for i in range(1, 10)],
                # Other fruits & berries sub-items (apples, pears, berries,
                # grapes, stone fruit, avocados: 01110201..01110239)
                *[f"WPU011102{i:02d}" for i in range(1, 40)],
                # Melons (cantaloupes, honeydews, watermelons: 01110301..01110305)
                *[f"WPU011103{i:02d}" for i in range(1, 6)],
                # Fresh vegetables exc. potatoes (cabbage, carrots, celery,
                # sweet corn, lettuce, onions, tomatoes, snap beans, broccoli,
                # peppers, cucumbers, squash, etc.: 01130211..01130239)
                *[f"WPU011302{i:02d}" for i in range(11, 40)],
                # Sweet potatoes & potatoes sub-items
                *[f"WPU011303{i:02d}" for i in range(1, 4)],
                *[f"WPU011306{i:02d}" for i in range(1, 6)],
                # Tree nuts (almonds, pecans, walnuts, pistachios, hazelnuts)
                *[f"WPU011901{i:02d}" for i in range(1, 7)],
                # Processed Foods & Feeds (02) aggregates & 4-digit categories
                "WPU02",
                "WPU021", "WPU0211", "WPU0212", "WPU0213", "WPU0214",
                "WPU022", "WPU0221", "WPU0222", "WPU0223",
                "WPU023", "WPU0231", "WPU0232", "WPU0233", "WPU0235",
                "WPU024", "WPU0241", "WPU0242", "WPU0244", "WPU0245",
                "WPU0246", "WPU0248",
                "WPU025", "WPU0252", "WPU0253", "WPU0254", "WPU0255",
                "WPU026", "WPU0261", "WPU0262", "WPU0263", "WPU0264",
                "WPU027", "WPU0275", "WPU0276", "WPU0278",
                "WPU028", "WPU0281", "WPU0282", "WPU0283", "WPU0284",
                "WPU0285", "WPU0286", "WPU0289",
                "WPU029", "WPU0291", "WPU0292", "WPU0293", "WPU0294",
        }
    )

    series_catalog = {
        "ap": sorted(
            {
                f"APU{area}{item}"
                for area in region_areas
                for item in ap_food_items
            }
        ),
        "cu": sorted(
            {
                *(
                    f"CUUR{area}{item}"
                    for area in region_areas
                    for item in cu_all_food_items
                ),
                *(f"CUSR0000{item}" for item in cu_all_food_items),
                *(
                    f"CUUR{area}{item}"
                    for area in (*division_areas, *msa_areas)
                    for item in cu_subregional_items
                ),
            }
        ),
        "wp": wp_series_ids,
    }

    outputs = {
        "ap": INTERMEDIATE / "bls_ap_food_prices.parquet",
        "cu": INTERMEDIATE / "bls_cpi_food_prices.parquet",
        "wp": INTERMEDIATE / "bls_ppi_food_prices.parquet",
    }

    return (
        acquire_live,
        bls_api_key,
        end_year,
        manifest_path,
        outputs,
        raw_dir,
        refresh_existing,
        selected_families,
        series_catalog,
        start_year,
    )


@app.cell
def _(UTC, datetime, hashlib, json, pl, requests, time):
    bls_v2_url = "https://api.bls.gov/publicAPI/v2/timeseries/data/"

    def sha256_file(path):
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def write_json_atomic(payload, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
        tmp.replace(dest)

    def write_parquet_atomic(df, dest):
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(".parquet.tmp")
        df.write_parquet(tmp)
        tmp.replace(dest)

    def utc_now_iso():
        return datetime.now(UTC).isoformat()

    def build_year_windows(start_year, end_year, max_span=20):
        windows = []
        y = start_year
        while y <= end_year:
            y_end = min(end_year, y + max_span - 1)
            windows.append((y, y_end))
            y = y_end + 1
        return windows

    def chunk_list(items, size):
        return [items[i : i + size] for i in range(0, len(items), size)]

    def bls_v2_post_batch(
        series_ids,
        start_year,
        end_year,
        bls_api_key,
        *,
        include_catalog=True,
        max_attempts=6,
    ):
        payload = {
            "seriesid": list(series_ids),
            "startyear": str(start_year),
            "endyear": str(end_year),
            "catalog": bool(include_catalog),
            "registrationkey": bls_api_key,
        }
        headers = {"Content-type": "application/json"}
        last_error = None
        for attempt in range(1, max_attempts + 1):
            try:
                response = requests.post(
                    bls_v2_url,
                    json=payload,
                    headers=headers,
                    timeout=(20, 120),
                )
                if response.status_code == 429:
                    delay = min(120, 5 * 2 ** (attempt - 1))
                    print(f"BLS API v2 rate limit (429); sleeping {delay}s")
                    time.sleep(delay)
                    continue
                response.raise_for_status()
                data = response.json()
                status = data.get("status")
                if status != "REQUEST_SUCCEEDED":
                    msgs = data.get("message", [])
                    raise RuntimeError(
                        f"BLS API v2 returned status={status!r}: {msgs}"
                    )
                return data
            except (
                requests.exceptions.RequestException,
                ValueError,
                RuntimeError,
            ) as exc:
                last_error = exc
                if attempt == max_attempts:
                    break
                delay = min(120, 4 * 2 ** (attempt - 1))
                print(
                    f"BLS API v2 request failed ({attempt}/{max_attempts}); "
                    f"retrying in {delay}s: {exc}"
                )
                time.sleep(delay)
        raise RuntimeError(
            f"BLS API v2 failed after {max_attempts} attempts"
        ) from last_error

    def parse_bls_codes(family, series_id):
        sid = str(series_id).strip()
        if family == "ap" and len(sid) > 7:
            return sid[3:7], sid[7:]
        if family == "cu" and len(sid) > 8:
            return sid[4:8], sid[8:]
        if family == "wp" and len(sid) >= 5:
            return sid[3:5], sid[5:]
        return "", ""

    def assert_unique_series_period(df, label):
        dups = (
            df.group_by(["series_id", "year", "period"])
            .len()
            .filter(pl.col("len") > 1)
        )
        if dups.height > 0:
            raise ValueError(
                f"{label} has {dups.height} duplicate "
                "(series_id, year, period) keys."
            )

    def parse_bls_v2_batch_files(batch_paths, family, *, start_year):
        loaded_batches = [
            json.loads(path.read_text()) for path in sorted(batch_paths)
        ]
        catalog_by_id = {}
        for payload in loaded_batches:
            for series_obj in payload.get("Results", {}).get("series", []):
                sid = str(series_obj.get("seriesID", "")).strip()
                cat = series_obj.get("catalog") or {}
                if cat and sid not in catalog_by_id:
                    catalog_by_id[sid] = cat

        rows = []
        for payload in loaded_batches:
            for series_obj in payload.get("Results", {}).get("series", []):
                sid = str(series_obj.get("seriesID", "")).strip()
                meta = catalog_by_id.get(sid, {})
                area_or_group, item_code = parse_bls_codes(family, sid)
                for obs in series_obj.get("data", []):
                    period = str(obs.get("period", "")).strip()
                    year_str = str(obs.get("year", "")).strip()
                    footnotes = ",".join(
                        str(fn.get("code", "")).strip()
                        for fn in (obs.get("footnotes") or [])
                        if isinstance(fn, dict) and fn.get("code")
                    )
                    rows.append(
                        {
                            "series_id": sid,
                            "year_raw": year_str,
                            "period": period,
                            "value_raw": str(obs.get("value", "")).strip(),
                            "footnote_codes": footnotes,
                            "title": str(meta.get("series_title", "")),
                            "survey_name": str(meta.get("survey_name", "")),
                            "area_name": str(meta.get("area", "")),
                            "seasonality": str(meta.get("seasonality", "")),
                            "measure_data_type": str(
                                meta.get("measure_data_type", "")
                            ),
                            "area_or_group_code": area_or_group,
                            "item_code": item_code,
                        }
                    )

        if not rows:
            raise ValueError(
                f"BLS API v2 batches yielded zero observations for {family!r}."
            )

        df = (
            pl.DataFrame(rows)
            .with_columns(
                pl.col("year_raw").cast(pl.Int32, strict=False).alias("year"),
                pl.col("value_raw")
                .cast(pl.Float64, strict=False)
                .alias("value"),
                (pl.col("period") == "M13").alias("is_annual_avg"),
                pl.when(
                    pl.col("period").str.starts_with("M")
                    & (pl.col("period") != "M13")
                )
                .then(
                    pl.col("period")
                    .str.slice(1, 2)
                    .cast(pl.Int32, strict=False)
                )
                .otherwise(None)
                .alias("month"),
            )
            .filter(pl.col("year").is_not_null(), pl.col("year") >= start_year)
            .with_columns(
                pl.when(pl.col("month").is_not_null())
                .then(pl.date(pl.col("year"), pl.col("month"), 1))
                .otherwise(None)
                .alias("date")
            )
            .drop(["year_raw", "value_raw"])
            .unique(subset=["series_id", "year", "period"], keep="last")
            .sort(["series_id", "year", "period"])
        )
        assert_unique_series_period(df, f"bls_{family}_food_prices")
        return df

    return (
        bls_v2_post_batch,
        build_year_windows,
        chunk_list,
        parse_bls_codes,
        parse_bls_v2_batch_files,
        sha256_file,
        utc_now_iso,
        write_json_atomic,
        write_parquet_atomic,
    )


@app.cell
def _(
    acquire_live,
    bls_api_key,
    bls_v2_post_batch,
    build_year_windows,
    chunk_list,
    end_year,
    json,
    manifest_path,
    raw_dir,
    refresh_existing,
    selected_families,
    series_catalog,
    sha256_file,
    start_year,
    time,
    utc_now_iso,
    write_json_atomic,
):
    manifest = (
        json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    )
    ready_families = {}
    year_windows = build_year_windows(start_year, end_year, max_span=20)
    total_pending = 0

    print(
        f"Pure BLS API v2 food-price acquisition "
        f"({start_year}..{end_year}, windows={year_windows}, live={acquire_live})"
    )

    for _fam in selected_families:
        _fam_dir = raw_dir / _fam
        _id_list_path = _fam_dir / "bls_v2_series_ids.json"
        _batch_dir = _fam_dir / "bls_v2"
        _series_ids = series_catalog[_fam]
        _chunks = chunk_list(_series_ids, 50)

        _pending_batches = []
        for _c_idx, _chunk in enumerate(_chunks, start=1):
            for _w_start, _w_end in year_windows:
                _bpath = (
                    _batch_dir / f"batch_{_c_idx:03d}_{_w_start}_{_w_end}.json"
                )
                if not _bpath.exists() or (acquire_live and refresh_existing):
                    _pending_batches.append(
                        (_c_idx, _chunk, _w_start, _w_end, _bpath)
                    )

        total_pending += len(_pending_batches)
        if _pending_batches and not acquire_live:
            print(
                f"  [{_fam}] {len(_series_ids):4d} series -> "
                f"{len(_pending_batches):3d} BLS API v2 POST requests pending"
            )
            ready_families[_fam] = False
            continue

        if _pending_batches and acquire_live:
            write_json_atomic(
                {
                    "source": "BLS Public Data API v2",
                    "family": _fam,
                    "series_ids": _series_ids,
                },
                _id_list_path,
            )
            print(
                f"[{_fam}] Fetching {len(_pending_batches)} BLS API v2 batches "
                f"({len(_series_ids)} series, {start_year}..{end_year})..."
            )
            for _b_i, (_c_idx, _chunk, _w_start, _w_end, _bpath) in enumerate(
                _pending_batches, start=1
            ):
                _include_cat = _w_end == year_windows[-1][1]
                _resp = bls_v2_post_batch(
                    _chunk,
                    _w_start,
                    _w_end,
                    bls_api_key,
                    include_catalog=_include_cat,
                )
                write_json_atomic(_resp, _bpath)
                print(
                    f"  [{_fam}] Saved {_bpath.name} "
                    f"({_b_i}/{len(_pending_batches)})"
                )
                time.sleep(0.5)

            manifest[_fam] = {
                "source": "BLS Public Data API v2",
                "series_requested": len(_series_ids),
                "batches": len(_chunks) * len(year_windows),
                "year_windows": year_windows,
                "series_ids_sha256": sha256_file(_id_list_path),
                "retrieved_utc": utc_now_iso(),
            }
            write_json_atomic(manifest, manifest_path)

        ready_families[_fam] = True

    if not acquire_live and total_pending > 0:
        print(
            f"\nCache-only dry plan: {total_pending} total BLS API v2 POST "
            "requests pending (limit: 500/day with BLS_API_KEY). "
            "Set H2A_ACQUIRE_BLS_FOOD_PRICES=1 to execute."
        )

    return (ready_families,)


@app.cell
def _(
    outputs,
    parse_bls_v2_batch_files,
    raw_dir,
    ready_families,
    selected_families,
    series_catalog,
    start_year,
    write_parquet_atomic,
):
    for _fam in selected_families:
        if not ready_families.get(_fam):
            print(f"[{_fam}] Skipping Parquet build until raw cache is ready.")
            continue

        _batch_paths = sorted((raw_dir / _fam / "bls_v2").glob("batch_*.json"))
        _df = parse_bls_v2_batch_files(
            _batch_paths, _fam, start_year=start_year
        )
        write_parquet_atomic(_df, outputs[_fam])
        _n_req = len(series_catalog[_fam])
        _n_active = _df["series_id"].n_unique()
        print(
            f"[{_fam}] Wrote {outputs[_fam]}: {_df.height:,} rows, "
            f"{_n_active}/{_n_req} active series "
            f"({_df['date'].min()} .. {_df['date'].max()})"
        )


if __name__ == "__main__":
    app.run()
