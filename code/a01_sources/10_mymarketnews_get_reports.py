# Purpose: Download and cache USDA MyMarketNews (MARS API v1.2) report data
# across Terminal, Shipping Point, Movement, and Retail families by slug/year.
# Inputs: USDA_MYMARKETNEWS_API_KEY in .env (for live calls) and MARS manifest.
# Outputs: data/intermediate/cache/mymarketnews_reports_manifest.parquet,
#          data/intermediate/cache/mymarketnews_no_reports.json,
#          data/raw/mymarketnews_reports/mymarketnews_reports_terminal_headers.parquet,
#          and partitioned data/raw/mymarketnews_reports/{year}/{prefix}_{year}_{slug}.parquet.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import calendar
    import json
    import os
    import time
    from datetime import date

    import polars as pl
    import requests
    from dotenv import load_dotenv
    from requests.auth import HTTPBasicAuth

    from h2a.paths import CACHE, RAW, ROOT

    return (
        CACHE,
        HTTPBasicAuth,
        RAW,
        ROOT,
        calendar,
        date,
        json,
        load_dotenv,
        os,
        pl,
        requests,
        time,
    )


@app.cell
def _(CACHE, HTTPBasicAuth, RAW, ROOT, load_dotenv, os):
    load_dotenv(ROOT / ".env")

    base_url = "https://marsapi.ams.usda.gov/services/v1.2/reports/"
    reports_path = RAW / "mymarketnews_reports"
    manifest_file = CACHE / "mymarketnews_reports_manifest.parquet"
    no_reports_file = CACHE / "mymarketnews_no_reports.json"

    acquire_live = os.getenv("H2A_ACQUIRE_MYMARKETNEWS", "0") == "1"
    refresh_manifest = os.getenv("H2A_MYMARKETNEWS_REFRESH_MANIFEST", "0") == "1"
    start_year = int(os.getenv("H2A_MYMARKETNEWS_START_YEAR", "2004"))
    end_year = int(os.getenv("H2A_MYMARKETNEWS_END_YEAR", "2026"))

    raw_families = os.getenv(
        "H2A_MYMARKETNEWS_FAMILIES", "terminal,shipping,movement,retail_sc"
    )
    selected_families = [
        item.strip() for item in raw_families.split(",") if item.strip()
    ]

    raw_refresh_years = os.getenv("H2A_MYMARKETNEWS_REFRESH_YEARS", "")
    refresh_years = {
        int(item.strip())
        for item in raw_refresh_years.split(",")
        if item.strip()
    }

    api_key = os.getenv("USDA_MYMARKETNEWS_API_KEY", "").strip()
    if acquire_live and not api_key:
        raise RuntimeError(
            "USDA_MYMARKETNEWS_API_KEY must be set in .env or the environment "
            "when H2A_ACQUIRE_MYMARKETNEWS=1."
        )
    api_auth = HTTPBasicAuth(api_key, "") if api_key else None

    # Maps each logical family key to its manifest market_types filter and
    # (output_file_prefix, MARS reportSection name) pairs.
    family_specs = {
        "terminal": {
            "market_type": "Terminal",
            "sections": [("terminal", "Report Details")],
        },
        "shipping": {
            "market_type": "Shipping Point",
            "sections": [("shipping", "Report Details")],
        },
        "movement": {
            "market_type": "Movement",
            "sections": [("movement", "Report Details")],
        },
        "retail_sc": {
            "market_type": "Retail - Specialty Crops",
            "sections": [
                ("retail_sc", "Report Details"),
                ("retail_sc_region", "Report by Region"),
            ],
        },
        "retail_dairy": {
            "market_type": "Retail - Dairy",
            "sections": [("retail_dairy", "Report Details")],
        },
        "retail_lpe": {
            "market_type": "Retail - Livestock/Poultry/Egg",
            "sections": [("retail_lpe", "Report Details")],
        },
    }

    unknown_families = [
        fam for fam in selected_families if fam not in family_specs
    ]
    if unknown_families:
        raise ValueError(
            f"Unknown H2A_MYMARKETNEWS_FAMILIES entries: {unknown_families}. "
            f"Supported: {sorted(family_specs)}"
        )

    return (
        acquire_live,
        api_auth,
        base_url,
        end_year,
        family_specs,
        manifest_file,
        no_reports_file,
        refresh_manifest,
        refresh_years,
        reports_path,
        selected_families,
        start_year,
    )


@app.cell
def _(calendar, date, pl, requests, time):
    def get_json(url, auth, *, timeout=(20, 300), max_attempts=6):
        last_error = None
        for attempt in range(1, max_attempts + 1):
            try:
                response = requests.get(url=url, auth=auth, timeout=timeout)
                response.raise_for_status()
                return response.json()
            except (requests.exceptions.RequestException, ValueError) as exc:
                last_error = exc
                if attempt == max_attempts:
                    break

                delay = min(300, 5 * 2 ** (attempt - 1))
                print(
                    f"Request failed on attempt {attempt}/{max_attempts}; "
                    f"retrying in {delay}s: {url}"
                )
                time.sleep(delay)

        raise RuntimeError(
            f"Request failed after {max_attempts} attempts: {url}"
        ) from last_error

    def format_mars_date(d):
        return f"{d.month:02d}/{d.day:02d}/{d.year:04d}"

    def split_date_range(begin_date, end_date):
        """Split an inclusive date span into two roughly equal halves."""
        if begin_date >= end_date:
            raise ValueError(
                f"Cannot split single-day range {begin_date}..{end_date}."
            )
        if begin_date.month == 1 and begin_date.day == 1 and end_date.month == 12 and end_date.day == 31 and begin_date.year == end_date.year:
            return [
                (date(begin_date.year, 1, 1), date(begin_date.year, 6, 30)),
                (date(begin_date.year, 7, 1), date(begin_date.year, 12, 31)),
            ]
        if begin_date.year == end_date.year and begin_date.month < end_date.month:
            mid_month = (begin_date.month + end_date.month) // 2
            mid_last_day = calendar.monthrange(begin_date.year, mid_month)[1]
            return [
                (begin_date, date(begin_date.year, mid_month, mid_last_day)),
                (date(begin_date.year, mid_month + 1, 1), end_date),
            ]
        mid_ordinal = (begin_date.toordinal() + end_date.toordinal()) // 2
        mid_date = date.fromordinal(mid_ordinal)
        return [
            (begin_date, mid_date),
            (date.fromordinal(mid_ordinal + 1), end_date),
        ]

    def extract_section_payload(
        payload, target_section_name, manifest_section_names=None
    ):
        """Resolve a named section from a MARS v1.2 allSections=true response."""
        if isinstance(payload, dict):
            return payload
        if not isinstance(payload, list):
            raise TypeError(f"Unexpected MARS payload type: {type(payload)}")

        target_norm = target_section_name.strip().lower()
        for item in payload:
            if not isinstance(item, dict):
                continue
            for key in ("reportSection", "sectionName", "section_title"):
                val = item.get(key)
                if isinstance(val, str) and val.strip().lower() == target_norm:
                    return item

        if manifest_section_names:
            lowered = [s.strip().lower() for s in manifest_section_names]
            if target_norm in lowered:
                idx = lowered.index(target_norm)
                if idx < len(payload) and isinstance(payload[idx], dict):
                    return payload[idx]

        available = [
            item.get("reportSection") or item.get("sectionName")
            for item in payload
            if isinstance(item, dict)
        ]
        raise KeyError(
            f"Section {target_section_name!r} not found in MARS response. "
            f"Available sections: {available}; manifest: {manifest_section_names}"
        )

    def fetch_slug_sections_for_range(
        base_url,
        api_auth,
        slug,
        begin_date,
        end_date,
        section_specs,
        manifest_section_names=None,
        *,
        row_limit=100000,
    ):
        """Fetch one or more named MARS sections for a date range, splitting on >100k rows."""
        url = (
            f"{base_url}{slug}?q="
            f"report_begin_date={format_mars_date(begin_date)}:"
            f"{format_mars_date(end_date)}&allSections=true"
        )
        payload = get_json(url, api_auth)

        extracted = {}
        needs_split = False
        for prefix, section_name in section_specs:
            sec_obj = extract_section_payload(
                payload, section_name, manifest_section_names
            )
            total_rows = int(sec_obj.get("stats", {}).get("totalRows", 0))
            if total_rows > row_limit:
                needs_split = True
            extracted[prefix] = (total_rows, sec_obj.get("results", []))

        if needs_split and begin_date < end_date:
            print(
                f"Slug {slug} ({begin_date}..{end_date}) exceeded {row_limit:,} rows; "
                "splitting date range"
            )
            combined = {prefix: [] for prefix, _ in section_specs}
            for sub_begin, sub_end in split_date_range(begin_date, end_date):
                sub_frames = fetch_slug_sections_for_range(
                    base_url,
                    api_auth,
                    slug,
                    sub_begin,
                    sub_end,
                    section_specs,
                    manifest_section_names,
                    row_limit=row_limit,
                )
                for prefix, frame in sub_frames.items():
                    if frame is not None and frame.height > 0:
                        combined[prefix].append(frame)

            out = {}
            for prefix, frames in combined.items():
                out[prefix] = (
                    pl.concat(frames, how="diagonal_relaxed")
                    if frames
                    else None
                )
            return out

        out = {}
        for prefix, (total_rows, rows) in extracted.items():
            if total_rows == 0 or not rows:
                out[prefix] = None
            else:
                out[prefix] = pl.from_dicts(
                    rows, infer_schema_length=None
                ).fill_null("")
        return out

    def write_parquet_atomic(df, destination):
        tmp_path = destination.with_suffix(".parquet.tmp")
        df.write_parquet(tmp_path)
        tmp_path.replace(destination)

    return (
        extract_section_payload,
        fetch_slug_sections_for_range,
        get_json,
        split_date_range,
        write_parquet_atomic,
    )


@app.cell
def _(
    acquire_live,
    api_auth,
    base_url,
    get_json,
    manifest_file,
    pl,
    refresh_manifest,
    write_parquet_atomic,
):
    if manifest_file.exists() and not (acquire_live and refresh_manifest):
        print(f"Loaded cached manifest: {manifest_file}")
        manifest = pl.read_parquet(manifest_file)
    elif acquire_live:
        print(f"Fetching MARS report manifest from {base_url}")
        manifest_json = get_json(base_url, api_auth)
        manifest = pl.from_dicts(manifest_json, infer_schema_length=None)
        manifest_file.parent.mkdir(parents=True, exist_ok=True)
        write_parquet_atomic(manifest, manifest_file)
    else:
        raise RuntimeError(
            f"Missing cached manifest {manifest_file}. "
            "Set H2A_ACQUIRE_MYMARKETNEWS=1 to fetch from the MARS API."
        )
    return (manifest,)


@app.cell
def _(family_specs, manifest, pl, selected_families):
    slug_catalog = {}
    section_names_by_slug = {}

    for _fam in selected_families:
        _mtype = family_specs[_fam]["market_type"]
        _sub = (
            manifest.filter(
                pl.col("market_types").list.contains(_mtype),
                ~pl.col("offices").list.contains(
                    "Washington, DC International - SC"
                ),
            )
            .unique(subset=["slug_id"])
            .sort("slug_id")
        )
        slug_catalog[_fam] = _sub["slug_id"].cast(pl.String).to_list()
        for _row in _sub.select(["slug_id", "sectionNames"]).iter_rows(
            named=True
        ):
            section_names_by_slug[str(_row["slug_id"])] = _row["sectionNames"]

    terminal_market_slugs = slug_catalog.get("terminal", [])
    shipping_point_slugs = slug_catalog.get("shipping", [])

    print("Selected MARS slug counts:")
    for _fam in selected_families:
        print(f"  {_fam:14s}: {len(slug_catalog[_fam]):3d} slugs")

    return (
        section_names_by_slug,
        shipping_point_slugs,
        slug_catalog,
        terminal_market_slugs,
    )


@app.cell
def _(
    acquire_live,
    api_auth,
    base_url,
    get_json,
    pl,
    reports_path,
    terminal_market_slugs,
    time,
    write_parquet_atomic,
):
    report_header_file = (
        reports_path / "mymarketnews_reports_terminal_headers.parquet"
    )
    if report_header_file.exists():
        print(f"Loaded cached terminal report headers: {report_header_file}")
    elif acquire_live and terminal_market_slugs:
        reports_path.mkdir(parents=True, exist_ok=True)
        header_frames = []
        for _slug_id in terminal_market_slugs:
            request_url = f"{base_url}{_slug_id}"
            print(f"Fetching terminal header: {request_url}")
            report_header_json = get_json(request_url, api_auth)
            _df = pl.from_dicts(
                report_header_json["results"], infer_schema_length=None
            ).fill_null("")
            header_frames.append(_df)
            time.sleep(1)

        report_headers = pl.concat(header_frames, how="diagonal_relaxed")
        write_parquet_atomic(report_headers, report_header_file)
    elif terminal_market_slugs:
        print(
            f"Dry plan: missing terminal header cache ({report_header_file}); "
            f"would fetch {len(terminal_market_slugs)} headers when "
            "H2A_ACQUIRE_MYMARKETNEWS=1."
        )


@app.cell
def _(json, no_reports_file):
    if no_reports_file.exists():
        no_reports = {
            (item["report_type"], int(item["year"]), str(item["slug"]))
            for item in json.loads(no_reports_file.read_text())
        }
    else:
        no_reports = set()

    def write_no_reports_cache():
        payload = [
            {"report_type": report_type, "year": year, "slug": slug}
            for report_type, year, slug in sorted(no_reports)
        ]
        no_reports_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_file = no_reports_file.with_suffix(".tmp")
        tmp_file.write_text(json.dumps(payload, indent=2))
        tmp_file.replace(no_reports_file)

    return no_reports, write_no_reports_cache


@app.cell
def _(
    acquire_live,
    api_auth,
    base_url,
    date,
    end_year,
    family_specs,
    fetch_slug_sections_for_range,
    no_reports,
    refresh_years,
    reports_path,
    section_names_by_slug,
    selected_families,
    slug_catalog,
    start_year,
    write_no_reports_cache,
    write_parquet_atomic,
):
    plan_counts = {}
    for report_family in selected_families:
        slug_list = slug_catalog[report_family]
        section_specs = family_specs[report_family]["sections"]
        n_existing = 0
        n_no_report = 0
        n_to_fetch = 0

        for year in range(start_year, end_year + 1):
            year_path = reports_path / str(year)
            force_refresh = year in refresh_years

            for slug in slug_list:
                output_paths = {
                    prefix: year_path / f"{prefix}_{year}_{slug}.parquet"
                    for prefix, _ in section_specs
                }
                all_exist = all(p.exists() for p in output_paths.values())
                cache_key = (report_family, year, str(slug))

                if all_exist and not force_refresh:
                    n_existing += 1
                    continue
                if cache_key in no_reports and not force_refresh:
                    n_no_report += 1
                    continue

                n_to_fetch += 1
                if not acquire_live:
                    continue

                year_path.mkdir(parents=True, exist_ok=True)
                fetched = fetch_slug_sections_for_range(
                    base_url,
                    api_auth,
                    slug,
                    date(year, 1, 1),
                    date(year, 12, 31),
                    section_specs,
                    section_names_by_slug.get(str(slug)),
                )

                wrote_any = False
                for prefix, df in fetched.items():
                    if df is not None and df.height > 0:
                        write_parquet_atomic(df, output_paths[prefix])
                        print(
                            f"Saved {output_paths[prefix].name} "
                            f"({df.height:,} rows)"
                        )
                        wrote_any = True

                if wrote_any:
                    if cache_key in no_reports:
                        no_reports.discard(cache_key)
                        write_no_reports_cache()
                else:
                    print(
                        f"No results available for {report_family} "
                        f"slug {slug} in {year}"
                    )
                    no_reports.add(cache_key)
                    write_no_reports_cache()

        plan_counts[report_family] = {
            "existing": n_existing,
            "cached_no_report": n_no_report,
            "to_fetch": n_to_fetch,
        }

    mode_label = "LIVE RUN COMPLETE" if acquire_live else "CACHE-ONLY DRY PLAN"
    print(
        f"\n=== MyMarketNews {mode_label} ({start_year}..{end_year}; "
        f"refresh_years={sorted(refresh_years)}) ==="
    )
    for _fam, _counts in plan_counts.items():
        print(
            f"  {_fam:14s}: existing={_counts['existing']:4d}, "
            f"no_report={_counts['cached_no_report']:4d}, "
            f"requests_needed={_counts['to_fetch']:4d}"
        )
    if not acquire_live:
        print(
            "Set H2A_ACQUIRE_MYMARKETNEWS=1 to execute the pending MARS API "
            "requests (optionally H2A_MYMARKETNEWS_REFRESH_MANIFEST=1 and "
            "H2A_MYMARKETNEWS_REFRESH_YEARS=2026)."
        )


if __name__ == "__main__":
    app.run()
