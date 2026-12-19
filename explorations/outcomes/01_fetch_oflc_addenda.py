# Purpose: Download the OFLC H-2A Addendum A (pay by crop and activity) and
# Addendum B Housing disclosure files, FY2020-FY2026 Q4, and check whether a
# FY2027 release is posted. Exploratory; nothing here feeds run_all.sh.
# Provider: U.S. Department of Labor, Office of Foreign Labor Certification,
#           https://www.dol.gov/agencies/eta/foreign-labor/performance
# Credentials: none. Live requests need H2A_ACQUIRE_OUTCOMES=1.
# Inputs: none on disk.
# Outputs: data/raw/outcomes/oflc_addenda/*.xlsx, *.pdf, MANIFEST.csv,
#          release_check.json;
#          data/intermediate/outcomes/oflc_addendum_a.parquet,
#          data/intermediate/outcomes/oflc_addendum_b_housing.parquet.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import re
    import sys
    from datetime import UTC, datetime

    import polars as pl

    from h2a.paths import INTERMEDIATE, RAW, ROOT

    sys.path.insert(0, str(ROOT / "explorations" / "outcomes"))
    import fetch_helpers

    return INTERMEDIATE, RAW, UTC, datetime, fetch_helpers, json, pl, re


@app.cell
def _(INTERMEDIATE, RAW):
    raw_dir = RAW / "outcomes" / "oflc_addenda"
    out_dir = INTERMEDIATE / "outcomes"
    base_url = "https://www.dol.gov/sites/dolgov/files/ETA/oflc/pdfs/"
    performance_url = "https://www.dol.gov/agencies/eta/foreign-labor/performance"

    # File names as listed on the performance page on 2026-12-19.
    # (fiscal year, form label, path under base_url)
    addendum_a_files = [
        (2020, "single", "H-2A_FY2020_AddendumA.xlsx"),
        (2021, "single", "H-2A_Addendum_A_FY2021.xlsx"),
        (2022, "single", "H-2A_Addendum_A_Disclosure_Data_FY2022_Q4.xlsx"),
        (2023, "single", "H-2A_Addendum_A_Disclosure_Data_FY2023_Q4.xlsx"),
        (2024, "single", "H-2A_Addendum_A_Disclosure_Data_FY2024_Q4.xlsx"),
        (2025, "old_form", "H-2A_Addendum_A_FY2025_Q4_old_form.xlsx"),
        (2025, "new_form", "H-2A_Addendum_A_FY2025_Q4_New_Form.xlsx"),
        (2026, "single", "FY26Q4/H-2A_Addendum_A_FY2026_Q4.xlsx"),
    ]
    housing_files = [
        (2020, "single", "H-2A_FY2020_AddendumB_Housing.xlsx"),
        (2021, "single", "H-2A_Addendum_B_Housing_FY2021.xlsx"),
        (2022, "single", "H-2A_Addendum_B_Housing_FY2022_Q4.xlsx"),
        (2023, "single", "H-2A_Addendum_B_Housing_FY2023_Q4.xlsx"),
        (2024, "single", "H-2A_Addendum_B_Housing_FY2024_Q4.xlsx"),
        (2025, "single", "H-2A_Addendum_B_Housing_FY2025_Q4.xlsx"),
        (2026, "single", "FY26Q4/H-2A_Addendum_B_Housing_FY2026_Q4.xlsx"),
    ]
    layout_files = [
        "FY26Q4/H-2A_Addendum_A_Record_Layout_FY2026_Q4.pdf",
        "FY26Q4/H-2A_Addendum_B_Housing_Record_Layout_FY2026_Q4.pdf",
        "H-2A_Addendum_A_Record_Layout_FY2025_Q4_new_form.pdf",
        "H-2A_Addendum_A_Record_Layout_FY2025_Q4_old_form.pdf",
    ]
    return (
        addendum_a_files,
        base_url,
        housing_files,
        layout_files,
        out_dir,
        performance_url,
        raw_dir,
    )


@app.cell
def _(
    UTC,
    addendum_a_files,
    base_url,
    datetime,
    fetch_helpers,
    housing_files,
    json,
    layout_files,
    performance_url,
    raw_dir,
    re,
):
    _paths = (
        [path for _, _, path in addendum_a_files]
        + [path for _, _, path in housing_files]
        + layout_files
    )
    targets = [(path.rsplit("/", 1)[-1], base_url + path) for path in _paths]
    fetch_helpers.print_plan("oflc_addenda", targets, raw_dir)

    download_status = {}
    if fetch_helpers.acquire_enabled():
        # dol.gov refuses some browser-like agent strings; the plain client
        # default is accepted.
        _session = fetch_helpers.make_session()
        for _name, _url in targets:
            download_status[_name] = fetch_helpers.download(_session, _url, raw_dir, _name)
            print(f"  {download_status[_name]:<12} {_name}")

        # One request to the listing page: is any FY2027 file posted yet?
        _page = _session.get(performance_url, timeout=120)
        _links = sorted(
            set(re.findall(r'href="([^"]*H-?2A[^"]*\.(?:xlsx|pdf))"', _page.text, flags=re.I))
        )
        _fy2027 = [link for link in _links if re.search(r"FY2027|FY27", link, flags=re.I)]
        raw_dir.mkdir(parents=True, exist_ok=True)
        (raw_dir / "release_check.json").write_text(
            json.dumps(
                {
                    "checked_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "page": performance_url,
                    "http_status": _page.status_code,
                    "h2a_links_listed": len(_links),
                    "fy2027_links": _fy2027,
                },
                indent=2,
            )
        )
        print(f"[oflc_addenda] FY2027 files listed: {len(_fy2027)}")
        _session.close()
    return (download_status,)


@app.cell
def _(addendum_a_files, download_status, fetch_helpers, housing_files, out_dir, pl, raw_dir):
    # Parse whatever is on disk. Every source column is kept as text; the
    # layouts differ across years, so years are stacked by column name.
    def stack_files(file_list):
        frames = []
        for fiscal_year, form_label, path in file_list:
            local = raw_dir / path.rsplit("/", 1)[-1]
            if not local.exists():
                print(f"  missing, not parsed: {local.name}")
                continue
            frame = fetch_helpers.read_xlsx_strings(local).with_columns(
                pl.lit(fiscal_year).cast(pl.Int32).alias("fiscal_year"),
                pl.lit(form_label).alias("form_version"),
                pl.lit(local.name).alias("source_file"),
            )
            print(f"  {local.name}: {frame.height} rows, {frame.width} columns")
            frames.append(frame)
        if not frames:
            return None
        return pl.concat(frames, how="diagonal")

    _ = download_status
    out_dir.mkdir(parents=True, exist_ok=True)
    addendum_a = stack_files(addendum_a_files)
    if addendum_a is not None:
        addendum_a.write_parquet(out_dir / "oflc_addendum_a.parquet")
    housing = stack_files(housing_files)
    if housing is not None:
        housing.write_parquet(out_dir / "oflc_addendum_b_housing.parquet")
    return


if __name__ == "__main__":
    app.run()
