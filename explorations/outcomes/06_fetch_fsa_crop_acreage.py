# Purpose: Download FSA crop acreage data (acres reported to FSA by county and
# crop: planted, prevented planted, failed), one release per crop year
# 2009-2024, and check whether 2025 or 2026 files are posted. Exploratory.
# Provider: USDA Farm Service Agency, Crop Acreage Data,
#   https://www.fsa.usda.gov/tools/informational/freedom-information-act-foia/electronic-reading-room/frequently-requested/crop-acreage-data
# Coverage: on 2026-12-19 the page listed nothing after "2024 acreage data as
#           of September 3, 2024", so there is no 2025 or 2026 crop year here.
# Credentials: none. Live requests need H2A_ACQUIRE_OUTCOMES=1.
# Outputs: data/raw/outcomes/fsa_crop_acreage/*.zip, MANIFEST.csv,
#          release_check.json;
#          data/intermediate/outcomes/fsa_crop_acreage_county.parquet.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import html
    import io
    import json
    import re
    import sys
    from datetime import UTC, datetime
    from zipfile import ZipFile

    import polars as pl

    from h2a.geography import assert_geo_columns, geo_expr
    from h2a.paths import INTERMEDIATE, RAW, ROOT

    sys.path.insert(0, str(ROOT / "explorations" / "outcomes"))
    import fetch_helpers

    return (
        INTERMEDIATE,
        RAW,
        UTC,
        ZipFile,
        assert_geo_columns,
        datetime,
        fetch_helpers,
        geo_expr,
        html,
        io,
        json,
        pl,
        re,
    )


@app.cell
def _(INTERMEDIATE, RAW):
    raw_dir = RAW / "outcomes" / "fsa_crop_acreage"
    out_dir = INTERMEDIATE / "outcomes"
    page_url = (
        "https://www.fsa.usda.gov/tools/informational/freedom-information-act-foia/"
        "electronic-reading-room/frequently-requested/crop-acreage-data"
    )
    base_url = "https://www.fsa.usda.gov/sites/default/files/documents/"
    # The site drops connections from the bare client default, so the agent
    # string names a research client.
    user_agent = "Mozilla/5.0 (X11; Linux x86_64) research-data-client"

    # Last release listed for each crop year on 2026-12-19 (the January file
    # of the following year, except 2024, whose last listed release is
    # September 3, 2024). crop year -> (remote file, label on the page)
    final_releases = {
        2009: ("2009_fsa_acres_detail_final_7.zip", "2009 by crop by county"),
        2010: ("2010_fsa_acres_detail_final_5.zip", "2010 by crop by county"),
        2011: ("2011_fsa_acres_detail_jan2012.zip", "as of Jan 2012 FINAL"),
        2012: ("2012_fsa_acres_jan_2013.zip", "as of January 2013"),
        2013: ("2013_fsa_acres_jan_2014.zip", "as of January 2014"),
        2014: ("2014_fsa_acres_Jan2014.zip", "as of January 2015"),
        2015: ("2015_fsa_acres_Jan2016_sq19.zip", "as of January 1, 2016"),
        2016: ("2016_fsa_acres_jan2017_edr32.zip", "as of January 1, 2017"),
        2017: ("2017_fsa_acres_jan2018.zip", "as of January 16, 2018"),
        2018: ("2018_fsa_acres_Jan-2019-kgcr.zip", "as of January 28, 2019"),
        2019: ("2019_fsa_acres_jan2020_stlno1.zip", "as of January 1, 2020"),
        2020: ("2020_fsa_acres_as_of_010521-BbO60I.zip", "as of January 5, 2021"),
        2021: ("2021_fsa_acres_web_as_of_010322.zip", "as of January 3, 2022"),
        2022: ("vc8Jn1nR42.zip", "as of January 3, 2023"),
        2023: ("3QPVeIgPizDl.zip", "as of January 2, 2024"),
        2024: ("ZarlPtaEjGLZ.zip", "as of September 3, 2024"),
    }
    return base_url, final_releases, out_dir, page_url, raw_dir, user_agent


@app.cell
def _(
    UTC,
    base_url,
    datetime,
    fetch_helpers,
    final_releases,
    html,
    json,
    page_url,
    raw_dir,
    re,
    user_agent,
):
    targets = [
        (f"fsa_crop_acreage_{year}.zip", base_url + remote)
        for year, (remote, _) in final_releases.items()
    ]
    fetch_helpers.print_plan("fsa_crop_acreage", targets, raw_dir)

    download_status = {}
    if fetch_helpers.acquire_enabled():
        _session = fetch_helpers.make_session(user_agent)
        for _name, _url in targets:
            download_status[_name] = fetch_helpers.download(_session, _url, raw_dir, _name)
            print(f"  {download_status[_name]:<12} {_name}")

        # One request to the listing page: which crop years are posted?
        _page = _session.get(page_url, timeout=120)
        _labels = [
            html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", label))).strip()
            for _, label in re.findall(
                r'<a[^>]+href="([^"]+\.(?:zip|ZIP))"[^>]*>(.*?)</a>', _page.text, flags=re.S
            )
        ]
        _years = sorted({label[:4] for label in _labels if re.match(r"20\d\d", label)})
        raw_dir.mkdir(parents=True, exist_ok=True)
        (raw_dir / "release_check.json").write_text(
            json.dumps(
                {
                    "checked_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "page": page_url,
                    "http_status": _page.status_code,
                    "crop_years_listed": _years,
                    "labels_2025_or_later": [
                        label for label in _labels if label[:4] in ("2025", "2026", "2027")
                    ],
                    "newest_label": _labels[1] if len(_labels) > 1 else None,
                },
                indent=2,
            )
        )
        print(f"[fsa_crop_acreage] crop years listed: {_years[0]}-{_years[-1]}")
        _session.close()
    return (download_status,)


@app.cell
def _(
    ZipFile,
    assert_geo_columns,
    download_status,
    final_releases,
    geo_expr,
    io,
    out_dir,
    pl,
    raw_dir,
):
    # County-by-crop rows. From 2012 the workbook has a `county_data` sheet;
    # 2009-2011 have a single detail sheet with other column names. The header
    # row is found by its first cell because some years carry a title row.
    # FSA county codes are FSA administrative codes: most equal county FIPS,
    # but the match is not guaranteed, so check coverage before merging.
    # Before 2012 `Crop Type` is a code and `Crop Type Name` the name; from
    # 2012 `Crop Type` is the name. Intended use is a code before 2012 and a
    # word after; it is kept as published.
    rename_early = {
        "state": "state_code",
        "state_abbrev": "state_name",
        "crop_type": "crop_type_code",
        "crop_type_name": "crop_type",
        "planted_total": "planted_acres",
        "prevented_total": "prevented_acres",
        "failed_total": "failed_acres",
        "volunteer_total": "volunteer_acres",
        "not_planted_total": "not_planted_acres",
        "plant_and_fail_total": "planted_and_failed_acres",
    }
    rename_late = {
        "state": "state_name",
        "county": "county_name",
        "crop": "crop_name",
        "failded_acres": "failed_acres",
    }
    text_columns = [
        "state_name",
        "county_name",
        "crop_code",
        "crop_name",
        "crop_type",
        "crop_type_code",
        "intended_use",
        "irrigation_practice",
    ]
    acre_columns = [
        "planted_acres",
        "volunteer_acres",
        "failed_acres",
        "prevented_acres",
        "not_planted_acres",
        "planted_and_failed_acres",
    ]

    def read_county_rows(archive_path, crop_year):
        with ZipFile(archive_path) as archive:
            members = [name for name in archive.namelist() if name.lower().endswith(".xlsx")]
            if len(members) != 1:
                raise ValueError(f"{archive_path.name}: expected one workbook, found {members}")
            workbook = archive.read(members[0])
        sheet = "county_data" if crop_year >= 2012 else "Sheet1"
        raw = pl.read_excel(
            io.BytesIO(workbook),
            sheet_name=sheet,
            engine="calamine",
            has_header=False,
            infer_schema_length=0,
        ).with_columns(pl.all().cast(pl.String))
        head = raw.head(20).rows()
        header_at = next(
            i
            for i, row in enumerate(head)
            if row[0] in ("State Code", "State") and row[1] == "County Code"
        )
        rename_map = rename_late if crop_year >= 2012 else rename_early
        names = []
        for value in raw.row(header_at):
            name = "_".join(str(value).strip().lower().split())
            names.append(rename_map.get(name, name))
        if len(set(names)) != len(names):
            raise ValueError(f"{archive_path.name}: duplicate column names {names}")
        body = raw.slice(header_at + 1).rename(dict(zip(raw.columns, names)))
        # Keep data rows only: some workbooks repeat a header or add notes.
        body = body.filter(
            pl.col("state_code").str.strip_chars().str.contains(r"^\d{1,2}$")
            & pl.col("county_code").str.strip_chars().str.contains(r"^\d{1,3}$")
        )
        dropped = raw.height - header_at - 1 - body.height
        if dropped:
            print(f"    {archive_path.name}: dropped {dropped} non-data rows")
        keep_text = [name for name in text_columns if name in body.columns]
        keep_acres = [name for name in acre_columns if name in body.columns]
        return body.select(
            pl.lit(crop_year).cast(pl.Int32).alias("crop_year"),
            pl.col("state_code").str.strip_chars().str.zfill(2).alias("state_fips"),
            (
                pl.col("state_code").str.strip_chars().str.zfill(2)
                + pl.col("county_code").str.strip_chars().str.zfill(3)
            ).alias("fsa_state_county_code"),
            *[pl.col(name).str.strip_chars() for name in keep_text],
            *[
                pl.col(name).str.replace_all(",", "").cast(pl.Float64, strict=False)
                for name in keep_acres
            ],
            pl.lit(archive_path.name).alias("source_file"),
        )

    _ = download_status
    _frames = []
    for _year in final_releases:
        _archive = raw_dir / f"fsa_crop_acreage_{_year}.zip"
        if not _archive.exists():
            print(f"  missing, not parsed: {_archive.name}")
            continue
        _frame = read_county_rows(_archive, _year)
        print(f"  {_archive.name}: {_frame.height} rows, {_frame.width} columns")
        _frames.append(_frame)
    if _frames:
        fsa_county = pl.concat(_frames, how="diagonal")
        # County code through the shared normalizer (strings, 2010 vintage).
        _codes = fsa_county.select("fsa_state_county_code").unique()
        _codes = _codes.with_columns(
            geo_expr("fsa_state_county_code", "county_fips", vintage_2010=True)
        )
        fsa_county = fsa_county.join(_codes, on="fsa_state_county_code", how="left")
        assert_geo_columns(fsa_county, ["state_fips", "county_fips"])
        out_dir.mkdir(parents=True, exist_ok=True)
        fsa_county.write_parquet(out_dir / "fsa_crop_acreage_county.parquet")
    return


if __name__ == "__main__":
    app.run()
