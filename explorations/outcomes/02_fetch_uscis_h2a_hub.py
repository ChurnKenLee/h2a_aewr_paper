# Purpose: Download the USCIS H-2A Employer Data Hub yearly files (petition
# approvals and denials by petitioner). Exploratory.
# Provider: U.S. Citizenship and Immigration Services,
#           https://www.uscis.gov/archive/h-2a-employer-data-hub-files
# Coverage: the files page lists FY2015-FY2023 only (checked 2026-12-19). The
#           interactive hub reports data through FY2026 Q4, but offers no
#           static file for FY2024-FY2026; those need a manual export.
# Credentials: none. Live requests need H2A_ACQUIRE_OUTCOMES=1.
# Outputs: data/raw/outcomes/uscis_h2a_hub/*.csv, MANIFEST.csv;
#          data/intermediate/outcomes/uscis_h2a_employer_hub.parquet.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import io
    import sys

    import chardet
    import polars as pl

    from h2a.paths import INTERMEDIATE, RAW, ROOT

    sys.path.insert(0, str(ROOT / "explorations" / "outcomes"))
    import fetch_helpers

    return INTERMEDIATE, RAW, chardet, fetch_helpers, io, pl


@app.cell
def _(INTERMEDIATE, RAW, fetch_helpers):
    raw_dir = RAW / "outcomes" / "uscis_h2a_hub"
    out_dir = INTERMEDIATE / "outcomes"
    years = list(range(2015, 2024))
    targets = [
        (
            f"FY_{year}_H-2A_Employer_Data.csv",
            (
                "https://www.uscis.gov/sites/default/files/document/data/"
                f"FY%20{year}%20H-2A%20Employer%20Data.csv"
            ),
        )
        for year in years
    ]
    fetch_helpers.print_plan("uscis_h2a_hub", targets, raw_dir)

    download_status = {}
    if fetch_helpers.acquire_enabled():
        _session = fetch_helpers.make_session()
        for _name, _url in targets:
            download_status[_name] = fetch_helpers.download(_session, _url, raw_dir, _name)
            print(f"  {download_status[_name]:<12} {_name}")
        _session.close()
    return download_status, out_dir, raw_dir, years


@app.cell
def _(chardet, download_status, io, out_dir, pl, raw_dir, years):
    column_aliases = {
        "employer_(petitioner)_name": "employer_name",
        "initial_approval_(workers)": "initial_approval",
        "initial_denial_(workers)": "initial_denial",
        "continuing_approval_(workers)": "continuing_approval",
        "continuing_denial_(workers)": "continuing_denial",
        "worksite_state": "work_site_state",
        "hourly_wage": "wage",
    }
    # The hub files have changed encoding and delimiter across years, so both
    # are detected per file. Every column is kept as text.
    _ = download_status
    _frames = []
    for _year in years:
        _path = raw_dir / f"FY_{_year}_H-2A_Employer_Data.csv"
        if not _path.exists():
            print(f"  missing, not parsed: {_path.name}")
            continue
        _bytes = _path.read_bytes()
        _encoding = chardet.detect(_bytes[:200_000])["encoding"] or "utf-8"
        _text = _bytes.decode(_encoding, errors="replace").lstrip("\ufeff")
        _first_line = _text.split("\n", 1)[0]
        _separator = "\t" if _first_line.count("\t") > _first_line.count(",") else ","
        _frame = pl.read_csv(
            io.StringIO(_text),
            separator=_separator,
            infer_schema_length=0,
            truncate_ragged_lines=True,
        )
        _frame = _frame.rename(
            {name: name.strip().lower().replace(" ", "_") for name in _frame.columns}
        )
        # FY2022 and FY2023 use longer headers for the same fields.
        _frame = _frame.rename(
            {old: new for old, new in column_aliases.items() if old in _frame.columns}
        ).with_columns(
            pl.lit(_year).cast(pl.Int32).alias("file_fiscal_year"),
            pl.lit(_path.name).alias("source_file"),
        )
        print(f"  {_path.name}: {_frame.height} rows, {_frame.width} columns, {_encoding}")
        _frames.append(_frame)
    if _frames:
        out_dir.mkdir(parents=True, exist_ok=True)
        pl.concat(_frames, how="diagonal").write_parquet(
            out_dir / "uscis_h2a_employer_hub.parquet"
        )
    return


if __name__ == "__main__":
    app.run()
