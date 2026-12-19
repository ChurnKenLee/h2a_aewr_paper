# Purpose: Download the RMA Summary of Business state-county-crop archives for
# crop years 2025 and 2026 (insured acres by county and crop). Exploratory.
# Provider: USDA Risk Management Agency,
#   https://pubfs-rma.fpac.usda.gov/pub/Web_Data_Files/Summary_of_Business/state_county_crop/
# Credentials: none. Live requests need H2A_ACQUIRE_OUTCOMES=1.
# Inputs: record layouts already on disk in
#         data/raw/risk_management_agency/summary_of_business/ (read only).
# Outputs: data/raw/outcomes/rma_sob/*.zip, MANIFEST.csv;
#          data/intermediate/outcomes/rma_sob_cov_2025_2026.parquet,
#          data/intermediate/outcomes/rma_sob_tpu_2025_2026.parquet.
# The canonical RMA folder and its 2025 archive (downloaded 2026-02-03, before
# the 2025 crop year closed) are not touched.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import sys
    from zipfile import ZipFile

    import pdfplumber
    import polars as pl

    from h2a.paths import INTERMEDIATE, RAW, ROOT

    sys.path.insert(0, str(ROOT / "explorations" / "outcomes"))
    import fetch_helpers

    return INTERMEDIATE, RAW, ZipFile, fetch_helpers, pdfplumber, pl


@app.cell
def _(INTERMEDIATE, RAW, fetch_helpers):
    raw_dir = RAW / "outcomes" / "rma_sob"
    out_dir = INTERMEDIATE / "outcomes"
    layout_dir = RAW / "risk_management_agency" / "summary_of_business"
    base_url = (
        "https://pubfs-rma.fpac.usda.gov/pub/Web_Data_Files/"
        "Summary_of_Business/state_county_crop/"
    )
    crop_years = [2025, 2026]
    targets = [
        (f"{kind}_{year}.zip", f"{base_url}{kind}_{year}.zip")
        for kind in ("sobcov", "sobtpu")
        for year in crop_years
    ]
    fetch_helpers.print_plan("rma_sob", targets, raw_dir)

    download_status = {}
    if fetch_helpers.acquire_enabled():
        _session = fetch_helpers.make_session()
        for _name, _url in targets:
            download_status[_name] = fetch_helpers.download(_session, _url, raw_dir, _name)
            print(f"  {download_status[_name]:<12} {_name}")
        _session.close()
    return crop_years, download_status, layout_dir, out_dir, raw_dir


@app.cell
def _(ZipFile, crop_years, download_status, layout_dir, out_dir, pdfplumber, pl, raw_dir):
    # Column names come from the RMA layout PDFs, read the same way as
    # code/a01_sources/11_risk_management_agency_summary_of_business_binaries.py.
    # Every column is read as text: codes stay strings and nothing is coerced.
    def layout_column_names(pdf_path):
        names = []
        remove = str.maketrans("", "", "()/")
        replace = str.maketrans(" \n", "__", "")
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                for row in page.extract_table():
                    if any(char.isdigit() for char in row[0]):
                        names.append(row[1].lower().translate(remove).translate(replace))
        return names

    def read_archive(archive_path, names, eol_char):
        with ZipFile(archive_path) as archive:
            members = archive.namelist()
            if len(members) != 1:
                raise ValueError(f"{archive_path.name}: expected one member, found {members}")
            return pl.read_csv(
                archive.read(members[0]),
                has_header=False,
                separator="|",
                new_columns=names,
                schema_overrides={name: pl.String for name in names},
                eol_char=eol_char,
            )

    _ = download_status
    _layouts = {
        "sobcov": (
            layout_dir / "SOB_State_County_Crop_with_Coverage_Level_1989_Forward.pdf",
            "\n",
        ),
        "sobtpu": (layout_dir / "SOBTPU_External_All_Years.pdf", "\r"),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for _kind, (_pdf, _eol) in _layouts.items():
        _names = layout_column_names(_pdf)
        _frames = []
        for _year in crop_years:
            _archive = raw_dir / f"{_kind}_{_year}.zip"
            if not _archive.exists():
                print(f"  missing, not parsed: {_archive.name}")
                continue
            _frame = read_archive(_archive, _names, _eol).with_columns(
                pl.all().str.strip_chars(),
                pl.lit(_archive.name).alias("source_file"),
            )
            print(f"  {_archive.name}: {_frame.height} rows, {_frame.width} columns")
            _frames.append(_frame)
        if _frames:
            pl.concat(_frames).write_parquet(
                out_dir / f"rma_{_kind.replace('sob', 'sob_')}_2025_2026.parquet"
            )
    return


if __name__ == "__main__":
    app.run()
