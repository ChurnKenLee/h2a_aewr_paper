# Purpose: Write inventory.md for the outcome-data folder: every raw download
# with its manifest, and every parsed table with rows, columns, declared key
# uniqueness, coverage and SHA-256. Exploratory; no network.
# Inputs: data/raw/outcomes/*/MANIFEST.csv, data/intermediate/outcomes/*.parquet.
# Outputs: explorations/outcomes/inventory.md.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import sys
    from datetime import UTC, datetime

    import polars as pl

    from h2a.paths import INTERMEDIATE, RAW, ROOT

    sys.path.insert(0, str(ROOT / "explorations" / "outcomes"))
    import fetch_helpers

    return INTERMEDIATE, RAW, ROOT, UTC, datetime, fetch_helpers, pl


@app.cell
def _():
    # table -> (key columns, coverage column, geographic columns to check)
    declared = {
        "oflc_addendum_a.parquet": (None, "fiscal_year", []),
        "oflc_addendum_b_housing.parquet": (None, "fiscal_year", []),
        "job_order_terms.parquet": (["fiscal_year", "source_row"], "fiscal_year", []),
        "two_tier_case.parquet": (["fiscal_year", "case_number"], "fiscal_year", []),
        "uscis_h2a_employer_hub.parquet": (None, "file_fiscal_year", []),
        "rma_sob_cov_2025_2026.parquet": (None, "commodity_year", []),
        "rma_sob_tpu_2025_2026.parquet": (None, "commodity_year", []),
        "fsa_crop_acreage_county.parquet": (None, "crop_year", ["county_fips", "state_fips"]),
        "qwi_crop_industries_county_quarter.parquet": (
            ["county_fips", "year", "qtr", "industry_code", "slice_type", "slice_value"],
            "year",
            ["county_fips", "state_fips"],
        ),
        "quickstats_2026_pull.parquet": (None, "year", []),
        "banxico_remittances_by_us_state.parquet": (["series_id", "date_text"], "date", []),
    }
    return (declared,)


@app.cell
def _(INTERMEDIATE, RAW, ROOT, UTC, datetime, declared, fetch_helpers, pl):
    from h2a.geography import assert_geo_columns

    _lines = [
        "# Outcome data inventory",
        "",
        f"Generated {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} by `99_inventory.py`.",
        "",
        "## Raw downloads (`data/raw/outcomes/`)",
        "",
        "| Source folder | Files in manifest | Bytes | Earliest retrieval | Latest retrieval |",
        "| --- | --- | --- | --- | --- |",
    ]
    _raw_root = RAW / "outcomes"
    for _folder in sorted(path for path in _raw_root.iterdir() if path.is_dir()):
        _rows = fetch_helpers.read_manifest(_folder)
        if not _rows:
            _lines.append(f"| `{_folder.name}` | 0 | 0 | | |")
            continue
        _missing = [name for name in _rows if not (_folder / name).exists()]
        if _missing:
            raise ValueError(f"{_folder.name}: manifest lists files not on disk: {_missing[:3]}")
        _bytes = sum(int(row["bytes"]) for row in _rows.values())
        _stamps = sorted(row["retrieved_utc"] for row in _rows.values())
        _lines.append(
            f"| `{_folder.name}` | {len(_rows)} | {_bytes:,} | {_stamps[0]} | {_stamps[-1]} |"
        )

    _lines += [
        "",
        "## Parsed tables (`data/intermediate/outcomes/`)",
        "",
        "| Table | Rows | Columns | Key | Key unique | Coverage | Geographic check | SHA-256 (first 12) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    _out_root = INTERMEDIATE / "outcomes"
    _problems = []
    for _name, (_key, _coverage, _geo) in declared.items():
        _path = _out_root / _name
        if not _path.exists():
            _lines.append(f"| `{_name}` | not built | | | | | | |")
            continue
        _frame = pl.read_parquet(_path)
        if _frame.height == 0:
            _problems.append(f"{_name} is empty")
        if _key is None:
            _key_text, _unique_text = "none declared", "n/a"
        else:
            _key_text = ", ".join(_key)
            _nulls = sum(_frame.get_column(column).null_count() for column in _key)
            _unique = not _frame.select(_key).is_duplicated().any() and _nulls == 0
            _unique_text = "yes" if _unique else "NO"
            if not _unique:
                _problems.append(f"{_name}: key is not unique or has nulls")
        if _coverage in _frame.columns:
            _values = _frame.get_column(_coverage).drop_nulls()
            _coverage_text = f"{_coverage} {_values.min()} to {_values.max()}"
        else:
            _coverage_text = f"{_coverage} absent"
        if _geo:
            assert_geo_columns(_frame, _geo)
            _geo_text = "passed: " + ", ".join(_geo)
        else:
            _geo_text = "no canonical geography"
        _lines.append(
            f"| `{_name}` | {_frame.height:,} | {_frame.width} | {_key_text} | {_unique_text} | "
            f"{_coverage_text} | {_geo_text} | `{fetch_helpers.sha256_file(_path)[:12]}` |"
        )

    _lines += ["", "## Problems", ""]
    _lines += [f"- {problem}" for problem in _problems] or ["None found by these checks."]
    (ROOT / "explorations" / "outcomes" / "inventory.md").write_text("\n".join(_lines) + "\n")
    print("\n".join(_lines))
    return


if __name__ == "__main__":
    app.run()
