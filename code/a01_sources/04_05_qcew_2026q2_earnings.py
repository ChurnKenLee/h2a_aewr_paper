# Purpose: Acquire/cache the BLS QCEW 2026Q2 singlefile in canonical
# data/raw/qcew_episode_2025_2026/ and extract private county-quarter
# agricultural earnings for 2014-2026Q2.
# Inputs: data/raw/qcew/2014..2024_qtrly_singlefile.zip,
#         data/raw/qcew_episode_2025_2026/{2025,2026}_qtrly_singlefile.zip.
# Outputs: data/intermediate/qcew_county_ag_quarterly_earnings_2026q2.parquet.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import csv
    import hashlib
    import importlib.util
    import json
    import os
    import zipfile
    from datetime import UTC, datetime
    from pathlib import Path

    import marimo as mo
    import pandas as pd
    import polars as pl
    import requests

    from h2a.geography import assert_geo_columns
    from h2a.paths import INTERMEDIATE, RAW, ROOT

    return (
        INTERMEDIATE,
        Path,
        RAW,
        ROOT,
        UTC,
        assert_geo_columns,
        csv,
        datetime,
        hashlib,
        importlib,
        json,
        mo,
        os,
        pd,
        pl,
        requests,
        zipfile,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Acquire the BLS QCEW `2026_qtrly_singlefile.zip` (2026 Q2 release, published
    December 2, 2026) into canonical `data/raw/qcew_episode_2025_2026/`
    (superseding the earlier November 14, 2026 Q1-only archive). Extract private
    county-quarter earnings for NAICS `111`, `112`, `115`, `1151`, `115115`, and
    all-private (`10`) across 2014--2026Q2 using the canonical 2010-vintage
    county normalizer.
    """)


@app.cell
def _(ROOT, importlib):
    owner_spec = importlib.util.spec_from_file_location(
        "qcew_owner", ROOT / "code/a01_sources/04_02_qcew_quarterly_employment.py"
    )
    owner = importlib.util.module_from_spec(owner_spec)
    owner_spec.loader.exec_module(owner)
    return (owner,)


@app.cell
def _(RAW, UTC, csv, datetime, hashlib, json, os, requests):
    q2_dir = RAW / "qcew_episode_2025_2026"
    q2_dir.mkdir(parents=True, exist_ok=True)
    q2_zip = q2_dir / "2026_qtrly_singlefile.zip"
    q2_url = "https://data.bls.gov/cew/data/files/2026/csv/2026_qtrly_singlefile.zip"
    release_meta_path = q2_dir / "release_metadata_2026q2.json"
    manifest_path = q2_dir / "MANIFEST.csv"

    acquire_flag = os.getenv("H2A_ACQUIRE_QCEW_2026Q2", "0") == "1"
    if not q2_zip.exists() or acquire_flag:
        if not q2_zip.exists() and not acquire_flag:
            raise RuntimeError(
                f"Missing {q2_zip}. Set H2A_ACQUIRE_QCEW_2026Q2=1 to download "
                "the published BLS 2026 Q2 quarterly singlefile."
            )
        headers = {"User-Agent": "H2A-Paper-QCEW-2026Q2/1.0"}
        tmp_zip = q2_dir / ".2026_qtrly_singlefile.zip.tmp"
        with requests.get(q2_url, headers=headers, stream=True, timeout=180) as _resp:
            _resp.raise_for_status()
            last_modified = _resp.headers.get("Last-Modified", "")
            with tmp_zip.open("wb") as _fout:
                for _dl_chunk in _resp.iter_content(chunk_size=1024 * 1024):
                    if _dl_chunk:
                        _fout.write(_dl_chunk)
        tmp_zip.replace(q2_zip)
        retrieved_utc = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        with q2_zip.open("rb") as fobj:
            sha256 = hashlib.file_digest(fobj, "sha256").hexdigest()
        size_bytes = q2_zip.stat().st_size

        existing_rows = []
        if manifest_path.exists():
            with manifest_path.open("r", newline="", encoding="utf-8") as mf_in:
                reader = csv.reader(mf_in)
                _hdr = next(reader, None)
                existing_rows = [row for row in reader if row and row[0] != q2_zip.name]
        with manifest_path.open("w", newline="", encoding="utf-8") as mf:
            writer = csv.writer(mf)
            writer.writerow(
                ["file", "url", "bytes", "sha256", "last_modified", "retrieved_utc"]
            )
            for row in existing_rows:
                writer.writerow(row)
            writer.writerow(
                [q2_zip.name, q2_url, size_bytes, sha256, last_modified, retrieved_utc]
            )
        release_meta = {
            "status": "published",
            "published_quarters": ["2024Q4", "2025Q1", "2025Q2", "2025Q4", "2026Q1", "2026Q2"],
            "bls_release_date": "2026-12-02",
            "source_url": "https://www.bls.gov/news.release/pdf/cewqtr.pdf",
            "archive_url": q2_url,
            "archive_last_modified": last_modified,
            "archive_bytes": size_bytes,
            "archive_sha256": sha256,
            "checked_at": retrieved_utc,
            "note": (
                "Post-inspection update/second look following the authorized "
                "November 14, 2026 interim 2025Q4-2026Q1 window."
            ),
        }
        release_meta_path.write_text(
            json.dumps(release_meta, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"Downloaded {q2_zip.name}: {size_bytes:,} bytes, "
            f"Last-Modified={last_modified}, sha256={sha256[:16]}...",
            flush=True,
        )
    else:
        print(f"Using cached {q2_zip}", flush=True)
    return (q2_zip,)


@app.cell
def _(INTERMEDIATE, RAW, assert_geo_columns, owner, pd, pl, q2_zip, zipfile):
    def aggregate_earnings(frame: pl.DataFrame) -> pl.DataFrame:
        keys = ["county_fips", "year", "qtr", "industry_code"]
        selected = (
            frame.filter(
                pl.col("own_code") == "5",
                (
                    (pl.col("industry_code").is_in(["111", "112", "115"]))
                    & (pl.col("agglvl_code") == "75")
                )
                | ((pl.col("industry_code") == "1151") & (pl.col("agglvl_code") == "76"))
                | (
                    (pl.col("industry_code") == "115115")
                    & (pl.col("agglvl_code") == "78")
                )
                | ((pl.col("industry_code") == "10") & (pl.col("agglvl_code") == "71")),
                pl.col("area_fips").str.contains(r"^[0-9]{5}$"),
                ~pl.col("area_fips").str.ends_with("000"),
                ~pl.col("area_fips").str.ends_with("999"),
                ~pl.col("area_fips").is_in(owner.NONALLOCATABLE_AREA_FIPS),
            )
            .with_columns(
                pl.col("area_fips")
                .map_elements(owner._canonical_county, return_dtype=pl.String)
                .alias("county_fips"),
                pl.col("year", "qtr").cast(pl.Int32),
                pl.col(
                    "month1_emplvl",
                    "month2_emplvl",
                    "month3_emplvl",
                    "total_qtrly_wages",
                    "avg_wkly_wage",
                ).cast(pl.Float64, strict=False),
            )
            .filter(pl.col("county_fips").is_not_null())
        )
        selected = selected.with_columns(
            (pl.col("area_fips") != pl.col("county_fips"))
            .cast(pl.Int8)
            .alias("priority"),
            (
                (
                    pl.col("month1_emplvl")
                    + pl.col("month2_emplvl")
                    + pl.col("month3_emplvl")
                )
                / 3.0
            ).alias("emp"),
        ).filter(pl.col("priority") == pl.col("priority").min().over(keys))
        if selected.select("area_fips", "year", "qtr", "industry_code").is_duplicated().any():
            raise ValueError("Duplicate source county-quarter-industry in QCEW")
        selected = selected.with_columns(
            (
                (pl.col("disclosure_code") == "")
                & pl.col("emp").is_finite()
                & pl.col("avg_wkly_wage").is_finite()
            )
            .fill_null(False)
            .alias("disclosed"),
            (pl.col("avg_wkly_wage") * pl.col("emp")).alias("wage_numerator"),
        )
        result = (
            selected.group_by(keys)
            .agg(
                pl.col("disclosed").all(),
                pl.col("emp").sum(),
                pl.col("total_qtrly_wages").sum(),
                pl.col("wage_numerator").sum(),
                pl.len().alias("components"),
            )
            .with_columns(
                pl.when(pl.col("disclosed") & (pl.col("emp") > 0))
                .then(pl.col("wage_numerator") / pl.col("emp"))
                .otherwise(None)
                .alias("avg_wkly_wage"),
                pl.when(pl.col("disclosed") & (pl.col("emp") > 0))
                .then(pl.col("total_qtrly_wages") / pl.col("emp") / 13.0)
                .otherwise(None)
                .alias("weekly_wage_from_totals"),
            )
            .drop("wage_numerator")
            .sort(keys)
        )
        assert_geo_columns(result, ["county_fips"])
        if result.is_empty() or result.select(keys).is_duplicated().any():
            raise ValueError("Empty or duplicate QCEW output keys")
        return result

    columns = [
        "area_fips",
        "own_code",
        "industry_code",
        "agglvl_code",
        "year",
        "qtr",
        "disclosure_code",
        "month1_emplvl",
        "month2_emplvl",
        "month3_emplvl",
        "total_qtrly_wages",
        "avg_wkly_wage",
    ]
    archives = (
        [RAW / "qcew" / f"{yr}_qtrly_singlefile.zip" for yr in range(2014, 2025)]
        + [RAW / "qcew_episode_2025_2026" / "2025_qtrly_singlefile.zip"]
        + [q2_zip]
    )
    tables = []
    for archive in archives:
        parts = []
        with zipfile.ZipFile(archive) as bundle:
            members = [name for name in bundle.namelist() if name.endswith("singlefile.csv")]
            if len(members) != 1:
                raise ValueError(f"Expected one singlefile CSV in {archive}")
            with bundle.open(members[0]) as stream:
                for chunk in pd.read_csv(
                    stream,
                    usecols=columns,
                    dtype=str,
                    keep_default_na=False,
                    chunksize=500_000,
                ):
                    keep = (chunk["own_code"] == "5") & (
                        (
                            chunk["industry_code"].isin(["111", "112", "115"])
                            & (chunk["agglvl_code"] == "75")
                        )
                        | (
                            (chunk["industry_code"] == "1151")
                            & (chunk["agglvl_code"] == "76")
                        )
                        | (
                            (chunk["industry_code"] == "115115")
                            & (chunk["agglvl_code"] == "78")
                        )
                        | (
                            (chunk["industry_code"] == "10")
                            & (chunk["agglvl_code"] == "71")
                        )
                    )
                    if keep.any():
                        parts.append(pl.from_pandas(chunk.loc[keep]))
        tbl = aggregate_earnings(pl.concat(parts))
        tables.append(tbl)
        print(f"  {archive.name}: {tbl.height:,} county-quarter-industry rows", flush=True)

    full_earnings = pl.concat(tables).sort("industry_code", "county_fips", "year", "qtr")
    required_quarters = {(2024, 4), (2025, 1), (2025, 2), (2025, 4), (2026, 1), (2026, 2)}
    for ind in ("111", "112", "115", "10"):
        have = set(
            full_earnings.filter(pl.col("industry_code") == ind)
            .select("year", "qtr")
            .unique()
            .iter_rows()
        )
        if not required_quarters.issubset(have):
            raise ValueError(
                f"Missing required 2024Q4-2026Q2 quarter(s) for NAICS {ind}: "
                f"{sorted(required_quarters - have)}"
            )

    out_path = INTERMEDIATE / "qcew_county_ag_quarterly_earnings_2026q2.parquet"
    tmp_out = out_path.with_name(f".{out_path.name}.tmp")
    full_earnings.write_parquet(tmp_out, compression="zstd")
    tmp_out.replace(out_path)
    print(f"Wrote {full_earnings.height:,} rows to {out_path}", flush=True)


if __name__ == "__main__":
    app.run()
