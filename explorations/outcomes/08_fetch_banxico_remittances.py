# Purpose: Pull Banco de Mexico's quarterly remittance inflows by sending US
# state (SIE table CE168, 54 series). Exploratory.
# Provider: Banco de Mexico, Sistema de Informacion Economica (SIE).
#   Table page (no token): https://www.banxico.org.mx/SieInternet/
#     consultarDirectorioInternetAction.do?sector=1&accion=consultarCuadro&idCuadro=CE168&locale=es
#   API (token): https://www.banxico.org.mx/SieAPIRest/service/v1/series/{ids}/datos
# Credentials: BANXICO_SIE_API_KEY in .env (the 64-character SIE token, sent
#              as the Bmx-Token header). Live requests need
#              H2A_ACQUIRE_OUTCOMES=1.
# Requests: 1 GET for the table page (lists the series IDs), then the API
#           accepts at most 20 series per request: 3 GETs.
# Outputs: data/raw/outcomes/banxico_remittances/ce168_page.html,
#          ce168_series_*.json, MANIFEST.csv;
#          data/intermediate/outcomes/banxico_remittances_by_us_state.parquet
#          keyed by series_id and date. Series titles are kept as published;
#          mapping titles to state FIPS is left to the experiment that uses them.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    import os
    import re
    import sys

    import polars as pl

    from h2a.paths import INTERMEDIATE, RAW, ROOT

    sys.path.insert(0, str(ROOT / "explorations" / "outcomes"))
    import fetch_helpers

    return INTERMEDIATE, RAW, fetch_helpers, json, os, pl, re


@app.cell
def _(INTERMEDIATE, RAW, os):
    raw_dir = RAW / "outcomes" / "banxico_remittances"
    out_path = INTERMEDIATE / "outcomes" / "banxico_remittances_by_us_state.parquet"
    token = os.getenv("BANXICO_SIE_API_KEY", "").strip()
    page_url = (
        "https://www.banxico.org.mx/SieInternet/consultarDirectorioInternetAction.do"
        "?sector=1&accion=consultarCuadro&idCuadro=CE168&locale=es"
    )
    api_base = "https://www.banxico.org.mx/SieAPIRest/service/v1/series/"
    batch_size = 20
    return api_base, batch_size, out_path, page_url, raw_dir, token


@app.cell
def _(api_base, batch_size, fetch_helpers, json, page_url, raw_dir, re, token):
    _page_path = raw_dir / "ce168_page.html"
    print(f"[banxico_remittances] destination: {raw_dir}")
    print("[banxico_remittances] 1 GET for the table page, then 3 API GETs; files are kept")

    fetch_notes = []
    if not fetch_helpers.acquire_enabled():
        print("[banxico_remittances] dry plan only. Set H2A_ACQUIRE_OUTCOMES=1 to request.")
    else:
        _session = fetch_helpers.make_session()
        fetch_notes.append(
            "page: " + fetch_helpers.download(_session, page_url, raw_dir, "ce168_page.html")
        )
        if not token:
            print("[banxico_remittances] BANXICO_SIE_API_KEY is not set; series not requested.")
        elif _page_path.exists():
            _ids = sorted(set(re.findall(r"SE\d{5}", _page_path.read_text(encoding="latin-1"))))
            print(f"[banxico_remittances] series listed on the table page: {len(_ids)}")
            _fetched = {}
            for _start in range(0, len(_ids), batch_size):
                _batch = _ids[_start : _start + batch_size]
                _name = f"ce168_series_{_start // batch_size + 1}.json"
                if (raw_dir / _name).exists():
                    continue
                _url = api_base + ",".join(_batch) + "/datos"
                _response = _session.get(_url, headers={"Bmx-Token": token}, timeout=120)
                if _response.status_code != 200:
                    fetch_notes.append(f"{_name}: HTTP {_response.status_code}")
                    continue
                (raw_dir / _name).write_text(json.dumps(_response.json()), encoding="utf-8")
                _fetched[_name] = _url
                fetch_notes.append(f"{_name}: {len(_batch)} series")
            fetch_helpers.record_files(raw_dir, _fetched)
        _session.close()
        for _note in fetch_notes:
            print(f"  {_note}")
    return (fetch_notes,)


@app.cell
def _(fetch_notes, json, out_path, pl, raw_dir):
    _ = fetch_notes
    _rows = []
    for _path in sorted(raw_dir.glob("ce168_series_*.json")):
        _payload = json.loads(_path.read_text(encoding="utf-8"))
        for _series in _payload.get("bmx", {}).get("series", []):
            for _point in _series.get("datos", []) or []:
                _rows.append(
                    {
                        "series_id": _series.get("idSerie"),
                        "series_title": _series.get("titulo"),
                        "date_text": _point.get("fecha"),
                        "value_text": _point.get("dato"),
                        "source_file": _path.name,
                    }
                )
    if _rows:
        remittances = pl.DataFrame(_rows).with_columns(
            pl.col("date_text").str.to_date("%d/%m/%Y", strict=False).alias("date"),
            # "N/E" marks a value that is not available.
            pl.col("value_text")
            .str.replace_all(",", "")
            .cast(pl.Float64, strict=False)
            .alias("value"),
        )
        if remittances.select("series_id", "date_text").is_duplicated().any():
            raise ValueError("series_id and date do not identify rows")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        remittances.write_parquet(out_path)
        print(f"wrote {out_path.name}: {remittances.height} rows")
    else:
        print("[banxico_remittances] no series files on disk; nothing parsed")
    return


if __name__ == "__main__":
    app.run()
