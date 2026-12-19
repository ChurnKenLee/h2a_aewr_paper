# Purpose: Extract job-order terms that the shared pipeline does not harmonize
# (hours by weekday, overtime, deductions, housing, meals, physical and
# screening requirements, NAICS code) from the raw FY2020-FY2026 H-2A
# disclosure workbooks. Exploratory; no network.
# Inputs (read only): data/raw/h2a/H-2A_Disclosure_Data_FY2020..FY2026_Q4.xlsx,
#         the same files code/a01_sources/02_01_h2a_match_locations.py reads.
# Outputs: data/intermediate/outcomes/job_order_terms.parquet, one row per
#          workbook row (key: fiscal_year, source_row), every source value kept
#          as text. case_number is unique within a fiscal year except where
#          case_row_count > 1 (four cases in FY2020, two in FY2021).
# 02_01 owns the harmonized disclosure records. A field moves into 02_01 only
# if an outcome built on it is kept; this script does not replace it.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import sys

    import polars as pl

    from h2a.paths import INTERMEDIATE, RAW, ROOT

    sys.path.insert(0, str(ROOT / "explorations" / "outcomes"))
    import fetch_helpers

    return INTERMEDIATE, RAW, fetch_helpers, pl


@app.cell
def _(INTERMEDIATE, RAW):
    raw_dir = RAW / "h2a"
    out_path = INTERMEDIATE / "outcomes" / "job_order_terms.parquet"
    disclosure_files = {
        2020: "H-2A_Disclosure_Data_FY2020.xlsx",
        2021: "H-2A_Disclosure_Data_FY2021.xlsx",
        2022: "H-2A_Disclosure_Data_FY2022_Q4.xlsx",
        2023: "H-2A_Disclosure_Data_FY2023_Q4.xlsx",
        2024: "H-2A_Disclosure_Data_FY2024_Q4.xlsx",
        2025: "H-2A_Disclosure_Data_FY2025_Q4.xlsx",
        2026: "H-2A_Disclosure_Data_FY2026_Q4.xlsx",
    }
    # Older names for the same field, mapped to the FY2026 name.
    column_aliases = {
        "meals_charge": "meals_charged",
        "hourly_work_schedule_start": "hourly_schedule_begin",
        "hourly_work_schedule_end": "hourly_schedule_end",
    }
    term_columns = [
        "case_number",
        "case_status",
        "received_date",
        "decision_date",
        "type_of_employer_application",
        "h2a_labor_contractor",
        "nature_of_temporary_need",
        "emergency_filing",
        "naics_code",
        "soc_code",
        "total_workers_needed",
        "total_workers_h2a_requested",
        "total_workers_h2a_certified",
        "employment_begin_date",
        "employment_end_date",
        "on_call_requirement",
        "anticipated_number_of_hours",
        "sunday_hours",
        "monday_hours",
        "tuesday_hours",
        "wednesday_hours",
        "thursday_hours",
        "friday_hours",
        "saturday_hours",
        "hourly_schedule_begin",
        "hourly_schedule_end",
        "wage_offer",
        "per",
        "piece_rate_offer",
        "piece_rate_unit",
        "piece_rate_additional_info",
        "overtime_pay",
        "790a_addendum_a_attached",
        "total_addendum_a_records",
        "frequency_of_pay",
        "other_frequency_of_pay",
        "deductions_from_pay",
        "education_level",
        "work_experience_months",
        "training_months",
        "certification_requirements",
        "driver_requirements",
        "criminal_background_check",
        "drug_screen",
        "lifting_requirements",
        "lifting_amount",
        "exposure_to_temperatures",
        "extensive_pushing_pulling",
        "extensive_sitting_walking",
        "frequent_stooping_bending_over",
        "repetitive_movements",
        "supervise_other_emp",
        "supervise_how_many",
        "using_agent_recruiter",
        "housing_transportation",
        "type_of_housing",
        "total_units",
        "total_occupancy",
        "housing_state",
        "housing_county",
        "addendum_b_housing_attached",
        "total_housing_records",
        "meals_provided",
        "meals_charged",
        "meal_reimbursement_minimum",
        "meal_reimbursement_maximum",
        "worksite_state",
        "worksite_county",
    ]
    return column_aliases, disclosure_files, out_path, raw_dir, term_columns


@app.cell
def _(column_aliases, disclosure_files, fetch_helpers, out_path, pl, raw_dir, term_columns):
    _frames = []
    for _year, _file in disclosure_files.items():
        _frame = fetch_helpers.read_xlsx_strings(raw_dir / _file)
        _frame = _frame.rename(
            {old: new for old, new in column_aliases.items() if old in _frame.columns}
        )
        _present = [name for name in term_columns if name in _frame.columns]
        _absent = [name for name in term_columns if name not in _frame.columns]
        _frame = _frame.select(
            pl.lit(_year).cast(pl.Int32).alias("fiscal_year"),
            *_present,
            pl.lit(_file).alias("source_file"),
        )
        if _frame.get_column("case_number").null_count() > 0:
            raise ValueError(f"{_file}: missing case numbers")
        # The FY2020 and FY2021 workbooks list a few case numbers twice with
        # different dates or status. Both rows are kept and flagged; nothing
        # is dropped here.
        _frame = _frame.with_row_index("source_row").with_columns(
            pl.len().over("case_number").cast(pl.Int32).alias("case_row_count")
        )
        _repeated = _frame.filter(pl.col("case_row_count") > 1).height
        print(
            f"  {_file}: {_frame.height} rows; rows in repeated case numbers: {_repeated}; "
            f"fields absent this year: {len(_absent)}"
        )
        if _absent:
            print(f"      {', '.join(_absent)}")
        _frames.append(_frame)

    job_order_terms = pl.concat(_frames, how="diagonal")
    if job_order_terms.select("fiscal_year", "source_row").is_duplicated().any():
        raise ValueError("fiscal_year and source_row do not identify rows")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    job_order_terms.write_parquet(out_path)
    print(f"wrote {out_path.name}: {job_order_terms.height} rows, {job_order_terms.width} columns")
    return


if __name__ == "__main__":
    app.run()
