# Purpose: Write CLAIMS.md, a one-page table of what the 2025 episode evidence
# supports, with every number read from the output file named beside it. No
# number is typed in: a selector that does not return exactly one row stops
# the script. No estimation and no network.
# Inputs (read only): outputs/tables/policy_2025/*.csv,
#   outputs/tables/ag_wages/qwi_demographics_estimates.csv,
#   data/processed/food_prices/full_pass_through_bound.json,
#   data/processed/food_prices/treated_share_state_k.parquet,
#   the ledgers and summaries in explorations/outcomes/.
# Outputs: explorations/outcomes/CLAIMS.md.
# The table is a working aid for drafting. It is not manuscript text.

import marimo

__generated_with = "0.23.14"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    from datetime import UTC, datetime

    import polars as pl

    from h2a.paths import PROCESSED, ROOT, TABLES

    return PROCESSED, ROOT, TABLES, UTC, datetime, json, pl


@app.cell
def _(PROCESSED, ROOT, TABLES, json, pl):
    explore = ROOT / "explorations" / "outcomes"

    def read(path):
        return pl.read_csv(path, infer_schema_length=20000, null_values=["NA"])

    def one(frame, **where):
        """The single row matching every filter; anything else is an error."""
        rows = frame
        for column, value in where.items():
            rows = rows.filter(pl.col(column) == value)
        if rows.height != 1:
            raise ValueError(f"expected one row for {where}, found {rows.height}")
        return rows.row(0, named=True)

    wage = read(TABLES / "policy_2025" / "wage_estimates.csv")
    notch = read(TABLES / "policy_2025" / "skill_notch_estimates.csv")
    histogram = read(TABLES / "policy_2025" / "skill_notch_exp_histogram.csv")
    transitions = read(TABLES / "policy_2025" / "skill_notch_transitions.csv")
    quantity = read(TABLES / "policy_2025" / "quantity_estimates.csv")
    qwi_retained = read(TABLES / "ag_wages" / "qwi_demographics_estimates.csv")
    terms = read(explore / "ledger_job_order_terms.csv")
    tier_summary = read(explore / "two_tier_summary.csv")
    tier_checks = read(explore / "two_tier_checks.csv")
    position = read(explore / "main_wage_position.csv")
    piece = read(explore / "piece_rate_change_shares.csv")
    verify = read(explore / "ledger_verify_wage_spillover.csv")
    bound = json.loads((PROCESSED / "food_prices" / "full_pass_through_bound.json").read_text())
    treated = pl.read_parquet(PROCESSED / "food_prices" / "treated_share_state_k.parquet")
    return (
        bound,
        explore,
        histogram,
        notch,
        one,
        piece,
        position,
        quantity,
        qwi_retained,
        terms,
        tier_checks,
        tier_summary,
        transitions,
        treated,
        verify,
        wage,
    )


@app.cell
def _(
    UTC,
    bound,
    datetime,
    explore,
    histogram,
    notch,
    one,
    piece,
    pl,
    position,
    quantity,
    qwi_retained,
    terms,
    tier_checks,
    tier_summary,
    transitions,
    treated,
    verify,
    wage,
):
    def interval(row, low="low", high="high", digits=3):
        return f"{row['estimate']:.{digits}f} [{row[low]:.{digits}f}, {row[high]:.{digits}f}]"

    def pct(value, digits=1):
        return f"{100 * value:.{digits}f}%"

    W = "outputs/tables/policy_2025/wage_estimates.csv"
    N = "outputs/tables/policy_2025/skill_notch_estimates.csv"
    Q = "outputs/tables/policy_2025/quantity_estimates.csv"
    T = "explorations/outcomes/ledger_job_order_terms.csv"
    V = "explorations/outcomes/ledger_verify_wage_spillover.csv"
    rows = []  # (section, claim, value, source)

    # ---- Wages -----------------------------------------------------------------
    def wage_row(spec, tau, term="dose"):
        return one(wage, specification=spec, tau=tau, tier="R7", weights="h0", term=term)

    _r = wage_row("occupation_dw", 2026)
    rows.append(("Offered wages", "Offered wage, dollars per statutory dollar, FY2025 to FY2026",
        f"{interval(_r)}; {_r['n']} cells, {_r['states']} states", f"{W}: occupation_dw, tau 2026, R7, h0"))
    _a, _b = wage_row("occupation_dw", 2025), wage_row("occupation_dw", 2024)
    rows.append(("Offered wages", "Same estimate in the two placebo years",
        f"{interval(_a)} and {interval(_b)}", f"{W}: occupation_dw, tau 2025 and 2024, R7, h0"))
    _a = one(notch, specification="P1_clean_no_mw_exp1_le2_on_sk1", weights="h0")
    _b = one(notch, specification="P4_clean_no_mw_exp1_ge3_on_sk2", weights="h0")
    rows.append(("Offered wages", "Per dollar of the tier the order used: Skill I, then Skill II",
        f"{interval(_a, 'ci95_low_jk', 'ci95_high_jk')} and {interval(_b, 'ci95_low_jk', 'ci95_high_jk')}",
        f"{N}: P1_clean_no_mw_exp1_le2_on_sk1 and P4_clean_no_mw_exp1_ge3_on_sk2, h0"))
    _r = wage_row("filer_state_fixed_composition", 2026)
    rows.append(("Offered wages", "Same filer and state with the occupation mix held fixed",
        interval(_r), f"{W}: filer_state_fixed_composition, tau 2026, R7, h0"))
    _a, _b = wage_row("selection_stay", 2026), wage_row("selection_any_cert", 2026)
    rows.append(("Offered wages", "Staying in the program, and having any certification, per statutory dollar",
        f"{interval(_a, digits=4)} and {interval(_b, digits=4)}", f"{W}: selection_stay and selection_any_cert, tau 2026, R7, h0"))

    # ---- Pay per position ------------------------------------------------------
    def term_row(outcome, tau=2026, weights="h0", term="dose"):
        return one(terms, outcome=outcome, tau=tau, weights=weights, term=term)

    for _label, _name in [
        ("Log offered wage per statutory dollar", "ln_wage"),
        ("Log weekly hours per statutory dollar", "ln_hours_week"),
        ("Log contract weeks per statutory dollar", "ln_weeks"),
        ("Log offered pay per position (wage x weekly hours x weeks) per statutory dollar", "ln_pay_position"),
    ]:
        rows.append(("Offered pay per position", _label, interval(term_row(_name), digits=4), f"{T}: {_name}, tau 2026, h0"))
    rows.append(("Offered pay per position", "Log offered pay per position in the placebo year",
        interval(term_row("ln_pay_position", 2025), digits=4), f"{T}: ln_pay_position, tau 2025, h0"))

    # ---- Margins employers used ---------------------------------------------------
    _a = one(histogram, fiscal_year=2025, m_bin="2_mo")
    _b = one(histogram, fiscal_year=2026, m_bin="2_mo")
    rows.append(("Margins employers used", "Orders requiring two months of experience, FY2025 then FY2026",
        f"{pct(_a['share'], 2)} then {pct(_b['share'], 2)}", "outputs/tables/policy_2025/skill_notch_exp_histogram.csv: m_bin 2_mo"))
    _a = one(transitions, contractor=0, contrast="fy2025_2026")
    _b = one(transitions, contractor=0, contrast="placebo_fy2024_2025")
    rows.append(("Margins employers used", "Direct employers' three-month orders that dropped to two months or fewer, episode then placebo",
        f"{pct(_a['drop_to_le2'])} then {pct(_b['drop_to_le2'])}", "outputs/tables/policy_2025/skill_notch_transitions.csv: contractor 0"))
    _pre = [one(tier_summary, group="fiscal year", fiscal_year=year)["share_cases_two_tier"] for year in (2023, 2024, 2025)]
    _post = one(tier_summary, group="FY2026 by receipt", receipt="received on or after 2025-10-02")
    rows.append(("Margins employers used", "Orders with a labeled H-2A wage below the main-form wage: FY2023 to FY2025, then post-rule orders",
        f"{', '.join(pct(v) for v in _pre)}; then {pct(_post['share_cases_two_tier'])} of orders and {pct(_post['share_workers_two_tier'])} of workers",
        "explorations/outcomes/two_tier_summary.csv"))
    rows.append(("Margins employers used", "Median gap on those orders, and the median statutory gap in their states",
        f"${_post['median_gap']:.2f} and ${_post['median_statutory_gap_skill1']:.2f}", "explorations/outcomes/two_tier_summary.csv: FY2026 by receipt"))
    _a = one(tier_checks, metric="share_workers_two_tier_line_or_text")
    _b = one(tier_checks, metric="share_labeled_lines_at_published_h2a_rate")
    rows.append(("Margins employers used", "Workers on orders with a labeled line or a text mention; labeled lines equal to a published H-2A rate",
        f"{pct(_a['value'])}; {pct(_b['value'])}", "explorations/outcomes/two_tier_checks.csv"))
    _a, _b = term_row("wage"), term_row("wage_h2a")
    if _a["mean_change"] >= 0 or _b["mean_change"] >= 0:
        raise ValueError("expected both mean wage changes to be negative")
    rows.append(("Margins employers used", "Mean change in the main-form wage and in the H-2A wage net of the labeled shortfall",
        f"-${abs(_a['mean_change']):.2f} and -${abs(_b['mean_change']):.2f}", f"{T}: wage and wage_h2a, tau 2026, h0, mean_change"))
    _shares = [one(piece, tau=tau, kind="per_unit") for tau in (2024, 2025, 2026)]
    rows.append(("Margins employers used", "Per-unit piece rates cut, same filer, state and crop label: 2024, 2025, 2026; unchanged in 2026",
        f"{', '.join(pct(r['share_cut']) for r in _shares)}; {pct(_shares[2]['share_unchanged'])} unchanged ({_shares[2]['cells']:,} cells in 2026)",
        "explorations/outcomes/piece_rate_change_shares.csv: kind per_unit"))

    # ---- Quantity ----------------------------------------------------------------
    def quantity_row(outcome, contrast="fy2025_2026", spec="B_primary"):
        return one(quantity, window="full_fy", contrast=contrast, specification=spec, outcome=outcome, estimator="PPML")

    for _label, _name in [("certified positions", "cert"), ("certified hours", "hours")]:
        _r = quantity_row(_name)
        _p = quantity_row(_name, "placebo_fy2024_2025", "placebo_fy2024_fy2025")
        rows.append(("H-2A quantity", f"Elasticity of {_label} to the statutory rate, county PPML; placebo year after the semicolon",
            (
                f"{_r['elasticity']:.2f} [{_r['elasticity_low_jk']:.2f}, {_r['elasticity_high_jk']:.2f}]; "
                f"{_p['elasticity']:.2f} [{_p['elasticity_low_jk']:.2f}, {_p['elasticity_high_jk']:.2f}]"
            ),
            f"{Q}: full_fy, B_primary and placebo_fy2024_fy2025, {_name}, PPML"))

    # ---- Prices --------------------------------------------------------------------
    _farm, _retail = bound["aggregate_full_pass_through_pct"], bound["aggregate_full_pass_through_retail_pct"]
    B = "data/processed/food_prices/full_pass_through_bound.json"
    rows.append(("Prices", "Farm-gate price change under full pass-through: main measure, range of H-2A share measures, all hired labor repriced",
        f"{_farm['E_main']:.2f}%; {_farm['E_low']:.2f}% to {_farm['E_alt']:.2f}%; {_farm['E_cap']:.2f}%", f"{B}: aggregate_full_pass_through_pct"))
    rows.append(("Prices", "Retail price change under full pass-through, main measure",
        f"{_retail['E_main']:.2f}%", f"{B}: aggregate_full_pass_through_retail_pct"))
    rows.append(("Prices", "Annual wage savings to employers at the offered-wage pass-through, FY2025 payroll",
        f"${bound['annual_wage_savings_fy2025_usd'] / 1e6:,.0f} million", f"{B}: annual_wage_savings_fy2025_usd"))

    # ---- Domestic workers on the same orders -----------------------------------------
    _us = sum(one(position, main_wage_position=label)["worker_share"] for label in ("at US Skill I", "at US Skill II"))
    _h2a = sum(one(position, main_wage_position=label)["worker_share"] for label in ("at H-2A Skill I", "at H-2A Skill II"))
    _mw = one(position, main_wage_position="state minimum binds: US and H-2A Skill I equal")["worker_share"]
    rows.append(("Domestic workers on the same orders", "Post-rule field jobs by where the main-form wage sits: U.S. rates, H-2A rates, state minimum binding",
        f"{pct(_us)}, {pct(_h2a)}, {pct(_mw)} of workers", "explorations/outcomes/main_wage_position.csv"))

    # ---- Not supported -----------------------------------------------------------------
    _r = one(verify, part="A0_harness", specification="naics115_hispanic_EarnS")
    _pre = verify.filter((pl.col("part") == "A1_quarter_path") & (pl.col("specification") == "naics115_hispanic_EarnS") & (pl.col("window") != "2025Q4"))
    if _pre.height != 7:
        raise ValueError("expected seven pre-rule quarters")
    rows.append(("Not supported: spillover to non-citizens", "QWI crop-support Hispanic stable earnings, 2025Q4; range over the seven pre-rule quarters",
        f"{interval(_r, digits=4)}; {_pre['estimate'].min():.4f} to {_pre['estimate'].max():.4f}", f"{V}: A0_harness and A1_quarter_path"))
    _placebo = qwi_retained.filter(pl.col("specification").str.contains("naics115_hispanic_placebo_Q4_EarnS") & (pl.col("term") == "D"))
    if _placebo.height != 9:
        raise ValueError("expected nine placebo years")
    _w = one(qwi_retained, specification="naics115_hispanic_empw", window="qwi_2025Q4_EarnS", term="D")
    rows.append(("Not supported: spillover to non-citizens", "Same specification in nine placebo years (range, standard deviation); employment-weighted 2025Q4 estimate",
        f"{_placebo['estimate'].min():.4f} to {_placebo['estimate'].max():.4f}, SD {_placebo['estimate'].std():.4f}; {_w['estimate']:.4f} (p = {_w['p']:.2f})",
        "outputs/tables/ag_wages/qwi_demographics_estimates.csv: naics115_hispanic placebo_Q4_EarnS and empw"))
    _months = treated.group_by("year", "month").agg(pl.col("active_workers").sum(), pl.col("post_rule_workers").sum())
    _q4 = _months.filter((pl.col("year") == 2025) & (pl.col("month") >= 10))
    _q1 = _months.filter((pl.col("year") == 2026) & (pl.col("month") <= 3))
    rows.append(("Not supported: spillover to non-citizens", "H-2A worker-months on post-rule orders: 2025Q4, then 2026Q1",
        f"{pct(_q4['post_rule_workers'].sum() / _q4['active_workers'].sum(), 2)} then {pct(_q1['post_rule_workers'].sum() / _q1['active_workers'].sum())}",
        "data/processed/food_prices/treated_share_state_k.parquet"))
    _r = one(verify, part="B1_gap", term="ln_aewr:noncit")
    rows.append(("Not supported: spillover to non-citizens", "ACS 2011-2024, settled non-citizen minus citizen wage response to log AEWR",
        f"{interval(_r)} (p = {_r['p']:.2f}, {_r['clusters']} region clusters)", f"{V}: B1_gap, ln_aewr:noncit"))

    # ---- Write ---------------------------------------------------------------------------
    _lines = [
        "# What the 2025 episode evidence supports",
        "",
        f"Generated {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')} by `50_claims_table.py`. Every value is read from the file named beside it.",
        "Intervals are 95%, from the delete-one-state (or delete-one-region) jackknife of the source design.",
        "The dose is the change in the statutory rate in dollars and is negative, so a positive wage coefficient means wages fell with the cut.",
        "Rows from `explorations/outcomes/` are exploratory and post-inspection; rows from `outputs/` are retained designs.",
        "This is a working aid for drafting, not manuscript text.",
    ]
    _section = None
    for _sec, _claim, _value, _source in rows:
        if _sec != _section:
            _lines += ["", f"## {_sec}", "", "| Quantity | Value | Source |", "| --- | --- | --- |"]
            _section = _sec
        _lines.append(f"| {_claim} | {_value} | `{_source}` |")
    _lines += [
        "",
        "## Limits",
        "",
        "- One season, under a rule that was challenged in court throughout and held unlawful in August 2026.",
        "- No design identifies an average AEWR effect for 2008-2024.",
        "- The two-tier shares are lower bounds: they count only orders that say so in a labeled line or in text.",
        "- Piece-rate cells are matched on free-text labels; a change of unit under an unchanged label would read as a rate change.",
    ]
    (explore / "CLAIMS.md").write_text("\n".join(_lines) + "\n")
    print("\n".join(_lines))
    return


if __name__ == "__main__":
    app.run()
