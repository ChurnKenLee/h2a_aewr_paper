# What the pre-2025 data can tell us about H-2A

**Follow-up** — [Tests of these designs](VALIDATION.md) include the 2015
outage, repeated filers in 2021, USCIS approvals, price changes and matched
worker wages. The results there supersede the initial recommendations below.

Exploratory research note, December 27, 2026. All windows, outcomes and
comparisons below were chosen after inspecting some of the data or previous
results. [Replication and local inputs](README.md). No manuscript estimates
were changed.

**The most useful distinction is between the price of access and the
availability of workers.** A higher AEWR can raise costs on every existing
position even if there is no change in employment. It can also raise pay
directly for workers in corresponding employment. Dividing a price or wage
response by the change in certifications would attribute those direct
effects to additional workers. Even a strong first stage would leave that
problem. See the [2021 wage notice](https://www.govinfo.gov/content/pkg/FR-2021-02-23/html/2021-03752.htm).

| Question | Best use of the history | What would change the conclusion |
| --- | --- | --- |
| When do employers change offers or requests? | Separate news about the coming rate from the date it applies. The 2021 gap is particularly informative for offers. | A request response among employers who could still adjust, absent in the same calendar comparisons in other years |
| What does unreliable access cost? | Compare precommitted starts exposed to a processing interruption with earlier starts. Begin with delivery timing and short-run shipments. | Independent evidence that workers actually arrived late in the exposed crop or market |
| Who else benefits from a higher floor? | Separate directly covered workers, earnings of new hires, and pay for workers outside covered jobs. | A result that persists with verifiable worker coverage and stable sample composition |
| Do consumers pay more? | Follow a specific supply interruption from harvest to shipments, substitution across origins and market-wide prices. | A measurable supply loss and enough price precision to detect the implied cost or scarcity shock |

## What the earlier reviews established

I compared the November [Neon review in Git history](#prior-material),
its follow-up audits, the retained [border](../../outputs/reports/border_redesign.md)
and [employer](../../outputs/reports/employer_compliance.md) results, and
Fable's [price](../price_effects/FINDINGS.md) and local downstream work
(`explorations/downstream/FINDINGS.md`). Fable's separate acreage
screen was a scratch result. I did not reproduce it.

* Neon was right to separate paperwork from hiring. A contractor can split
  a job order at a bond threshold without changing crew size. A flat payroll
  total cannot rule out substitution, since pay, worker mix and hours all
  enter payroll. The border audit already found that 25 edges draw on 16
  regions. Counting edges as independent experiments would overstate precision.
* Fable's lead test is a serious objection to the historical price regression.
  It cannot by itself distinguish reverse causation from anticipation, common
  shocks or overlapping annual revisions. A cost-share calculation under
  full dollar pass-through is a useful benchmark. Calling it an upper bound
  requires ruling out overshifting, shortages and other changes in margins.
  Unchanged certified capacity also leaves actual hiring and hours open.

## 1. Separate the wage announcement from implementation

[USDA](https://www.nass.usda.gov/Publications/Todays_Reports/reports/fmla0221.pdf)
released the postponed November 25, 2020 report on February 11, 2021.
[DOL](https://www.govinfo.gov/content/pkg/FR-2021-02-23/html/2021-03752.htm)
made the new rates applicable on February 23. USDA had
[announced the release date in December](https://www.nass.usda.gov/Newsroom/Notices/2020/12-10-2020.php).
An employer could anticipate a change without knowing the final regional rate.

In hourly cases for SOC 45-2091, 45-2092 and 45-2093, the new rate appeared
in **8 of 3,511** cases received January 1–February 10, **40 of 681**
received February 11–22 and **1,607 of 1,687** received February 23–March 31.
The old rate still appeared on 633 of the 681 intervening cases.
This is evidence about recorded offers by receipt cohort. Amendments,
processing and the distinction between receipt and job-order submission
prevent an inference about employer knowledge or wages paid.

For quantities, I used one December–June filing in each of the previous two
seasons by the same filer in the same principal worksite state. Both prior
starts had to fall 18–59 days after February 11, or both 76–117 days after.
These bands put the usual [60–75 day job-order window](https://www.govinfo.gov/content/pkg/FR-2020-12-18/html/2020-27661.htm)
on opposite sides of the release. They let filing and start dates move in
the outcome year. Both groups faced the resulting wage increase.

* Among 1,724 returning filer-states with both groups represented in their
  state, the later group had a **79.97 percentage point** higher share of
  receipts on or after February 11. This verifies timing separation.
* For all 1,890 eligible filer-states on common support, including zero
  requests for nonreturners, I regressed the change in log(1 + requested
  positions) on state effects, the later-group indicator and its interaction
  with regional log AEWR growth less average growth over 2017–20. The slope
  was −3.72. Applying the **same 2021 regional pattern** in 2020 gave −5.99
  and in 2023 gave −4.14. Certified positions gave −5.23 in 2021 and −5.27
  in 2023. Only 5.25 effective regions supported the 2021 interaction, using
  inverse concentration of residualized regressor sums of squares.
* These are differences in adjustment opportunities. Neither the raw change
  nor the trend residual is guaranteed to be unexpected. Different crop
  seasons and pandemic conditions can generate the same pattern.

**Keep the offer timing result.** A stronger request design would use actual
initial orders and subsequent amendments, matched across release dates,
to see if quantities were revised while the file remained open. The current
disclosures do not recover a complete revision history.
See [03_delayed_report.R](03_delayed_report.R) and `february_*.csv`.

## 2. Interruption of access is a different experiment

The [June 2015 consular outage](https://www.aila.org/library/dos-alert-technical-difficulties-overseas-systems)
occurred after many employers had secured certification. In 32 states,
7,416 positions were certified before June 9 for June 9–30 starts, including
4,986 through June 19. North Carolina accounts for 2,272 of the 7,416.
California has 508 positions with “berr” in the job title. These counts
measure potential overlap. Some workers had visas, received waivers or
traveled on a schedule different from the start date.

**Best next investigation for downstream use.** Match independently
documented delays to pre-June 9 cases by crop, district and intended start
week. For each district, divide at-risk scheduled positions by pre-event
seasonal employment. Compare weekly changes in perishable crop shipments
against less exposed districts growing the same crop, with district-by-crop
seasonality, crop-by-week shocks and local weather controls. Test for a
shortfall followed by catch-up and compare cumulative four-week pounds.
Run the same dates in other years and use earlier crews as a negative control.
Check that alternative origins or imports did not fill the gap before looking
for a common wholesale price response. One national outage supplies one
event. Without an arrival check, report exposure to disruption only.

For a concrete feasibility check, [contemporary accounts document delays
in Mexico](https://www.wga.com/news/computer-glitch-delays-h-2a-visa-processing/).
I could not verify arrival losses for the California berry cases. Use the
June 2015 dates to define the risk set before looking at outcomes. Do not
assume every scheduled worker was delayed. A California-only comparison
could easily miss cross-district crew transfers.

If evidence supports a range of arrival losses, report a sensitivity curve.
Let the outcome contrast be the change in log shipment volume in an exposed
market relative to its comparison. Let the first stage be the **positive**
number of H-2A worker-days lost per 1,000 baseline farm worker-days, on the
same contrast and dates. Under an exclusion restriction and a local linear
response, divide the negative of the outcome contrast by each plausible
first stage. This gives the log shipment response to one additional H-2A
worker-day per 1,000. Carry the full outcome interval through the calculation.
If zero lost days remains plausible, this exercise cannot deliver a bounded
effect per worker. Other affected visas, substitution between markets and
independent disruption costs all threaten this interpretation.

There is also a measurable [2016 H-2B backlog that drew staff from H-2A](https://www.dol.gov/sites/dolgov/files/ETA/performance/pdfs/DOL_Workforce_Rprt_June_2016.pdf#page=19).
January–February applications averaged 32.18 days to decision versus 28.01
in April–May. The analogous gaps were 0.08 days in 2015 and 0.33 in 2017.
Of January–February certified positions, 63.95% were decided within 35 days
of receipt, down from 77.08% in 2015. Final certifications were still 97.10%
of requests. The 35 days are a diagnostic, not a legal deadline.

Assigning season from one January–June case in each of the previous two
years, both in the same two-month group, reduces the within-state 2016 gap
among returners to 2.93 days. It was 2.83 in 2014. April–May overlaps the
recovery. [DOL also reported missing documentation](https://www.govinfo.gov/content/pkg/CHRG-114hhrg99444/pdf/CHRG-114hhrg99444.pdf#page=113).
A case's own delay is therefore a poor instrument. I used receipt-to-decision
time throughout because the start-date fields changed in FY2016.
See [01_processing.R](01_processing.R), `june_starts.csv`,
`receipt_windows.csv` and `prior_calendar.csv`.

## 3. Costs of small applications

The [October 21, 2019 recruitment rule](https://www.govinfo.gov/content/pkg/FR-2019-09-20/html/2019-19674.htm)
removed general print advertising requirements. DOL's illustrative two-ad
cost was $672. That is $336 per position on a two-person application and
$67.20 on a ten-person application. These figures illustrate scale, not
observed costs. [Electronic filing also changed that October](https://www.dol.gov/sites/dolgov/files/ETA/oflc/pdfs/CNPC%20Update%20-%20November%202019_SSO.pdf#page=12).

For filer-states with one previous November–February filing, compare those
certified for 1–2 versus 5–10 workers within prior filing month and state.
Weight cells by the product of group sizes divided by their sum. The return
gap was −7.44 percentage points in November 2019–February 2020, versus
−6.59 the preceding winter and −9.34 the next winter. No distinctive rise
in small-filer retention. A better test needs actual pre-rule newspaper
rates or documented exemptions that varied **within size groups**. Count
both cases and total positions per filer to detect splitting. The direct
change to U.S. recruitment makes this unsuitable as an instrument for U.S.
wages. See [06_recruitment.R](06_recruitment.R) and `recruitment.csv`.

## 4. Earnings at hiring and in stable jobs

Use the unique peak quarter of average 2013–15 active certified positions
on the 15th of each month. Compare that quarter with other quarters in
the same county. Use the 2016–23 year-over-year change in log monthly
earnings in crop production, with current and next year's log AEWR changes
interacted with peak quarter. Include county-by-year, county-by-calendar-quarter,
state-by-year-by-quarter and peak-by-year effects. The capacity measure
uses log(1 + positions). The regression weights counties' observed quarters
equally. The uncertainty measure is a delete-one-region jackknife.

| Outcome | Current slope (SE) | Next-year slope (SE) |
| --- | ---: | ---: |
| Active certified capacity | −0.125 (0.187) | −0.140 (0.306) |
| New hires entering full-quarter employment | 0.385 (0.371) | −0.090 (0.354) |
| All stable jobs | 0.042 (0.079) | −0.055 (0.085) |
| New hire minus stable earnings growth | 0.343 (0.341) | −0.035 (0.350) |

The earnings sample covers 26,426 county-quarters in 1,075 counties.
Both series must be positive with status 1 in both years. Availability itself
covaries with exposure. The [Census indicators](https://lehd.ces.census.gov/data/schema/latest/lehd_public_use_schema.pdf)
overlap and measure monthly earnings. Changes can reflect hours, selection
into full-quarter jobs or worker composition. Applying the repository's
direct-agriculture UI exclusion list leaves seven regions and a gap slope
of 0.210 (SE 0.794). Historical coverage needs year-specific verification.
There is no clear capacity response to support a usage IV here.

An alternative is a same-person citizen wage panel. The cached 2019–24
[CPSIDV](https://cps.ipums.org/cps-action/variables/cpsidv) links yield just
204 year-apart, same-state private crop pairs paid by the hour at both
interviews. A longer CPS extract could help measure wages but would select
stayers. For an all-worker cross-check, [NAWS excludes H-2A workers](https://www.dol.gov/agencies/eta/national-agricultural-workers-survey/overview/data-limitations)
and has coarse public geography. Separate seasonal wage distributions from
claims about hourly pay for a particular worker. See
[04_seasonal_earnings.R](04_seasonal_earnings.R), `seasonal_earnings.csv`
and `citizen_pairs.csv`.

## 5. Prices, timing and a crop-specific intervention

I reran [A11](../price_effects/20_route_a.R) through December 2024 using the
original crop-month shares, 2022 costs, January convention, quote weights
and fixed effects. The coefficient on the year **before** the change was
9.39 at the shipping point and 9.27 at wholesale, in units where one is
full farm-gate pass-through. Omitting the 2013 event stack leaves 3.59 and
4.99. Rotating all regional changes together over the 17 available years
puts the largest wrong-year lead at 10.36 and 6.05 respectively. Those are
diagnostics, not permutation p-values. Windows overlap, annual dates differ
from [actual effective dates](../../content/contracts/aewr-inputs.md), and
the market shares use 2019–24 data even for earlier events.
See [02_price_timing.R](02_price_timing.R) and `price_timing.csv`.

A narrower follow-up to the earlier Washington suggestion uses the
[July 2024 court order](https://law.justia.com/cases/federal/district-courts/washington/wawdce/2%3A2024cv00637/334489/40/)
and [state guidance on active orders](https://esd.wa.gov/media/pdf/2760/july-17-2024-asws-meeting-minutes-approvedpdf/download?inline=#page=4).
Among 139 pre-decided Washington cases spanning July 3 with cherry lines
in Addendum A, 55 already listed at least one explicit piece-rate line
matching a named variety's [2020 survey amount](https://esd.wa.gov/media/pdf/750/2020-agricultural-survey-results-report-2022pdf/download?inline=#page=9).
Final files may include amendments. The other 84 cannot be called newly bound.

In the 21 days on either side of July 3, the change in Washington log
cherry pounds relative to Oregon was −0.428, close to 2018's −0.425. Only
six Washington district-item pairs had valid shipping-point quotes on both
sides. Their mean log price change was −0.304, within historical variation.
Oregon had no comparable shipping-point quotes in this window. A stronger
study needs pre-order pay schedules, matching units and actual harvest
productivity to establish when a piece rate exceeded the other pay options.
Do not label the entire Washington harvest treated. See
[05_cherries.R](05_cherries.R) and `cherry_*.csv`.

## Prior material

The archived review and the older search are accessible without restoring
files into the working tree.

```sh
git show 47956c0^:explorations/historical_usage/reviews/neon-xhigh.md
git show 47956c0^:explorations/historical_usage/reviews/README.md
git show 47956c0^:explorations/historical_usage/commitments/README.md
git show 47956c0^:markdowns/identification_search_report.md
```
