# Which pre-2025 H-2A designs hold up?

The [bite follow-up](BITE.md) tests five historical exposure measures
and adds evidence on offers within continuing occupations in 2023.

**Keep the 2021 evidence on posted wages. Use the processing and approval
data to describe the stages of hiring. None of these tests identifies the
effect of one additional H-2A worker on prices or other workers' pay.**
The estimates also leave room for economically important effects.

These are exploratory tests using outcomes through 2024. I chose the
windows, comparisons and sensitivity checks after inspecting earlier
results. See [replication instructions and file inventory](README.md) and
[the original designs and institutional sources](FINDINGS.md).

| Design | What survived | Limitation for a causal paper |
| --- | --- | --- |
| Delayed 2021 AEWR | A sharp switch in recorded offers within repeat filers | A similar request gradient appears in other years |
| USCIS approvals | Four annual changes can be compared with DOL data | Missing geography, imprecise approval response and no observed arrivals |
| 2015 visa outage | A real delay, documented in Washington | No credible measure of which district lost how many worker-days |
| 2016 processing congestion | A delay in certifications | No corresponding fall in eventual certifications |
| 2019 advertising change | Small filers remained less likely to return | No relative gain after the reform, concurrent electronic filing changes |
| Seasonal earnings and citizen wages | Direct evidence on two different pay measures | Results depend on reporting history or a small sample of stayers |
| Food prices and 2024 cherries | A test of timing across three price series | Unstable estimates, limited shipping coverage and unknown coverage of the wage rule |

## Posted wages move sharply in 2021

I compared January 1–February 10 with February 23–March 31, retaining
the same filing entity, principal worksite state and occupation on both
sides. Within each group I averaged indicators that the hourly offer equaled
the year's reference rate to the cent. I then weighted groups equally.
The 256 groups in 2021 span 244 filers and 41 states. The share rose from
**0.39% to 97.74%**. In the six comparison years from 2018 through 2024,
the change ranged from −1.95 to +7.91 percentage points. Repeat filing
selects a particular group of employers and individual orders can differ.

Of 1,236 cases received before [the news on February 11](https://www.nass.usda.gov/Publications/Todays_Reports/reports/fmla0221.pdf)
but decided on or after [February 23](https://www.govinfo.gov/content/pkg/FR-2021-02-23/html/2021-03752.htm),
1,207 still listed the old rate and eight listed the new one. Decision
timing alone cannot explain the switch. The FY2021 disclosure file has
16,334 rows and 16,332 case IDs. Neither repeat ID records a different
requested count. The file cannot reconstruct initial orders and amendments
or establish what workers received.

### Did requests and certifications change?

The [original comparison](03_delayed_report.R) assigns early and late
seasons from starts in both preceding years. The first row below uses
days 18–59 and 76–117 after February 11. The other rows move the outer
edges inward while leaving the ambiguous days out. Nonreturners have zero
current requests and certifications. Each slope relates the late-minus-early
difference in annual growth of log(1 + positions) to regional 2021 log AEWR
growth net of the 2017–20 annual trend, with state effects. The regional
pattern stays fixed across years.

| Days on each side | 2021 request slope | 2020 placebo | 2021 less 2018–20 mean, requests (SE) | Same contrast, certified (SE) |
| ---: | ---: | ---: | ---: | ---: |
| 42 | −3.72 | −5.99 | −0.85 (4.28) | −2.38 (4.44) |
| 28 | −5.71 | −8.55 | −0.22 (1.86) | −2.48 (2.63) |
| 21 | −7.29 | −9.15 | −2.09 (2.30) | −3.87 (3.09) |

Deleting the same wage region across years gives the jackknife SEs. The
exposed group clearly files later, with receipt after the news 73–80
percentage points more frequent among returners. Its apparent quantity
response is much less distinctive. The certification result deserves a
qualification. In the widest window the change in the certification slope
splits into −0.85 for requests and −1.53 for the gap between certified and
requested log counts. Only four of the 302 late filer-states requested
workers and received zero certifications, three through denials and one
through withdrawal. The gap can also reflect partial certifications.
See `february_*.csv`.

## A missed file and a test closer to actual use

The local review in `explorations/downstream/FINDINGS_TIER3_VISA_USCIS.md`
describes FY2022 as absent. The file built by `70_parse_niv_and_uscis.py`
contains 15,706 rows for that year. State names are spelled out, so an
abbreviation join loses them. **308,975 of 345,310 initial approvals
(89.5%) lack a worksite state** even after recognizing full names. The
national total is usable for descriptive work. The 2023–24 data here use
the stacked annual releases.

I masked known worksite states and looked for a single state in earlier
years with the same normalized employer name, four-digit tax suffix and
petitioner state. Training omits FY2022. Among positive initial approvals
with a known state in 2019–21 and 2023–24, 44–64% link and 97–99% of
linked approvals match the true state. Applying that rule to missing 2022
locations links 132,983 of 308,975, or 43.0%. Accuracy for those missing
locations is unknown. Simply using petitioner state gets only 62–72% of
known approvals right in the comparison years. I kept all imputed states
out of the estimates.

[09_approvals.R](09_approvals.R) compares FY2019, 2020, 2021 and 2024
with each immediately preceding year across 48 states. Both changes
touching FY2022 are excluded. The regressor is the change in the
day-weighted mean log AEWR reference over the October–September fiscal
year. Outcomes are changes in log(1 + count), with state and fiscal-year
effects. SEs delete one of 17 wage regions at a time.

| Outcome | Equal states (SE) | Weighted by FY2018 certified positions (SE) |
| --- | ---: | ---: |
| DOL requests | −0.10 (0.57) | 0.29 (0.95) |
| DOL certifications | 0.10 (0.49) | 0.38 (1.05) |
| USCIS initial approvals | 0.46 (0.70) | 0.40 (0.68) |
| USCIS total approvals | −0.36 (0.52) | 0.07 (0.79) |

With all six available DOL changes, the certification slope is −0.18
(0.32) or 0.50 (0.90) under the two weights. No stable first stage
emerges. The administrative series cover different cohorts. Continuing
approvals can count a worker again. Neither approvals nor certifications
measure attendance or hours. See `approval_*.csv`.

## Does a supply interruption reach food markets?

[Washington's recruiter reported 224 stranded workers](https://oregonnews.uoregon.edu/lccn/2007260204/2015-06-19/ed-1/seq-3.pdf#page=1)
in June 2015. The entire state has 98 positions certified before June 9
for June 9–30 starts in the principal-state extract. These populations
are not linked. The mismatch rules out reading that screen as a count of
delayed arrivals. In the 14 days before June 9, Washington has nine
reported cherry shipment dates and Oregon five. No comparison year has
at least seven reporting days in each state in both windows.

For California strawberries I assigned worksite cities to Salinas–Watsonville
and Santa Maria. I approximated the districts with Monterey and Santa Cruz
counties versus Santa Barbara and San Luis Obispo. The denominator is
average June 2012–14 QCEW fruit and tree nut employment. All five potentially
affected berry cases started June 15. They imply 18.5 versus 8.2 scheduled
positions per 1,000 baseline jobs. Requiring explicit strawberry wording
reduces the first number to 14.4. One filer accounts for 376 of 436 broad
positions in the first district and all 72 in the second. For May 1–June 8
starts the ranking reverses, 23.6 versus 72.9. I found no independent
confirmation of delayed arrivals for these crews.

[07_outage.R](07_outage.R) compares changes in log daily shipment volume
between districts. I used reported nonexport truck, air and boat pounds
per calendar day, requiring reports on at least half the dates on each
side. The main baseline is June 1–14. For each year from 2004–24 I
predicted its contrast from the other years on identical dates. The table
shows observed minus predicted log points. The counts are descriptive
rankings across years and have no randomization interpretation.

| Window | 2015 residual | Other years at least as large in absolute value |
| --- | ---: | ---: |
| May 26–June 8 against previous fortnight, entirely before the outage | −0.222 | 6/20 |
| June 15–28 | −0.062 | 18/20 |
| June 15–28 against May 26–June 8 | −0.139 | 15/20 |
| June 15–28, controlling for relative changes in daily high temperature and precipitation | −0.171 | 11/20 |
| June 29–July 12 | 0.163 | 14/20 |
| June 15–July 12 | 0.026 | 19/20 |

For June 15–28 the more exposed district itself shipped **above** its
typical change by 0.033 log points. The other district exceeded its usual
change by 0.095. Across all reported origins the residual was +0.072.
Import movements lack comparable coverage, so substitution cannot be
measured fully. The relative shipping-point price residual was +0.007
with only two matched items per district. The all-origin wholesale
residual was −0.058 across 36 matched hub-items. Neither establishes
scarcity. See `outage_*.csv` and `june_starts.csv`.

## Other administrative shocks

* [2016 congestion](01_processing.R) lengthened early filers' decision
  times relative to later filers by 2.48 days among returners, after
  differencing each filer-state against the prior year. Including exits,
  the differential change in any certification within 35 days was −7.47
  percentage points. Eventual certification rose relatively by 1.68
  points. The corresponding early-certification change was −21.3 points
  in 2022. This is a processing measure with no observed arrival dates.
  See `processing_changes.csv`.
* [2019 recruitment reform](06_recruitment.R) yielded a −1.82 percentage
  point change in small versus larger filers' return gap. I held the
  previous filing month and state mix fixed across the two winters using
  106 common cells, weighting by the inverse sum of the four inverse
  group counts. The change in the gap in growth of log(1 + certified
  positions) was −0.009. Omitting one state at a time gives −0.032 to
  +0.013. See `recruitment_changes.csv`.
* [Washington cherries in 2024](05_cherries.R) show relative log shipment
  changes against Oregon of +0.013, −0.278 and −0.428 for 7, 14 and 21
  days around July 3. Around July 16 the 14-day result reverses to +0.342,
  but one state-period has only five reporting dates. Only five or six
  Washington district-items have paired prices per comparison. The
  [original coverage problem](FINDINGS.md#5-prices-timing-and-a-crop-specific-intervention)
  remains. See `cherry_sensitivity.csv`.

## Other workers' earnings and hourly pay

[04_seasonal_earnings.R](04_seasonal_earnings.R) keeps the original
seasonal fixed effects, including next year's rate change. Each row below
uses the same county-quarters for earnings and capacity. The gap compares
growth in new stable hires' monthly earnings with all stable jobs in
crop production. Capacity measures active certified positions. Values
are current log AEWR slopes with region jackknife SEs.

| Comparison | Earnings gap (SE) | Log(1 + capacity) (SE) |
| --- | ---: | ---: |
| All 26,426 usable observations | 0.343 (0.341) | −0.193 (0.331) |
| Counties reporting both measures throughout 2013–15 | −0.082 (0.346) | −0.007 (0.551) |
| Exclude changes ending in 2020–22 | 0.040 (0.398) | −0.223 (0.322) |
| Move the historical peak two quarters | 0.058 (0.459) | 0.296 (0.335) |
| Complete 2016–23 panel, selected on subsequent reporting | 0.321 (0.441) | −0.435 (0.562) |

The groups overlap and monthly earnings mix hours, pay and selection.
The 2019–24 CPS check instead follows same-state U.S. citizens paid by
the hour in private crop jobs one year apart. Of 204 pairs, three are in
Alaska or Hawaii outside the regional panel. I used log hourly pay growth
and log reference-rate growth on the 12th of the two interview months,
without survey weights. Removing singleton cells leaves 193 pairs with
month-by-year effects and 182 after adding state effects. The slopes are
−1.63 (0.92) and −1.60 (1.58). These estimates are too imprecise and
selective for a wage displacement claim. See `qwi_stability.csv` and
`citizen_wages.csv`.

## Price pass-through with dated AEWR changes

[08_price_changes.R](08_price_changes.R) removes duplicate event stacks
by using each year-over-year item-market price change once. I used
January 2013–November 2023 and included previous, current and next
year's annual changes jointly. The lead ends in November 2024 to avoid
the [December applicability ambiguity](../../content/contracts/aewr-inputs.md).
The exposure uses day-weighted log state AEWR references and the existing
crop-month sourcing and cost shares. This specification isolates the
AEWR reference and omits competing wage floors. The shares use later
data for early years. Weights are proportional to the harmonic mean of
the two quote or store-ad counts. The retail series covers advertised
prices in contiguous regions.

| Series | Changes | Current slope with month-by-year effects | Next year's slope | Current slope adding crop-by-year effects (SE) |
| --- | ---: | ---: | ---: | ---: |
| Shipping point | 71,587 | −17.33 | 20.61 | 1.83 (12.43) |
| Wholesale | 310,646 | −10.78 | 12.86 | 2.83 (9.45) |
| Retail ads | 119,585 | 1.40 | 0.45 | −0.75 (1.86) |

Slopes are per unit of predicted farm cost change. The extra fixed
effects remove one singleton wholesale observation. Delete-one-outcome-year
SEs measure sensitivity to 11 years. Consecutive changes share prices,
so the SEs should not be used for formal tests. Under January timing
the last column becomes 3.02, 8.97 and 4.35. The instability and large
leads survive attempts to address timing. See `price_changes.csv` and
the [original rotations](02_price_timing.R).

## Implication for the paper

Use the 2021 contrast to establish how recorded offers respond to the
wage schedule. Report quantities separately at the application,
certification and approval stages. A higher wage floor can directly
alter costs on existing jobs and pay in corresponding employment. Dividing
a price or earnings response by a certification response would attribute
those direct effects to worker numbers. A convincing usage design still
needs a source of variation in access and independent evidence of lost
worker-days in the same crop, location and week. Without that evidence,
the 2015 event cannot yield an effect per worker.
