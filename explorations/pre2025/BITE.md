# Which measures of AEWR exposure work before 2025?

**The strongest result concerns posted wages within continuing occupations.**
When the 2023 occupational rate was 10% above the common field rate, the
estimated difference in offer growth was about 9.3% among continuing
filer–state–occupation groups. The broader sample, which keeps employers
that stop filing, shows no precise response in requested or certified
positions. There is no credible estimate here of food prices or citizen
wages per additional H-2A worker.

[Generated tables](BITE_TABLES.md) · [Replication and inputs](README.md#reproduce-only-the-bite-comparisons)
· [Earlier tests of other designs](VALIDATION.md)

| Baseline exposure | What the test establishes | Use in the paper |
| --- | --- | --- |
| Local wage relative to AEWR | The local 25th percentile does little to predict which offers match the rate. The occupational wage variant has a timing problem. | Report as sensitivity evidence |
| Share of certified hours offered near AEWR | Predicts subsequent matching, but the apparent position response can be reproduced with national wage movements | Describe how commonly the rate appears in offers |
| H-2A wage commitments relative to receipts | Few counties carry much of the variation. Predicted cost changes at the market level are small. | Illustrate economic scale and limits on precision |
| Citizen crop workers below AEWR | Predicts subsequent low pay, with poor precision for changes in pay | Describe the distribution of exposure |
| Pre-rule occupational mix | A clear offer response within recurring occupations and a weaker one across entire filing entities | Separate offer adjustment from employment and occupational switching |

These are exploratory comparisons chosen after prior analyses. The tables
report slopes with delete-one-group jackknife standard errors. Most delete
one of 17 wage regions, with fewer regions where support is limited. Food
prices use crops and a separate deletion by year. No adjustment for
searching across specifications was made. Several models share the same
data, and the comparisons should not be counted as independent replications.

## The 2023 occupation change

[DOL's guidance](https://flag.dol.gov/sites/default/files/2024-12/Range%20and%20Non-Range%20Occupations%20for%20Field%20Workers%20and%20Livestock%20Workers%20combined%20Effective%20December%2016%20to%20December%2029%2C%202024.pdf#page=1)
distinguishes six common field and livestock occupations from occupations
assigned separate Occupational Employment and Wage Statistics (OEWS)
rates. The [transition guidance](https://www.dol.gov/sites/dolgov/files/ETA/oflc/pdfs/OFLC%20Stakeholder%20Presentation%20on%20the%20New%202023%20AEWR%20Rule%20April%202023.pdf#page=4)
ties coverage to job orders filed from March 30, 2023. I used July through
the following February by application receipt, excluding the intervening
spring. The last season ends in February 2024. Receipt dates and primary
occupation codes only approximate legal coverage.

[Stage 14](14_occupation_bite.R) defines the shock for each state and
occupation as the log July 2023 OEWS rate minus the log 2023 common AEWR.
The six common occupations have a zero shock. I kept negative gaps and
excluded missing rates. This is a fixed reference contrast. Duties,
competing floors and the January 2024 update can change what a particular
employer owes.

### Continuing groups give a wage benchmark

I kept groups offering hourly wages in all three seasons starting in
2021, 2022 and 2023. Each group gets equal weight. Within a group and
season I weighted log offers by positions requested. The regression
compares year-over-year growth at a given rate gap after allowing separate
state and occupation effects. The earlier change is a timing check.

| Sample | Groups with a nonzero gap | Earlier slope (SE) | Rule-period slope (SE) |
| --- | ---: | ---: | ---: |
| Same filer, state and occupation | 88 | −0.153 (0.115) | 0.932 (0.108) |
| Exclude construction laborers | 62 | −0.043 (0.106) | 0.866 (0.253) |
| Exclude heavy-truck drivers | 53 | −0.158 (0.145) | 1.001 (0.065) |
| Same receipt month in July–December | 30 | −0.114 (0.156) | 1.123 (0.368) |
| Restrict to occupations with a nonzero gap | 77 | −0.069 (0.142) | 0.563 (0.514) |

The main estimate uses 6,225 groups after dropping singleton fixed effects.
The 88 exposed groups span 78 filers and 27 states. The slope difference
across periods is 1.085 (0.130), computed directly on the change in growth.
The 9.3% illustration is `exp(0.932 × log(1.10)) − 1`. Precision depends
on comparing with common-rate jobs. This extends the
[employer compliance evidence](../../outputs/reports/employer_compliance.md)
with a comparison that holds the filer, state and occupation fixed.
Requiring continued offers selects survivors and excludes code changes.

### Freeze occupations before counting exits

To measure program use, I froze each R7 filing entity's state-specific
mix using requested positions in the seasons starting in 2019 and 2020.
I then counted **all** its requests and certifications in the same state,
including new occupation codes. A missing filing contributes zero.
Three filer-states lack a baseline rate. Of 9,528 eligible filer-states,
297 had noncommon occupations. The median nonzero log rate gap was 0.155.

The model allows for state effects, log(1 + baseline requests), the
noncommon share and separate prior shares for truck drivers, construction
laborers, supervisors and farm equipment mechanics. Only about seven
regions effectively support the remaining rate variation, measured by
inverse concentration of residualized sums of squares.

| Change in outcome | Earlier slope (SE) | Rule-period slope (SE) |
| --- | ---: | ---: |
| Log(1 + requests) | −0.367 (0.181) | 0.265 (0.693) |
| Log(1 + certifications) | −0.127 (0.427) | 0.445 (0.772) |
| Any filing | −0.143 (0.087) | 0.213 (0.208) |
| Log offers among filers observed on both sides | −0.074 (0.096) | 0.321 (0.161) |

The last slope falls to 0.078 (0.119) when baseline construction laborers
are excluded. Alternative R5 linkage gives a request slope of 0.400
(0.680). Tracking each baseline occupation separately, the same-code
request slope is 0.603 (0.729). Within multi-occupation filer-states it is
1.247 (1.304). These comparisons leave considerable uncertainty about
exit, recoding and the amount of labor employed. R7 and R5 are retrospective
links that can use later records. A filing entity may represent many farms.

## County wage gaps and offer matching

[Stage 10](10_offer_bite.R) reproduces the [county design](../../content/designs/bite.md)
through 2024. The primary standardized 2008/2010 log gap equals the
negative standardized log local wage because the common rate cancels
within regions. The certified-position slope is −0.005 (0.139) and
the hours slope is 0.013 (0.149). These are differential elasticities
per baseline standard deviation. Region-by-year effects absorb common
responses. Adding exposure-by-year effects leaves 3.1% of the original
unweighted variation.

**An apparent exception needs a timing check.** With flexible exposure
trends, the frozen OEWS wage measure gives a positive position slope of
2.093 (0.563). [Stage 10b](10b_oews_checks.R) finds 3.053 (0.911) in
2011–19 and 0.258 (0.293) in 2020–24. Adding region-specific linear
exposure trends reduces it to 0.796 (0.393). Even after controlling for
the current log rate, next year's log rate increase predicts current
positions with a slope of 0.843 (0.317). This timing pattern is consistent
with anticipation or with common drivers of wages and labor demand.
The split also spans a change in worksite allocation.

The alternative direct measure freezes the share of certified hours
with a matching hourly offer during 2011–13. The [offer convention](../../content/contracts/aewr-inputs.md)
allows five cents around the start-year or prior-year reference, with
dated occupation rates available from 2023. Matching describes recorded
offers. Of 1,425 counties with eligible baseline hours, 980 match on
every eligible hour. A ten-point higher baseline match share predicts
1.55 percentage points more matching in 2015–24, conditional on region
and year jointly and weighted by eligible hours. In contrast, one
standard deviation of local p25 exposure predicts −0.56 percentage points
over 2011–24.

The direct share interacted with log AEWR yields −0.731 (0.324) for
positions and −0.009 (0.270) for hours. These slopes span the full
zero-to-one baseline share. The positions result has only 3.87 effective
regions by Fisher information. Replacing each regional log rate with
the national mean across regions yields −0.737 (0.421). With
exposure-by-year effects the regional slope is −1.594 (1.863). Restricting
to 5,000 or more eligible baseline hours yields −0.612 (0.510) in the
simpler model. A common wage trend can reproduce most of the result.

## H-2A cost exposure, crop output and food prices

[Stage 11](11_county_cost.R) divides 2011–13 nominal offered wages times
certified hours by pooled BEA crop and livestock cash receipts, converted
from thousands to dollars. This proxies wage commitments relative to
receipts. Actual payroll, hours worked and farm production value can
differ. Of 3,041 counties with positive pooled receipts, 1,411 have
positive observed commitments. Hourly offers cover 92.3% of hours.
Eighty counties have positive hours but no priced hours. I also valued
missing hours at the annual AEWR in a sensitivity check.

The main comparison caps shares at the 99th percentile (5.63%). The
uncapped maximum is 139% and one county supplies 38% of residualized
variation. I interacted the share with current, next and previous annual
log AEWR changes. Annual outcome changes from 2015–23 include county
effects, state-by-year effects and a separate cost-share gradient each
year. The no-lead variant extends available outcomes through 2024.

For a one-percentage-point baseline cost-share difference and 10% AEWR
growth, the implied difference in log(1 + positions) is −0.029 (SE 0.021).
It becomes +0.003 uncapped, −0.014 pricing missing hours at AEWR, and
+0.033 omitting exposure-by-year effects. The labor-intensive acreage
and synthetic crop output responses also lack precision. The hired farm
labor expenditure slope is negative across variants, −5.42 (2.93) in
the main model, and ends in 2022. That series includes employment,
hours and pay. Missing FSA acreage and QCEW employment are never
replaced with zeros. Fisher indexes use synthetic prices and yields.

[Stage 12](12_cost_markets.R) aggregates wage commitments and receipts
to states. It fixes state shares of total reported shipments by crop and
calendar month in 2011–13, requiring all three years of market totals.
Imported and unattributed pounds contribute no direct U.S. dose. Cost
shares are statewide averages across agriculture, a limitation for
specialty crops. The 391 crop-months cover 38 hand-harvested crops.
The standard deviation of predicted cost changes across these historical
exposures and dates is just **0.013 percentage points**.

I used day-weighted log reference rates, comparing the same price item
and market twelve months apart from January 2015 through November 2023.
The lead ends in November 2024. Each pair receives a weight proportional
to the harmonic mean of quote counts or store ads. The main model includes
crop-by-calendar-month and month-by-year effects and year-specific
exposure slopes. The advertised retail slope is −13.04 with jackknife
SEs of 46.10 by crop and 108.57 by year. Shipping and wholesale slopes
are also highly unstable. These units divide price growth by a very small
predicted cost change. There is little ability to resolve pass-through
near one. Retail ads omit unadvertised purchases.

The shipment comparison uses positive reports in both months for the same
origin and crop, origin-by-crop-by-calendar-month and crop-by-month-year
effects, plus annual cost-share gradients. The future-rate coefficient
is larger in magnitude than the current one. Missing movements, correlated
origin shocks and overlapping annual changes limit inference.

## Citizen crop workers' wages

[Stage 13](13_domestic_bite.R) uses household U.S. citizens in the ACS
agricultural occupation extract working in crop production with constructed
hourly wages of $2–$150. The exposure is the survey-weighted share below
each year's reference, pooled within state, Hispanic status and high-school
completion in 2011–13. A second design uses Public Use Microdata Areas
(PUMAs) in 2012–14 and ends in 2021 to keep a common geography. Each
baseline cell needs at least 15 observations.

The share predicts the next year's share within states, with slopes of
0.785 (0.150) by demographic group and 0.413 (0.101) by area. Annual
cells have medians of only 18 and eight respondents. The main
year-over-year log wage growth slopes are 1.921 (4.368) in 2015–23
and 2.825 (5.056) in 2016–21. Raising the demographic cell minimum
to 30 gives −0.062 (7.066).

Both models include current, prior and future exposure interactions,
cell, state-by-year and exposure-by-year effects, and changes in mean
age, mean squared age and female share. Demographic groups also have
group-by-year effects. Weights are fixed at baseline population estimates.
The ACS wage is annual income divided by estimated hours. Respondents
change, and survey residence and employer location may differ.
[Corresponding employment](https://www.dol.gov/agencies/whd/fact-sheets/26f-wage-requirements-H-2A)
depends on employer and duties. A low baseline wage alone cannot identify
those covered. Direct effects on pay and costs also preclude interpreting
the AEWR interaction as an instrument for hiring without further assumptions.
