# Findings on price effects of the AEWR

Written by Claude on 2026-12-18 at the user's request. This is a hand-written
summary, not a generated product and not manuscript text. Numbers come from
`REPORT.md` and `ledger.json` in this folder unless marked otherwise. All of
this work was done after the food-price results were known.

## Bottom line

A price elasticity with respect to the AEWR cannot be estimated from public
data for the October 2025 cut. What can be stated is an upper bound: full
pass-through lowers the average farm-gate price of vegetables and fruit by
about 0.5% and the retail price by about 0.15%.

## Why the zeros in `code/designs/food_prices` are not evidence of zero pass-through

- Full pass-through is small. Sales-weighted over state vegetable and fruit
  farm types (2022 Census of Agriculture), it is -0.50% at the farm gate with
  the main cost-share measure, -0.30% to -0.64% across the other H-2A-share
  measures, and -3.25% only if every hired and contract worker were repriced.
- The branch's design standard errors are 1-5%, so every interval contains both
  zero and full pass-through.
- The branch report's "1.1% of farm value" was a typed constant. It is not
  reproduced; it is approached only by assigning all H-2A payroll to
  vegetables and fruit ($0.91B savings on $62.4B of sales is 1.5%). The report
  was corrected later on 2026-12-18 and now computes the bound
  (`code/designs/food_prices/01c_cost_share_bound.py`).
- The rule did not bind in October 2025. Job orders received before 2025-10-02
  kept their old wages. The share of active certified workers on post-rule
  orders was 0% in October-November 2025, 8% in December, 30% in January 2026,
  58% in February, 75% in March, 84% in April and 95% by June.
- The same-hub origin-pair design tests whether one price holds within a hub.
  It is expected to be zero under any pass-through rate.

## What the search found

Estimand in every price design: the coefficient on the predicted
full-pass-through farm-gate price change, so 1 is full pass-through at the farm
gate, 0.72 at wholesale (farm share measured on identical items) and 0.30 at
retail (the branch's assumed farm share). Noise is the root-mean-square of the
same estimate around October pseudo-events in 2007-2023.

- **Direct price designs (11).** None is powered. Noise is 1.4 to 14 times the
  full-pass-through effect. The best is wholesale hub-by-crop exposure, with a
  power ratio of 0.43 against a threshold of 2. Estimates as a share of full
  pass-through, with 90% intervals: farm gate 5.9 [-8.1, 20.0], wholesale
  1.5 [-2.4, 5.3], retail 7.4 [-2.5, 17.3].
- **Reversal after the August 2026 ruling, price spreads, promotions.** No
  detectable effect; all underpowered.
- **Single-product synthetic controls.** Sweet potatoes, the most exposed crop
  (predicted -2.5%), rose relative to their synthetic control (+5% wholesale,
  +16% farm gate), within the range of other crops.
- **Stacked historical AEWR revisions, each January 2006-2024.** Prices move in
  the year before a revision in proportion to exposure (lead coefficient 9.5,
  SE 1.9, farm gate; 9.2, SE 2.9, wholesale). The design fails its own
  pre-trend test, so earlier years do not identify a price effect.
- **Origin shipments.** Supply elasticity -2.2 with a 90% interval of -12.7 to
  8.3; the implied pass-through rate is anywhere from 0 to 0.97. Season length
  and late-season share show nothing.

## The wage response behind the bound

The bound uses 0.6229 dollars of offered-wage change per statutory Skill I
dollar. That figure is not evidence that employers chose to pay above the
floor. Per `outputs/reports/policy_2025.md`, it is measured against the Skill I
rate for every job; conditioning on the job's actual FY2026 tier, pass-through
is 0.85 for Skill I (0.90 at the FY2025 AEWR) and 1.005 for Skill II. Employers
also moved jobs into Skill I: field orders specifying two months of experience
rose from 2.69% to 27.13%. If that shift continues, the effective wage cut and
the bound both grow, by up to about 60% (my arithmetic: 1 / 0.6229).

## A larger change is a different experiment

Scratch arithmetic on the same cost shares, not in the ledger: H-2A labor is
about 4.1% of the average vegetable and fruit farm-gate dollar (2.7-6.0% across
measures). Doubling the AEWR, with full wage pass-through, raises average cost
by about that much, and by far more in H-2A-reliant states: Louisiana 28-31%,
Mississippi 19-21%, North Carolina 14-22%, Georgia 11-14%, Florida 6-9%,
Washington 4-10%, California 1-2%. Exposure would vary about 6.4 times more
across markets than under the 2025 cut, which would put the wholesale design
above the power threshold if noise were unchanged.

## Limits

- Cost shares are state-by-farm-type averages from 2022; they are not
  crop-specific.
- The retail farm share (0.30) is assumed, not measured.
- No published demand or supply elasticity has been verified.
- Legal status of the rule (held unlawful 2026-08-26, replacement due
  2026-12-30) comes from earlier session notes; the order was not read.
- The bound and the treatment-timing path were promoted into
  `code/designs/food_prices` on 2026-12-18 at the user's request. Nothing else
  here is a retained design.
