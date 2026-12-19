# Purpose: Route C, the cost-share bound. The largest price fall the October
# 2025 AEWR cut can produce is full pass-through of the wage savings: the
# origin-share-weighted cut times the offered-wage pass-through, the labor share
# of sales and the H-2A share of labor. Reported by crop and tier for each
# cost-share variant. No estimation. Post-inspection exploratory work.
# Inputs: data/intermediate/price_effects/{exposure_crop_month.parquet,tier_factors.json},
#         data/processed/food_prices/full_pass_through_bound.json
# Outputs: explorations/price_effects/ledger.json (C1),
#          explorations/price_effects/out/bound_by_crop.csv

source(file.path("explorations", "price_effects", "candidates.R"))

out_dir <- file.path(PX_HOME, "out")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
summ <- fromJSON(file.path(FP_DIR, "full_pass_through_bound.json"))

static_cols <- paste0(VARIANTS, "_static")
by_crop <- EX$crop_m[, c(list(us_share = mean(us_share)), lapply(.SD, function(x) 100 * mean(x))),
                     by = canonical_crop, .SDcols = static_cols]
setnames(by_crop, static_cols, paste0("farm_gate_pct_", sub("^E_", "", VARIANTS)))
by_crop[, `:=`(
  wholesale_pct_main = farm_gate_pct_main * RHO_WHOLESALE,
  retail_pct_main = farm_gate_pct_main * RHO_RETAIL,
  retail_pct_cap = farm_gate_pct_cap * RHO_RETAIL
)]
by_crop <- merge(by_crop, EX$crop_sector[, .(canonical_crop, crop_class, sector)], by = "canonical_crop")
setorder(by_crop, farm_gate_pct_main)
fwrite(by_crop, file.path(out_dir, "bound_by_crop.csv"))

agg <- unlist(summ$aggregate_full_pass_through_pct)
bound <- data.table(
  variant = sub("^E_", "", names(agg)),
  farm_gate_pct = as.numeric(agg),
  wholesale_pct = as.numeric(agg) * RHO_WHOLESALE,
  retail_pct = as.numeric(agg) * RHO_RETAIL
)
write_ledger_entry("C1", "estimate", list(
  label = "Cost-share bound: price change under full pass-through of the October 2025 cut",
  route = "C",
  note = paste(
    "Sales-weighted over state vegetable and fruit farm types in the 2022 Census of Agriculture.",
    "main: H-2A payroll over specialty-crop labor expense; low: over all farm labor expense;",
    "alt: the branch's worker-count intensity; cap: every hired and contract worker repriced.",
    "Wholesale and retail scale the farm-gate change by the farm share of the downstream price."
  ),
  aggregate = bound,
  farm_share = list(wholesale = RHO_WHOLESALE, retail = RHO_RETAIL),
  annual_wage_savings_fy2025_usd = summ$annual_wage_savings_fy2025_usd,
  h2a_payroll_fy2025_usd = summ$h2a_payroll_fy2025_usd,
  sales_covered_usd = summ$sales_covered_usd,
  largest_crops = head(by_crop[crop_class == "hand_harvested"], 10)
))
print(bound)
print(head(by_crop[, .(canonical_crop, us_share, farm_gate_pct_main, farm_gate_pct_low, farm_gate_pct_cap, retail_pct_main)], 10))
cat(sprintf("[bound] estimated annual wage savings at FY2025 H-2A payroll: $%.2fB\n", summ$annual_wage_savings_fy2025_usd / 1e9))
