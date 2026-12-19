# Purpose: Write REPORT.md from the ledger: the power screen, every estimate,
# and one summary per supply-chain tier with the direct, indirect and bound
# results side by side. Every number is read from the ledger or the input
# summaries. Post-inspection exploratory work.
# Inputs: explorations/price_effects/ledger.json,
#         explorations/price_effects/out/harness_checks.json,
#         data/intermediate/price_effects/tier_factors.json,
#         data/processed/food_prices/{full_pass_through_bound.json,treated_share_state_k.parquet}
# Outputs: explorations/price_effects/REPORT.md

source(file.path("explorations", "price_effects", "harness.R"))

led <- fromJSON(ledger_path, simplifyVector = TRUE)
checks <- fromJSON(file.path(PX_HOME, "out", "harness_checks.json"))
summ <- fromJSON(file.path(FP_DIR, "full_pass_through_bound.json"))
tier <- fromJSON(file.path(PX_DIR, "tier_factors.json"))
ts <- as.data.table(read_parquet(file.path(FP_DIR, "treated_share_state_k.parquet")))
nat <- unique(ts[, .(k, year, month, national_share)])[order(k)]

f <- function(x, d = 2) ifelse(is.na(x), "n/a", formatC(x, format = "f", digits = d))
md_table <- function(dt) {
  hdr <- paste0("| ", paste(names(dt), collapse = " | "), " |")
  sep <- paste0("| ", paste(rep("---", ncol(dt)), collapse = " | "), " |")
  rows <- apply(as.matrix(dt), 1, function(r) paste0("| ", paste(r, collapse = " | "), " |"))
  c(hdr, sep, rows)
}
entry <- function(id, stage) led[[paste(id, stage, sep = "::")]]

harness_ids <- sort(unique(sub("::.*$", "", grep("::screen$", names(led), value = TRUE))))
harness_ids <- setdiff(harness_ids, "A10")

# ---------------------------------------------------------------------------
# Screen and estimates for harness candidates
# ---------------------------------------------------------------------------
screen_rows <- rbindlist(lapply(harness_ids, function(id) {
  e <- entry(id, "screen")
  st <- as.data.table(e$stats)[variant == "E_main" & kmax == 13L]
  if (nrow(st) == 0L) return(NULL)
  data.table(ID = id, Design = e$label, `Placebo years` = st$n_placebo, `Noise in rho` = f(st$placebo_rms),
             `Full pass-through` = f(e$rho_full), `Power ratio` = f(st$power_ratio),
             `Detection rate` = f(st$detect_rate_full), Powered = ifelse(is.na(st$powered), "n/a", ifelse(st$powered, "yes", "no")))
}))

real_all <- rbindlist(lapply(harness_ids, function(id) {
  e <- entry(id, "estimate")
  if (is.null(e)) return(NULL)
  cbind(as.data.table(e$real), label = e$label, route = e$route, tier = e$tier, expected = e$expected)
}), fill = TRUE)

est_rows <- function(km) {
  x <- real_all[variant == "E_main" & kmax == km]
  x[, .(ID = id, Design = label, Estimate = f(b), `90% interval` = paste0("[", f(ci90_lo), ", ", f(ci90_hi), "]"),
        `Placebo-rank p` = f(ri_p), `Full pass-through` = f(rho_full), Verdict = verdict)]
}
variant_rows <- dcast(real_all[kmax == 13L], id ~ variant, value.var = "b")[
  , .(ID = id, main = f(E_main), low = f(E_low), alt = f(E_alt), cap = f(E_cap))
]
loo_rows <- rbindlist(lapply(harness_ids, function(id) {
  e <- entry(id, "estimate")
  if (is.null(e) || is.null(e$leave_one_out)) return(NULL)
  l <- e$leave_one_out
  data.table(ID = id, `Dropped group` = l$group, Fits = l$n, `Lowest estimate` = f(l$min_b),
             `Dropping` = l$drop_for_min, `Highest estimate` = f(l$max_b), `Dropping ` = l$drop_for_max)
}))

# ---------------------------------------------------------------------------
# Tier summary
# ---------------------------------------------------------------------------
agg <- unlist(summ$aggregate_full_pass_through_pct)
b2 <- as.data.table(entry("B2", "estimate")$estimates)
ind <- b2[variant == "E_main" & source == "B1a monthly log pounds"]
tier_spec <- list(
  farm_gate = list(name = "Farm gate", rho_full = tier$farm_gate$rho_full),
  wholesale = list(name = "Wholesale", rho_full = tier$wholesale$rho_full),
  retail = list(name = "Retail", rho_full = tier$retail$rho_full)
)
tier_rows <- rbindlist(lapply(names(tier_spec), function(tn) {
  cands <- real_all[tier == tn & variant == "E_main" & kmax == 13L & id != "A6" & !is.na(power_ratio)]
  best <- cands[which.max(power_ratio)]
  cap_main <- agg[["E_main"]] * tier_spec[[tn]]$rho_full
  cap_cap <- agg[["E_cap"]] * tier_spec[[tn]]$rho_full
  share <- function(x) x / tier_spec[[tn]]$rho_full
  data.table(
    Tier = tier_spec[[tn]]$name,
    `Best-powered direct design` = if (nrow(best)) paste0(best$id, " (power ratio ", f(best$power_ratio), ")") else "none",
    `Direct: share of full pass-through, 90% interval` = if (nrow(best)) {
      paste0(f(share(best$b)), " [", f(share(best$ci90_lo)), ", ", f(share(best$ci90_hi)), "]")
    } else "n/a",
    `Indirect: share passed through, by demand elasticity 0.25 / 0.5 / 1 / 2` =
      paste(f(ind$rho), collapse = " / "),
    `Indirect upper 90% bound` = paste(f(ind$rho_ci90_hi), collapse = " / "),
    `Bound: average price change at full pass-through` = paste0(f(cap_main), "% (", f(cap_cap), "% if all hired labor repriced)")
  )
}))

any_powered <- any(real_all[tier %in% names(tier_spec) & variant == "E_main" & kmax == 13L & id != "A6"]$powered, na.rm = TRUE)
max_power <- real_all[tier %in% names(tier_spec) & variant == "E_main" & kmax == 13L & id != "A6" & !is.na(power_ratio)][which.max(power_ratio)]

# ---------------------------------------------------------------------------
# Other designs
# ---------------------------------------------------------------------------
a10 <- as.data.table(entry("A10", "estimate")$real)
a7 <- as.data.table(entry("A7", "estimate")$targets)
a11 <- as.data.table(entry("A11", "estimate")$estimates)
season <- rbindlist(lapply(c("B1d", "B1e", "B1f"), function(id) {
  e <- entry(id, "estimate")
  cbind(ID = id, Design = e$label, as.data.table(e$real)[variant == "E_main"])
}), fill = TRUE)
c1 <- entry("C1", "estimate")

lines <- c(
  "# Price effects of the October 2025 AEWR cut: search results",
  "",
  sprintf("Generated by `explorations/price_effects/30_synthesis.R` on %s. Exploratory and post-inspection: every design here was chosen after the food-price results were known. Nothing is frozen and nothing here is a retained manuscript product.", format(Sys.time(), "%Y-%m-%d %H:%M UTC", tz = "UTC")),
  "",
  "## How to read the numbers",
  "",
  "Every price design regresses a log price on the **predicted full-pass-through farm-gate price change**: origin shares x statutory cut x 0.6229 (offered-wage pass-through) x labor share of sales x H-2A share of labor x the share of H-2A work already under the new rule. The coefficient is a pass-through rate. Full dollar pass-through is 1 at the farm gate and equals the farm share of the price downstream (the \"Full pass-through\" column). \"Noise\" is the root-mean-square of the same estimate in placebo years; a design is powered when full pass-through is at least two noise units from zero. Intervals and p-values come from the placebo years, not from clustered standard errors.",
  "",
  "## Inputs",
  "",
  "Share of active certified H-2A workers on job orders received on or after 2025-10-02:",
  "",
  md_table(nat[, .(Month = sprintf("%d-%02d", year, month), `Share under the new rule` = f(national_share, 3))]),
  "",
  "Sales-weighted price change under full pass-through (Route C, the bound):",
  "",
  md_table(as.data.table(c1$aggregate)[, .(`Cost-share variant` = variant, `Farm gate %` = f(farm_gate_pct), `Wholesale %` = f(wholesale_pct), `Retail %` = f(retail_pct))]),
  "",
  sprintf("Variants: main = H-2A payroll over specialty-crop labor expense; low = over all farm labor expense; alt = the branch's worker-count intensity; cap = every hired and contract worker repriced. Farm share of the wholesale price is %s (measured on identical items); farm share of the retail price is %s (assumed, as in the branch). Estimated annual wage savings at FY2025 H-2A payroll: $%sB on $%sB of covered vegetable and fruit farm sales.",
          f(tier$wholesale$rho_full), f(tier$retail$rho_full), f(summ$annual_wage_savings_fy2025_usd / 1e9), f(summ$sales_covered_usd / 1e9, 1)),
  "",
  "## Harness checks",
  "",
  sprintf("- Reproduces the branch's wholesale subnational estimate: harness %s, branch %s, absolute gap %s.", f(checks$reproduction$harness, 9), f(checks$reproduction$branch, 9), formatC(checks$reproduction$abs_gap, format = "e", digits = 1)),
  sprintf("- Recovers a planted effect: planted %s, recovered %s (candidate %s, placebo year %s).", f(checks$planted$planted, 4), f(checks$planted$recovered, 6), checks$planted$candidate, checks$planted$year),
  "",
  "## Power screen (placebo years only)",
  "",
  md_table(screen_rows),
  "",
  "Detection rate: share of placebo years in which a planted full pass-through would exceed the 90th percentile of the other years' absolute estimates.",
  "",
  "## Estimates of the real event, window through November 2026",
  "",
  md_table(est_rows(13L)),
  "",
  "## Estimates, window through August 2026 (before the court ruling)",
  "",
  md_table(est_rows(10L)),
  "",
  "## Sensitivity to the cost-share variant (through November 2026)",
  "",
  md_table(variant_rows),
  "",
  "## Leave one group out (main variant)",
  "",
  md_table(loo_rows),
  "",
  "## A10: reversal after the August 2026 ruling",
  "",
  md_table(a10[, .(Base = id, `Early rate` = f(b_early), `Late rate` = f(b_late), `Late minus early` = f(diff), `Noise` = f(placebo_rms_diff), `Placebo-rank p` = f(ri_p), `Power ratio` = f(power_ratio))]),
  "",
  "## A7: single-product synthetic controls (gap February-August 2026)",
  "",
  md_table(a7[, .(Tier = tier, Crop = crop, `Pre-fit error` = f(pre_rmse, 3), `Gap (log points)` = f(post_gap, 3), `Predicted gap at full pass-through` = f(exposure_gap * rho_full, 4), `Rank p among all crops` = f(placebo_p))]),
  "",
  "## A11: stacked historical AEWR revisions (clustered by crop)",
  "",
  md_table(a11[, .(Tier = tier, Term = term, Estimate = f(b), SE = f(se), `95% interval` = paste0("[", f(ci95_lo), ", ", f(ci95_hi), "]"), `Full pass-through` = f(rho_full), Events = n_events)]),
  "",
  "`t_lead` is the year before each revision (should be zero); `t_post1` and `t_post2` are the first and second years after.",
  "",
  "## Route B: season outcomes by origin",
  "",
  md_table(season[, .(ID, Design, Coefficient = f(b), Noise = f(placebo_rms), `90% interval` = paste0("[", f(ci90_lo), ", ", f(ci90_hi), "]"), `Placebo-rank p` = f(ri_p))]),
  "",
  "A negative coefficient means the cost cut raised the outcome (the exposure is negative).",
  "",
  "## Route B: implied pass-through from the supply response",
  "",
  entry("B2", "estimate")$formula,
  "",
  md_table(b2[variant == "E_main", .(Source = source, `Demand elasticity (abs.)` = f(abs_demand_elasticity), `Supply elasticity` = f(supply_elasticity), `90% interval` = paste0("[", f(supply_ci90_lo), ", ", f(supply_ci90_hi), "]"), `Implied pass-through` = f(rho), `Upper 90% bound` = f(rho_ci90_hi))]),
  "",
  "The demand elasticities are a grid, not sourced values. No published elasticity has been verified in this work.",
  "",
  "## Summary by tier",
  "",
  md_table(tier_rows),
  "",
  "## What these results support",
  "",
  if (any_powered) {
    "- At least one direct price design is powered; see its verdict above."
  } else {
    sprintf("- No direct price design is powered. The best one (%s) has a power ratio of %s against a threshold of %s, so its estimate cannot separate zero from full pass-through.", max_power$id, f(max_power$power_ratio), f(POWER_THRESHOLD, 0))
  },
  sprintf("- The bound holds whatever the estimates show: full pass-through moves the average farm-gate price by %s%% (main cost share) and at most %s%% if every hired worker were repriced.", f(agg[["E_main"]]), f(agg[["E_cap"]])),
  sprintf("- The indirect route gives a supply elasticity of %s with a 90%% interval of [%s, %s] from monthly origin shipments.", f(ind$supply_elasticity[1]), f(ind$supply_ci90_lo[1]), f(ind$supply_ci90_hi[1])),
  ""
)
writeLines(unlist(lines), file.path(PX_HOME, "REPORT.md"))
cat(sprintf("[synthesis] wrote %s\n", file.path(PX_HOME, "REPORT.md")))
