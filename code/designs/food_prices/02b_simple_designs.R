# Purpose: Estimate six clean, transparent, zero-shift-share identification
# designs (S1-S6, including cross-crop comparisons) around the October 2, 2025
# AEWR IFR cut, plus annual pre-trend event studies and nonparametric 4-bin /
# pure-US quartile dose-response audits reconciling continuous subnational Col. 3.
# Inputs: data/processed/food_prices/*.parquet,
#         data/intermediate/ams_terminal_market_sku_weekly.parquet,
#         data/intermediate/bls_cpi_food_prices.parquet,
#         data/intermediate/bls_ppi_food_prices.parquet,
#         code/designs/food_prices/sources/crop_crosswalk.csv
# Outputs: outputs/tables/food_prices/simple_designs_{estimates,event_studies,binscatter}.csv

source("code/paths.R")

suppressPackageStartupMessages({
  library(arrow)
  library(data.table)
  library(fixest)
})

setFixest_notes(FALSE)

int_dir <- path_int()
proc_dir <- path_processed("food_prices")
out_dir <- path_tables("food_prices")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

END_YM <- 202611L

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
safe_feols <- function(fml, data, cluster, weights = NULL) {
  tryCatch(
    {
      if (is.null(weights)) {
        feols(fml, data = data, cluster = cluster)
      } else {
        feols(fml, data = data, cluster = cluster, weights = weights)
      }
    },
    error = function(e) {
      message("feols skipped: ", conditionMessage(e))
      NULL
    }
  )
}

add_est_row <- function(rows, fit, coef_name, meta, fs_fit = NULL, fs_coef = coef_name) {
  if (is.null(fit)) return(rows)
  ct <- coeftable(fit)
  if (!(coef_name %in% rownames(ct))) return(rows)
  b <- unname(ct[coef_name, "Estimate"])
  se_val <- unname(ct[coef_name, "Std. Error"])
  tv <- unname(ct[coef_name, "t value"])
  pv <- unname(ct[coef_name, "Pr(>|t|)"])
  fs_val <- NA_real_
  imp_e <- NA_real_
  imp_se <- NA_real_
  if (!is.null(fs_fit)) {
    fs_ct <- coeftable(fs_fit)
    if (fs_coef %in% rownames(fs_ct)) {
      fs_val <- unname(fs_ct[fs_coef, "Estimate"])
      if (is.finite(fs_val) && abs(fs_val) > 1e-6) {
        imp_e <- b / fs_val
        imp_se <- se_val / abs(fs_val)
      }
    }
  } else if (meta$estimand_type == "continuous_elasticity") {
    fs_val <- 1.0
    imp_e <- b
    imp_se <- se_val
  }
  n_cl <- tryCatch(
    {
      g <- fit$cov.scaled
      attr_n <- attr(fit$cov.scaled, "G")
      if (!is.null(attr_n)) as.integer(attr_n[1]) else NA_integer_
    },
    error = function(e) NA_integer_
  )
  rows[[length(rows) + 1L]] <- c(
    meta,
    list(
      estimate = b,
      se = se_val,
      t_stat = tv,
      p_value = pv,
      ci95_lo = b - 1.96 * se_val,
      ci95_hi = b + 1.96 * se_val,
      first_stage_dlog_w = fs_val,
      implied_elasticity = imp_e,
      implied_se = imp_se,
      n_obs = as.integer(fit$nobs),
      n_clusters = n_cl,
      r2_within = tryCatch(unname(fitstat(fit, "wr2")[[1]]), error = function(e) NA_real_)
    )
  )
  rows
}

extract_yearly_es <- function(fit, design_id, label, periods_all, ref_code = 2025L) {
  ct <- coeftable(fit)
  rn <- rownames(ct)
  out <- list()
  for (pcode in periods_all) {
    plbl <- if (pcode == 2025L) {
      "2025 (Jan-Sep)"
    } else if (pcode == 20255L) {
      "2025 Q4"
    } else if (pcode == 2026L) {
      "2026 (Jan-Nov)"
    } else {
      as.character(pcode)
    }
    if (pcode == ref_code) {
      out[[length(out) + 1L]] <- list(
        design_id = design_id, label = label, period_code = as.integer(pcode),
        period_label = plbl, estimate = 0.0, se = 0.0, p_value = NA_real_,
        ci95_lo = 0.0, ci95_hi = 0.0, n_obs = as.integer(fit$nobs)
      )
      next
    }
    pat <- paste0("::", pcode, ":")
    idx <- which(grepl(pat, rn, fixed = TRUE))
    if (length(idx) == 0L) next
    b <- unname(ct[idx[1], "Estimate"])
    s <- unname(ct[idx[1], "Std. Error"])
    pv <- unname(ct[idx[1], "Pr(>|t|)"])
    out[[length(out) + 1L]] <- list(
      design_id = design_id, label = label, period_code = as.integer(pcode),
      period_label = plbl, estimate = b, se = s, p_value = pv,
      ci95_lo = b - 1.96 * s, ci95_hi = b + 1.96 * s, n_obs = as.integer(fit$nobs)
    )
  }
  out
}

# ---------------------------------------------------------------------------
# Load shared inputs
# ---------------------------------------------------------------------------
shocks <- as.data.table(read_parquet(file.path(proc_dir, "state_oct25_shocks.parquet")))
cs <- as.data.table(read_parquet(file.path(proc_dir, "crop_h2a_cost_shares.parquet")))
exp_cm <- as.data.table(read_parquet(file.path(proc_dir, "exposure_crop_month.parquet")))
xwalk <- fread("code/designs/food_prices/sources/crop_crosswalk.csv")

ams_map_list <- list()
for (i in seq_len(nrow(xwalk))) {
  toks <- trimws(strsplit(xwalk$ams_commodities[i], "|", fixed = TRUE)[[1]])
  toks <- toks[nzchar(toks)]
  for (tk in toks) {
    ams_map_list[[length(ams_map_list) + 1L]] <- list(
      commodity = tk,
      canonical_crop = xwalk$canonical_crop[i],
      crop_class = xwalk$crop_class[i]
    )
  }
}
ams_map <- unique(rbindlist(ams_map_list), by = "commodity")

fob <- as.data.table(read_parquet(file.path(proc_dir, "panel_fob_sku_monthly.parquet")))
fob[, ym := year * 100L + month]
fob <- fob[ym <= END_YM]
fob[, `:=`(
  post = as.integer(ym >= 202510L),
  unit_id = paste(canonical_crop, district_raw, origin_geo_type, sku_key, sep = "::")
)]

tm <- as.data.table(read_parquet(file.path(proc_dir, "panel_terminal_hub_sku_monthly.parquet")))
tm[, ym := year * 100L + month]
tm <- tm[ym <= END_YM]
tm[, `:=`(
  post = as.integer(ym >= 202510L),
  unit_id = paste(hub_city, canonical_crop, sku_key, sep = "::")
)]

rt_all <- as.data.table(read_parquet(file.path(proc_dir, "panel_retail_sku_region_monthly.parquet")))
rt_all[, ym := year * 100L + month]
rt_all <- rt_all[ym <= END_YM]
rt_all[, `:=`(
  post = as.integer(ym >= 202510L),
  unit_id = paste(region, canonical_crop, sku_key, sep = "::")
)]
rt_nat <- rt_all[is_national == TRUE]
rt_reg <- rt_all[is_contiguous_region == TRUE]

est_rows <- list()
es_rows <- list()
bin_rows <- list()

# ===========================================================================
# DESIGN S1: EXACT SAME-HUB, SAME-CROP, SAME-MONTH ORIGIN-PAIR DiD
# (AMS Terminal Market raw origin quotes — ZERO shift-share weights!)
# ===========================================================================
tm_raw <- as.data.table(read_parquet(
  file.path(int_dir, "ams_terminal_market_sku_weekly.parquet"),
  col_select = c(
    "year", "month", "hub_city", "is_balanced_core_hub", "origin_geo_type",
    "state_fips", "is_import", "commodity", "sku_key", "n_quotes", "mean_log_price"
  )
))
tm_raw[, ym := year * 100L + month]
tm_raw <- tm_raw[
  year >= 2022L & ym <= END_YM &
    is_balanced_core_hub == TRUE &
    origin_geo_type %in% c("us_single_state", "foreign_import")
]
tm_raw <- merge(tm_raw, ams_map, by = "commodity", all = FALSE)
tm_raw <- merge(tm_raw, shocks[, .(state_fips, dlog_w_us_s1, dlog_w_h2a_s1)], by = "state_fips", all.x = TRUE)
tm_raw <- merge(tm_raw, cs[, .(canonical_crop, is_high_direct_h2a_crop)], by = "canonical_crop", all.x = TRUE)
tm_raw[is_import == TRUE, `:=`(dlog_w_us_s1 = 0.0, dlog_w_h2a_s1 = 0.0)]
tm_raw <- tm_raw[!is.na(dlog_w_us_s1) & crop_class %in% c("hand_harvested", "import_placebo")]

s1 <- tm_raw[, .(
  mean_log_price = sum(mean_log_price * n_quotes) / sum(n_quotes),
  n_quotes = sum(n_quotes)
), by = .(
  year, month, ym, hub_city, canonical_crop, crop_class, is_high_direct_h2a_crop,
  sku_key, origin_geo_type, state_fips, is_import, dlog_w_us_s1, dlog_w_h2a_s1
)]
s1[, `:=`(
  post = as.integer(ym >= 202510L),
  origin_id = ifelse(is_import, "IMPORT", state_fips),
  is_deep_cut_us = as.integer(!is_import & dlog_w_us_s1 <= -0.18),
  treat_bin = as.integer(ym >= 202510L) * as.integer(!is_import & dlog_w_us_s1 <= -0.18),
  treat_cont = as.integer(ym >= 202510L) * dlog_w_us_s1
)]
s1[, `:=`(
  orig_unit = paste(hub_city, canonical_crop, sku_key, origin_id, sep = "::"),
  hub_crop_ym = paste(hub_city, canonical_crop, ym, sep = "::"),
  hub_crop_sku_ym = paste(hub_city, canonical_crop, sku_key, ym, sep = "::")
)]

s1_us <- s1[is_import == FALSE]
s1_us_24 <- s1_us[year >= 2024L]
s1_us_hi <- s1_us[is_high_direct_h2a_crop == TRUE]

# Binary US-only: Deep-Cut states (<= -18%) vs Censored states (> -18%)
fit_s1_bin <- safe_feols(mean_log_price ~ treat_bin | orig_unit^month + hub_crop_ym, s1_us, ~canonical_crop, ~n_quotes)
fs_s1_bin <- safe_feols(treat_cont ~ treat_bin | orig_unit^month + hub_crop_ym, s1_us, ~canonical_crop, ~n_quotes)
est_rows <- add_est_row(est_rows, fit_s1_bin, "treat_bin", list(
  design_group = "S1_origin_pair", design_id = "S1_us_only_binary_22_26",
  label = "S1: Same-Hub Origin Pair (Deep-Cut vs Censored US)",
  tier = "ams_terminal_origin", window = "2022_2026", estimand_type = "binary_did",
  notes = "US single-state origins; Hub x Crop x YM + OrigUnit x Month FE"
), fs_fit = fs_s1_bin)

fit_s1_bin24 <- safe_feols(mean_log_price ~ treat_bin | orig_unit^month + hub_crop_ym, s1_us_24, ~canonical_crop, ~n_quotes)
fs_s1_bin24 <- safe_feols(treat_cont ~ treat_bin | orig_unit^month + hub_crop_ym, s1_us_24, ~canonical_crop, ~n_quotes)
est_rows <- add_est_row(est_rows, fit_s1_bin24, "treat_bin", list(
  design_group = "S1_origin_pair", design_id = "S1_us_only_binary_24_26",
  label = "S1: Same-Hub Origin Pair (Deep-Cut vs Censored US, 2024-26)",
  tier = "ams_terminal_origin", window = "2024_2026", estimand_type = "binary_did",
  notes = "Tight 2024-2026 window; US single-state origins"
), fs_fit = fs_s1_bin24)

fit_s1_bin_hi <- safe_feols(mean_log_price ~ treat_bin | orig_unit^month + hub_crop_ym, s1_us_hi, ~canonical_crop, ~n_quotes)
fs_s1_bin_hi <- safe_feols(treat_cont ~ treat_bin | orig_unit^month + hub_crop_ym, s1_us_hi, ~canonical_crop, ~n_quotes)
est_rows <- add_est_row(est_rows, fit_s1_bin_hi, "treat_bin", list(
  design_group = "S1_origin_pair", design_id = "S1_us_only_binary_high_h2a",
  label = "S1: Same-Hub Origin Pair (Deep-Cut vs Censored, High-H2A US)",
  tier = "ams_terminal_origin", window = "2022_2026", estimand_type = "binary_did",
  notes = "Top 22 direct H-2A crops; US single-state origins"
), fs_fit = fs_s1_bin_hi)

# Continuous origin-pair specifications
for (cfg in list(
  list(id = "S1_us_only_cont_22_26", lbl = "S1: Same-Hub Origin Pair Cont. (US-Only, Hub x Crop x YM)", dt = s1_us, fml = mean_log_price ~ treat_cont | orig_unit^month + hub_crop_ym, notes = "US single-state origins"),
  list(id = "S1_us_only_cont_sku_22_26", lbl = "S1: Same-Hub Origin Pair Cont. (US-Only, Exact SKU Match)", dt = s1_us, fml = mean_log_price ~ treat_cont | orig_unit^month + hub_crop_sku_ym, notes = "Exact Hub x Crop x SKU x YM FE; US single-state origins"),
  list(id = "S1_all_origin_cont_22_26", lbl = "S1: Same-Hub Origin Pair Cont. (US + Imports, Hub x Crop x YM)", dt = s1, fml = mean_log_price ~ treat_cont | orig_unit^month + hub_crop_ym, notes = "US single-state + Foreign import origins (import shock = 0)"),
  list(id = "S1_all_origin_cont_sku_22_26", lbl = "S1: Same-Hub Origin Pair Cont. (US + Imports, Exact SKU)", dt = s1, fml = mean_log_price ~ treat_cont | orig_unit^month + hub_crop_sku_ym, notes = "Exact Hub x Crop x SKU x YM FE; US + Imports"),
  list(id = "S1_all_origin_high_h2a_22_26", lbl = "S1: Same-Hub Origin Pair Cont. (US + Imports, High-H2A)", dt = s1[is_high_direct_h2a_crop == TRUE], fml = mean_log_price ~ treat_cont | orig_unit^month + hub_crop_ym, notes = "Top 22 direct H-2A crops; US + Imports")
)) {
  ft <- safe_feols(cfg$fml, cfg$dt, ~canonical_crop, ~n_quotes)
  est_rows <- add_est_row(est_rows, ft, "treat_cont", list(
    design_group = "S1_origin_pair", design_id = cfg$id, label = cfg$lbl,
    tier = "ams_terminal_origin", window = "2022_2026",
    estimand_type = "continuous_elasticity", notes = cfg$notes
  ))
}

# Yearly event study for S1 US-only binary
s1_us[, yr_f := ifelse(ym >= 202510L & year == 2025L, 20255L, year)]
fit_s1_es <- safe_feols(mean_log_price ~ i(yr_f, is_deep_cut_us, ref = 2025) | orig_unit^month + hub_crop_ym, s1_us, ~canonical_crop, ~n_quotes)
es_rows <- c(es_rows, extract_yearly_es(fit_s1_es, "S1_us_only_binary", "S1: Same-Hub Origin Pair (Deep-Cut vs Censored US)", c(2022L, 2023L, 2024L, 2025L, 20255L, 2026L)))

# ===========================================================================
# DESIGN S2: SIMPLE BINARY 2x2 DiD (DEEP-CUT US CROPS vs PURE IMPORT PLACEBOS)
# ===========================================================================
crop_ann <- exp_cm[, .(ann_us = mean(us_share_19_24), ann_cut = mean(dlog_w_us_s1)), by = .(canonical_crop, crop_class)]
deep_us_crops <- crop_ann[crop_class == "hand_harvested" & ann_us >= 0.65 & ann_cut <= -0.11]$canonical_crop
imp_ctrl_crops <- crop_ann[crop_class == "import_placebo"]$canonical_crop
message(sprintf("[02b] S2 Deep-US crops (%d): %s", length(deep_us_crops), paste(sort(deep_us_crops), collapse = ", ")))
message(sprintf("[02b] S2 Import placebos (%d): %s", length(imp_ctrl_crops), paste(sort(imp_ctrl_crops), collapse = ", ")))

for (cfg in list(
  list(id = "S2_fob_22_26", lbl = "S2: Binary 2x2 Deep-US vs Imports (AMS FOB, 2022-26)", tier = "ams_fob", win = "2022_2026", yr = 2022L, dt = fob, wt = ~n_quotes),
  list(id = "S2_fob_24_26", lbl = "S2: Binary 2x2 Deep-US vs Imports (AMS FOB, 2024-26)", tier = "ams_fob", win = "2024_2026", yr = 2024L, dt = fob, wt = ~n_quotes),
  list(id = "S2_terminal_22_26", lbl = "S2: Binary 2x2 Deep-US vs Imports (AMS Terminal, 2022-26)", tier = "ams_terminal", win = "2022_2026", yr = 2022L, dt = tm, wt = ~n_quotes),
  list(id = "S2_terminal_24_26", lbl = "S2: Binary 2x2 Deep-US vs Imports (AMS Terminal, 2024-26)", tier = "ams_terminal", win = "2024_2026", yr = 2024L, dt = tm, wt = ~n_quotes),
  list(id = "S2_retail_nat_22_26", lbl = "S2: Binary 2x2 Deep-US vs Imports (AMS Retail Nat, 2022-26)", tier = "ams_retail_price", win = "2022_2026", yr = 2022L, dt = rt_nat, wt = ~total_store_ads),
  list(id = "S2_retail_nat_24_26", lbl = "S2: Binary 2x2 Deep-US vs Imports (AMS Retail Nat, 2024-26)", tier = "ams_retail_price", win = "2024_2026", yr = 2024L, dt = rt_nat, wt = ~total_store_ads)
)) {
  d2 <- copy(cfg$dt[year >= cfg$yr & canonical_crop %in% c(deep_us_crops, imp_ctrl_crops)])
  d2[, `:=`(
    is_deep_us = as.integer(canonical_crop %in% deep_us_crops),
    treat_bin = post * as.integer(canonical_crop %in% deep_us_crops),
    treat_cont = post * dlog_w_us_s1
  )]
  ft <- safe_feols(mean_log_price ~ treat_bin | unit_id^month + ym, d2, ~canonical_crop, cfg$wt)
  fs <- safe_feols(treat_cont ~ treat_bin | unit_id^month + ym, d2, ~canonical_crop, cfg$wt)
  est_rows <- add_est_row(est_rows, ft, "treat_bin", list(
    design_group = "S2_binary_crops", design_id = cfg$id, label = cfg$lbl,
    tier = cfg$tier, window = cfg$win, estimand_type = "binary_did",
    notes = sprintf("%d Deep-US hand-harvested crops (>=65%% US, cut <=-11%%) vs %d pure import placebos", length(deep_us_crops), length(imp_ctrl_crops))
  ), fs_fit = fs)

  if (cfg$id %in% c("S2_terminal_22_26", "S2_retail_nat_22_26")) {
    d2[, yr_f := ifelse(ym >= 202510L & year == 2025L, 20255L, year)]
    ft_es <- safe_feols(mean_log_price ~ i(yr_f, is_deep_us, ref = 2025) | unit_id^month + ym, d2, ~canonical_crop, cfg$wt)
    es_rows <- c(es_rows, extract_yearly_es(ft_es, sub("_22_26$", "_2x2", cfg$id), cfg$lbl, c(2022L, 2023L, 2024L, 2025L, 20255L, 2026L)))
  }
}

# ===========================================================================
# DESIGN S3: SIMPLE BINARY EAST-VS-WEST x REGIONAL-SUMMER-CROP TRIPLE-DIFF
# (Zero shift-share weights!)
# ===========================================================================
regional_east_crops <- c(
  "Tomatoes", "Squash", "Cucumbers", "Watermelons", "Blueberries",
  "Peaches", "Corn_Sweet", "Beans_Green", "Peppers_Bell", "Cabbage",
  "Greens_Leafy", "Sweet_Potatoes", "Apples", "Eggplant"
)
national_ctrl_crops <- c(
  "Bananas", "Limes", "Mangoes", "Pineapples", "Papaya", "Plantains",
  "Avocados", "Lettuce", "Celery", "Broccoli", "Cauliflower", "Grapes", "Strawberries"
)
hi_h2a_crops <- cs[is_high_direct_h2a_crop == TRUE]$canonical_crop

tm_s3_base <- copy(tm[year >= 2022L & crop_class %in% c("hand_harvested", "import_placebo")])
tm_s3_base[, `:=`(
  is_east = as.integer(hub_city %in% c("Atlanta", "Columbia", "Miami", "Baltimore", "Philadelphia", "Bronx", "Everett", "Chicago", "Detroit")),
  is_se = as.integer(hub_city %in% c("Atlanta", "Columbia", "Miami")),
  is_reg_crop = as.integer(canonical_crop %in% regional_east_crops),
  is_summer = as.integer(month %in% 5L:10L)
)]
tm_s3 <- tm_s3_base[canonical_crop %in% c(regional_east_crops, national_ctrl_crops)]

for (cfg in list(
  list(id = "S3_terminal_east_allmo_22_26", lbl = "S3: Binary DDD East vs LA x RegCrop (Terminal, All Mo)", dt = tm_s3, expr_bin = "post * is_east * is_reg_crop", fml_fe = "unit_id^month + canonical_crop^ym + hub_city^ym", notes = "9 East/SE/MW hubs vs LA; 14 regional vs 13 national crops"),
  list(id = "S3_terminal_east_summer_22_26", lbl = "S3: Binary DDD East vs LA x RegCrop (Terminal, Summer)", dt = tm_s3[is_summer == 1L], expr_bin = "post * is_east * is_reg_crop", fml_fe = "unit_id^month + canonical_crop^ym + hub_city^ym", notes = "May-Oct summer harvest months"),
  list(id = "S3_terminal_east_winter_22_26", lbl = "S3: Binary DDD East vs LA x RegCrop (Terminal, Winter Placebo)", dt = tm_s3[is_summer == 0L], expr_bin = "post * is_east * is_reg_crop", fml_fe = "unit_id^month + canonical_crop^ym + hub_city^ym", notes = "Nov-Apr off-season placebo months"),
  list(id = "S3_terminal_se_summer_22_26", lbl = "S3: Binary DDD SE (ATL/COL/MIA) vs LA x RegCrop (Summer)", dt = tm_s3[hub_city %in% c("Atlanta", "Columbia", "Miami", "Los Angeles") & is_summer == 1L], expr_bin = "post * is_se * is_reg_crop", fml_fe = "unit_id^month + canonical_crop^ym + hub_city^ym", notes = "Deep-cut Southeast hubs vs Los Angeles in May-Oct"),
  list(id = "S3_terminal_east_high_h2a_summer", lbl = "S3: Binary DDD East vs LA x High-H2A RegCrop (Summer)", dt = tm_s3[is_summer == 1L & (canonical_crop %in% intersect(regional_east_crops, hi_h2a_crops) | canonical_crop %in% national_ctrl_crops)], expr_bin = "post * is_east * is_reg_crop", fml_fe = "unit_id^month + canonical_crop^ym + hub_city^ym", notes = "High Direct H-2A regional summer crops vs national controls"),
  list(id = "S3_terminal_east_summer_regonly", lbl = "S3: Binary DDD East x Summer x Post (Regional Crops Only)", dt = tm_s3_base[canonical_crop %in% regional_east_crops], expr_bin = "post * is_east * is_summer", fml_fe = "unit_id^month + canonical_crop^ym + hub_city^year", notes = "Regional crops only; Hub x Year + Crop x YM FE")
)) {
  d3 <- copy(cfg$dt)
  d3[, treat_bin := eval(parse(text = cfg$expr_bin))]
  d3[, treat_cont := post * dest_dlog_w_us_s1]
  ft <- safe_feols(as.formula(paste0("mean_log_price ~ treat_bin | ", cfg$fml_fe)), d3, ~canonical_crop, ~n_quotes)
  fs <- safe_feols(as.formula(paste0("treat_cont ~ treat_bin | ", cfg$fml_fe)), d3, ~canonical_crop, ~n_quotes)
  est_rows <- add_est_row(est_rows, ft, "treat_bin", list(
    design_group = "S3_binary_ddd_geo", design_id = cfg$id, label = cfg$lbl,
    tier = "ams_terminal", window = "2022_2026", estimand_type = "binary_ddd",
    notes = cfg$notes
  ), fs_fit = fs)
}

# Yearly event study for S3 Terminal East vs LA Summer
tm_s3_sum <- copy(tm_s3[is_summer == 1L])
tm_s3_sum[, `:=`(
  yr_f = ifelse(ym >= 202510L & year == 2025L, 20255L, year),
  e_reg = is_east * is_reg_crop
)]
fit_s3_es <- safe_feols(mean_log_price ~ i(yr_f, e_reg, ref = 2025) | unit_id^month + canonical_crop^ym + hub_city^ym, tm_s3_sum, ~canonical_crop, ~n_quotes)
es_rows <- c(es_rows, extract_yearly_es(fit_s3_es, "S3_terminal_east_summer", "S3: Terminal DDD East vs LA x RegCrop (Summer)", c(2022L, 2023L, 2024L, 2025L, 20255L, 2026L)))

# Retail FVWRETAIL S3
rt_s3_base <- copy(rt_reg[year >= 2022L & crop_class %in% c("hand_harvested", "import_placebo") &
                          region %in% c("Southeast", "Northeast", "Midwest", "Southwest", "Northwest")])
rt_s3_base[, `:=`(
  is_east = as.integer(region %in% c("Southeast", "Northeast", "Midwest")),
  is_se = as.integer(region == "Southeast"),
  is_reg_crop = as.integer(canonical_crop %in% regional_east_crops),
  is_summer = as.integer(month %in% 5L:10L)
)]
rt_s3 <- rt_s3_base[canonical_crop %in% c(regional_east_crops, national_ctrl_crops)]

for (cfg in list(
  list(id = "S3_retail_east_allmo_22_26", lbl = "S3: Binary DDD East vs West x RegCrop (Retail, All Mo)", dt = rt_s3, expr_bin = "post * is_east * is_reg_crop", fml_fe = "unit_id^month + canonical_crop^ym + region^ym", notes = "SE/NE/MW vs SW/NW; 14 regional vs 13 national crops"),
  list(id = "S3_retail_east_summer_22_26", lbl = "S3: Binary DDD East vs West x RegCrop (Retail, Summer)", dt = rt_s3[is_summer == 1L], expr_bin = "post * is_east * is_reg_crop", fml_fe = "unit_id^month + canonical_crop^ym + region^ym", notes = "May-Oct summer harvest months"),
  list(id = "S3_retail_se_summer_22_26", lbl = "S3: Binary DDD SE vs SW/NW x RegCrop (Retail, Summer)", dt = rt_s3[region %in% c("Southeast", "Southwest", "Northwest") & is_summer == 1L], expr_bin = "post * is_se * is_reg_crop", fml_fe = "unit_id^month + canonical_crop^ym + region^ym", notes = "Southeast vs Southwest/Northwest in May-Oct"),
  list(id = "S3_retail_east_summer_regonly", lbl = "S3: Binary DDD East x Summer x Post (Retail, RegCrops Only)", dt = rt_s3_base[canonical_crop %in% regional_east_crops], expr_bin = "post * is_east * is_summer", fml_fe = "unit_id^month + canonical_crop^ym + region^year", notes = "Regional crops only; Region x Year + Crop x YM FE")
)) {
  d3 <- copy(cfg$dt)
  d3[, treat_bin := eval(parse(text = cfg$expr_bin))]
  d3[, treat_cont := post * dest_dlog_w_us_s1]
  ft <- safe_feols(as.formula(paste0("mean_log_price ~ treat_bin | ", cfg$fml_fe)), d3, ~canonical_crop, ~total_store_ads)
  fs <- safe_feols(as.formula(paste0("treat_cont ~ treat_bin | ", cfg$fml_fe)), d3, ~canonical_crop, ~total_store_ads)
  est_rows <- add_est_row(est_rows, ft, "treat_bin", list(
    design_group = "S3_binary_ddd_geo", design_id = cfg$id, label = cfg$lbl,
    tier = "ams_retail_price_reg", window = "2022_2026", estimand_type = "binary_ddd",
    notes = cfg$notes
  ), fs_fit = fs)
}

# ===========================================================================
# DESIGN S4: SIMPLE BINARY WITHIN-CROP SEASON-SWITCHING DiD
# (14 Hand-Harvested Crops switching between US >= 65% and Import <= 35%)
# ===========================================================================
switch_crops <- exp_cm[crop_class == "hand_harvested", .(
  n_us = sum(us_share_19_24 >= 0.65),
  n_imp = sum(us_share_19_24 <= 0.35)
), by = canonical_crop][n_us >= 2L & n_imp >= 2L]$canonical_crop
message(sprintf("[02b] S4 Season-switching crops (%d): %s", length(switch_crops), paste(sort(switch_crops), collapse = ", ")))

for (cfg in list(
  list(id = "S4_fob_22_26", lbl = "S4: Binary Season-Switching DiD (AMS FOB, 2022-26)", tier = "ams_fob", win = "2022_2026", yr = 2022L, dt = fob, wt = ~n_quotes),
  list(id = "S4_fob_24_26", lbl = "S4: Binary Season-Switching DiD (AMS FOB, 2024-26)", tier = "ams_fob", win = "2024_2026", yr = 2024L, dt = fob, wt = ~n_quotes),
  list(id = "S4_terminal_22_26", lbl = "S4: Binary Season-Switching DiD (AMS Terminal, 2022-26)", tier = "ams_terminal", win = "2022_2026", yr = 2022L, dt = tm, wt = ~n_quotes),
  list(id = "S4_terminal_24_26", lbl = "S4: Binary Season-Switching DiD (AMS Terminal, 2024-26)", tier = "ams_terminal", win = "2024_2026", yr = 2024L, dt = tm, wt = ~n_quotes),
  list(id = "S4_retail_nat_22_26", lbl = "S4: Binary Season-Switching DiD (AMS Retail Nat, 2022-26)", tier = "ams_retail_price", win = "2022_2026", yr = 2022L, dt = rt_nat, wt = ~total_store_ads),
  list(id = "S4_retail_nat_24_26", lbl = "S4: Binary Season-Switching DiD (AMS Retail Nat, 2024-26)", tier = "ams_retail_price", win = "2024_2026", yr = 2024L, dt = rt_nat, wt = ~total_store_ads)
)) {
  d4 <- copy(cfg$dt[year >= cfg$yr & canonical_crop %in% switch_crops & (us_share_19_24 >= 0.65 | us_share_19_24 <= 0.35)])
  d4[, `:=`(
    is_us_season = as.integer(us_share_19_24 >= 0.65),
    treat_bin = post * as.integer(us_share_19_24 >= 0.65),
    treat_cont = post * dlog_w_us_s1
  )]
  ft <- safe_feols(mean_log_price ~ treat_bin | unit_id^month + ym + canonical_crop^year, d4, ~canonical_crop, cfg$wt)
  fs <- safe_feols(treat_cont ~ treat_bin | unit_id^month + ym + canonical_crop^year, d4, ~canonical_crop, cfg$wt)
  est_rows <- add_est_row(est_rows, ft, "treat_bin", list(
    design_group = "S4_season_switch", design_id = cfg$id, label = cfg$lbl,
    tier = cfg$tier, window = cfg$win, estimand_type = "binary_did",
    notes = sprintf("%d switching crops (US harvest >=65%% vs Import <=35%%); + Crop x Year FE", length(switch_crops))
  ), fs_fit = fs)
}

# Yearly event study 2019-2026 for S4 Retail National (audits 2022-23 pre-trend spike!)
d4_rt_es <- copy(rt_nat[year >= 2019L & canonical_crop %in% switch_crops & (us_share_19_24 >= 0.65 | us_share_19_24 <= 0.35)])
d4_rt_es[, `:=`(
  is_us_season = as.integer(us_share_19_24 >= 0.65),
  yr_f = ifelse(ym >= 202510L & year == 2025L, 20255L, year)
)]
fit_s4_es <- safe_feols(mean_log_price ~ i(yr_f, is_us_season, ref = 2025) | unit_id^month + ym + canonical_crop^year, d4_rt_es, ~canonical_crop, ~total_store_ads)
es_rows <- c(es_rows, extract_yearly_es(fit_s4_es, "S4_retail_nat_season", "S4: Retail Nat Season-Switching DiD (US vs Import Months)", c(2019L:2025L, 20255L, 2026L)))

# ===========================================================================
# DESIGN S5: PURE OFFICIAL BLS CPI-U REGIONAL, DIVISION & 23-MSA TRIPLE-DIFF
# (SAF113 Produce vs Non-Produce Food-at-Home — ZERO AMS DATA!)
# ===========================================================================
cpi_raw <- as.data.table(read_parquet(file.path(int_dir, "bls_cpi_food_prices.parquet")))
cpi_raw <- cpi_raw[
  year >= 2019L & !is_annual_avg & !is.na(value) & value > 0 &
    (year * 100L + month) <= END_YM &
    item_code %in% c("SAF113", "SAF111", "SAF112", "SEFJ", "SAF114", "SAF115")
]
cpi_raw[, `:=`(
  ym = year * 100L + month,
  log_p = log(value),
  post = as.integer(year * 100L + month >= 202510L),
  is_produce = as.integer(item_code == "SAF113"),
  is_summer = as.integer(month %in% 5L:10L)
)]

# 4 Census Regions (0100 NE, 0200 MW, 0300 South, 0400 West)
cpi_r4 <- copy(cpi_raw[area_or_group_code %in% c("0100", "0200", "0300", "0400")])
cpi_r4[, `:=`(
  is_nonwest = as.integer(area_or_group_code %in% c("0100", "0200", "0300")),
  is_south_mw = as.integer(area_or_group_code %in% c("0200", "0300"))
)]

# 9 Census Divisions
cpi_div <- copy(cpi_raw[area_or_group_code %in% c("0110", "0120", "0230", "0240", "0350", "0360", "0370", "0480", "0490")])
cpi_div[, is_deep_cut_div := as.integer(area_or_group_code %in% c("0350", "0360", "0370", "0230", "0240"))]

# 23 MSAs (S1* NE, S2* MW, S3* South, S4* West)
cpi_msa <- copy(cpi_raw[grepl("^S", area_or_group_code)])
cpi_msa[, `:=`(
  is_nonwest = as.integer(!grepl("^S4", area_or_group_code)),
  is_south_mw = as.integer(grepl("^S[23]", area_or_group_code))
)]
message(sprintf("[02b] S5 BLS CPI-U MSAs: %d areas", uniqueN(cpi_msa$area_or_group_code)))

for (cfg in list(
  list(id = "S5_bls_4reg_nonwest_22_26", lbl = "S5: BLS CPI-U 4-Region DDD (NonWest vs West x Produce, 2022-26)", tier = "bls_cpi_4reg", win = "2022_2026", dt = cpi_r4[year >= 2022L], expr = "post * is_nonwest * is_produce", cl = ~series_id, notes = "CONFOUNDED by 2019-2026 West-Coast produce inflation trend; see event study"),
  list(id = "S5_bls_4reg_southmw_22_26", lbl = "S5: BLS CPI-U 4-Region DDD (South/MW vs West x Produce, 2022-26)", tier = "bls_cpi_4reg", win = "2022_2026", dt = cpi_r4[year >= 2022L & area_or_group_code %in% c("0200", "0300", "0400")], expr = "post * is_south_mw * is_produce", cl = ~series_id, notes = "Same West-Coast pre-trend confound"),
  list(id = "S5_bls_4reg_nonwest_24_26", lbl = "S5: BLS CPI-U 4-Region DDD (NonWest vs West x Produce, 2024-26)", tier = "bls_cpi_4reg", win = "2024_2026", dt = cpi_r4[year >= 2024L], expr = "post * is_nonwest * is_produce", cl = ~series_id, notes = "Tight window; still reflects West-Coast CPI trend"),
  list(id = "S5_bls_9div_southmw_22_26", lbl = "S5: BLS CPI-U 9-Div DDD (South/MW Divs vs Pacific x Produce)", tier = "bls_cpi_9div", win = "2022_2026", dt = cpi_div[year >= 2022L & area_or_group_code %in% c("0350", "0360", "0370", "0230", "0240", "0490")], expr = "post * is_deep_cut_div * is_produce", cl = ~area_or_group_code, notes = "Pacific division (0490) vs South/MW divisions"),
  list(id = "S5_bls_23msa_nonwest_22_26", lbl = "S5: BLS CPI-U 23-MSA DDD (NonWest vs West x Produce, 2022-26)", tier = "bls_cpi_23msa", win = "2022_2026", dt = cpi_msa[year >= 2022L], expr = "post * is_nonwest * is_produce", cl = ~area_or_group_code, notes = "23 official BLS CPI-U MSAs; clean pre-trends"),
  list(id = "S5_bls_23msa_southmw_22_26", lbl = "S5: BLS CPI-U 23-MSA DDD (South/MW vs West x Produce, 2022-26)", tier = "bls_cpi_23msa", win = "2022_2026", dt = cpi_msa[year >= 2022L & grepl("^S[234]", area_or_group_code)], expr = "post * is_south_mw * is_produce", cl = ~area_or_group_code, notes = "South/Midwest vs West MSAs"),
  list(id = "S5_bls_23msa_southmw_summer", lbl = "S5: BLS CPI-U 23-MSA DDD (South/MW vs West, Summer)", tier = "bls_cpi_23msa", win = "2022_2026", dt = cpi_msa[year >= 2022L & grepl("^S[234]", area_or_group_code) & is_summer == 1L], expr = "post * is_south_mw * is_produce", cl = ~area_or_group_code, notes = "May-Oct summer harvest months"),
  list(id = "S5_bls_23msa_nonwest_24_26", lbl = "S5: BLS CPI-U 23-MSA DDD (NonWest vs West x Produce, 2024-26)", tier = "bls_cpi_23msa", win = "2024_2026", dt = cpi_msa[year >= 2024L], expr = "post * is_nonwest * is_produce", cl = ~area_or_group_code, notes = "Tight 2024-2026 window across 23 MSAs"),
  list(id = "S5_bls_23msa_southmw_24_26", lbl = "S5: BLS CPI-U 23-MSA DDD (South/MW vs West x Produce, 2024-26)", tier = "bls_cpi_23msa", win = "2024_2026", dt = cpi_msa[year >= 2024L & grepl("^S[234]", area_or_group_code)], expr = "post * is_south_mw * is_produce", cl = ~area_or_group_code, notes = "Tight 2024-2026 window; South/MW vs West MSAs")
)) {
  d5 <- copy(cfg$dt)
  d5[, treat_bin := eval(parse(text = cfg$expr))]
  ft <- safe_feols(log_p ~ treat_bin | series_id^month + item_code^ym + area_or_group_code^ym, d5, cfg$cl)
  est_rows <- add_est_row(est_rows, ft, "treat_bin", list(
    design_group = "S5_bls_cpi_ddd", design_id = cfg$id, label = cfg$lbl,
    tier = cfg$tier, window = cfg$win, estimand_type = "binary_ddd",
    notes = cfg$notes
  ))
}

# Event studies for S5 4-Region (exposes 7-year West Coast trend) & 23-MSA (clean null!)
cpi_r4[, `:=`(yr_f = ifelse(ym >= 202510L & year == 2025L, 20255L, year), nw_prod = is_nonwest * is_produce)]
fit_r4_es <- safe_feols(log_p ~ i(yr_f, nw_prod, ref = 2025) | series_id^month + item_code^ym + area_or_group_code^ym, cpi_r4, ~series_id)
es_rows <- c(es_rows, extract_yearly_es(fit_r4_es, "S5_bls_4reg_nonwest", "S5: BLS CPI-U 4-Region DDD (NonWest vs West x Produce)", c(2019L:2025L, 20255L, 2026L)))

cpi_msa[, `:=`(yr_f = ifelse(ym >= 202510L & year == 2025L, 20255L, year), nw_prod = is_nonwest * is_produce)]
fit_msa_es <- safe_feols(log_p ~ i(yr_f, nw_prod, ref = 2025) | series_id^month + item_code^ym + area_or_group_code^ym, cpi_msa, ~area_or_group_code)
es_rows <- c(es_rows, extract_yearly_es(fit_msa_es, "S5_bls_23msa_nonwest", "S5: BLS CPI-U 23-MSA DDD (NonWest vs West x Produce)", c(2019L:2025L, 20255L, 2026L)))

# ===========================================================================
# DESIGN S6: CLEAN CROSS-CROP COMPARISONS (NO IMPORT PLACEBOS)
# (a) Pure U.S.-state AEWR cut across 43 hand-harvested crops (strips out imports)
# (b) High vs Low Direct H-2A U.S. Produce (43 hand crops; note filing-string caveat)
# (c) Hand-Harvested (43) vs Mechanized Produce (3) in 2024-2026
# (d) Official BLS PPI Farm Gate: Fresh Produce (011) vs Grains / Oilseeds / Non-Produce Farm
# ===========================================================================
exp_cm_cond <- copy(exp_cm)
exp_cm_cond[, us_cond_cut := ifelse(us_share_19_24 > 0.05, dlog_w_us_s1 / us_share_19_24, NA_real_)]
ann_hand <- exp_cm_cond[crop_class == "hand_harvested", .(
  ann_us = mean(us_share_19_24),
  ann_raw_dose = mean(dlog_w_us_s1),
  ann_us_cond_cut = weighted.mean(us_cond_cut, us_share_19_24, na.rm = TRUE)
), by = canonical_crop]
ann_hand <- merge(ann_hand, cs[, .(canonical_crop, hi_h2a_flag = as.integer(is_high_direct_h2a_crop))], by = "canonical_crop")
message(sprintf(
  "[02b] S6 Cross-crop US-share vs raw-dose r=%.3f (R2=%.3f); SD(pure_us_cut)=%.2f%%",
  cor(ann_hand$ann_us, ann_hand$ann_raw_dose),
  cor(ann_hand$ann_us, ann_hand$ann_raw_dose)^2,
  sd(ann_hand$ann_us_cond_cut, na.rm = TRUE) * 100
))

for (obj in list(
  list(dt = fob, tier = "ams_fob", lbl = "AMS FOB", wt = ~n_quotes),
  list(dt = tm, tier = "ams_terminal", lbl = "AMS Terminal", wt = ~n_quotes),
  list(dt = rt_nat, tier = "ams_retail_price", lbl = "AMS Retail Nat", wt = ~total_store_ads)
)) {
  dh <- merge(
    obj$dt[year >= 2022L & crop_class == "hand_harvested"],
    ann_hand[, .(canonical_crop, ann_us, ann_us_cond_cut, hi_h2a_flag)],
    by = "canonical_crop"
  )
  # S6a: Continuous pure U.S.-state cut across 43 hand crops (strips out imports)
  dh[, treat_cont := post * ann_us_cond_cut]
  ft_c <- safe_feols(mean_log_price ~ treat_cont | unit_id^month + ym, dh, ~canonical_crop, obj$wt)
  est_rows <- add_est_row(est_rows, ft_c, "treat_cont", list(
    design_group = "S6_cross_crop", design_id = paste0("S6_pure_us_cut_", obj$tier, "_22_26"),
    label = sprintf("S6: Pure U.S.-State Cut Across 43 Hand Crops (%s)", obj$lbl),
    tier = obj$tier, window = "2022_2026", estimand_type = "continuous_elasticity",
    notes = "Cross-state U.S. cut conditional on U.S. origin (zero import variation); SD=2.97%"
  ))

  # S6b: Binary Deep-Cut-State Crops (<= -18%) vs CA/WA/AZ Crops (>= -15.5%)
  dh_b <- copy(dh[ann_us_cond_cut <= -0.18 | ann_us_cond_cut >= -0.155])
  dh_b[, `:=`(
    treat_bin = post * as.integer(ann_us_cond_cut <= -0.18),
    treat_us_cut = post * ann_us_cond_cut
  )]
  ft_b <- safe_feols(mean_log_price ~ treat_bin | unit_id^month + ym, dh_b, ~canonical_crop, obj$wt)
  fs_b <- safe_feols(treat_us_cut ~ treat_bin | unit_id^month + ym, dh_b, ~canonical_crop, obj$wt)
  est_rows <- add_est_row(est_rows, ft_b, "treat_bin", list(
    design_group = "S6_cross_crop", design_id = paste0("S6_pure_us_bin_", obj$tier, "_22_26"),
    label = sprintf("S6: Binary Deep-Cut-State vs CA/WA Crops (%s)", obj$lbl),
    tier = obj$tier, window = "2022_2026", estimand_type = "binary_did",
    notes = "Hand crops with pure U.S.-state cut <= -18% vs >= -15.5% (no imports)"
  ), fs_fit = fs_b)

  # S6c: High (22) vs Low (21) Direct H-2A Hand Produce (2024-2026; note filing-string caveat)
  dh24 <- copy(dh[year >= 2024L])
  dh24[, treat_bin := post * hi_h2a_flag]
  ft_h <- safe_feols(mean_log_price ~ treat_bin | unit_id^month + ym, dh24, ~canonical_crop, obj$wt)
  est_rows <- add_est_row(est_rows, ft_h, "treat_bin", list(
    design_group = "S6_cross_crop", design_id = paste0("S6_h2a_split_", obj$tier, "_24_26"),
    label = sprintf("S6: High vs Low H-2A Filing Share Produce (%s, 24-26)", obj$lbl),
    tier = obj$tier, window = "2024_2026", estimand_type = "binary_did",
    notes = "Top 22 vs bottom 21 hand crops by FY19-24 H-2A filing proxy (caveat: filing crop strings are noisy)"
  ))

  # S6d: High vs Low H-2A restricted to mostly-U.S. crops (US >= 50%, 2022-2026)
  dh_u50 <- copy(dh[ann_us >= 0.50])
  dh_u50[, treat_bin := post * hi_h2a_flag]
  ft_u50 <- safe_feols(mean_log_price ~ treat_bin | unit_id^month + ym, dh_u50, ~canonical_crop, obj$wt)
  est_rows <- add_est_row(est_rows, ft_u50, "treat_bin", list(
    design_group = "S6_cross_crop", design_id = paste0("S6_h2a_split_us50_", obj$tier, "_22_26"),
    label = sprintf("S6: High vs Low H-2A Produce, US>=50%% Crops (%s)", obj$lbl),
    tier = obj$tier, window = "2022_2026", estimand_type = "binary_did",
    notes = "Strictly mostly-domestic hand crops (annual US share >= 50%)"
  ))

  # S6e: Hand-Harvested (43) vs Mechanized Produce (3: Potatoes, Carrots, Dry Onions) in 2024-2026
  dm <- copy(obj$dt[year >= 2024L & crop_class %in% c("hand_harvested", "mechanized")])
  dm[, treat_bin := post * as.integer(crop_class == "hand_harvested")]
  ft_m <- safe_feols(mean_log_price ~ treat_bin | unit_id^month + ym, dm, ~canonical_crop, obj$wt)
  est_rows <- add_est_row(est_rows, ft_m, "treat_bin", list(
    design_group = "S6_cross_crop", design_id = paste0("S6_hand_vs_mech_", obj$tier, "_24_26"),
    label = sprintf("S6: Hand-Harvested (43) vs Mechanized (3) (%s, 24-26)", obj$lbl),
    tier = obj$tier, window = "2024_2026", estimand_type = "binary_did",
    notes = "2024-2026 avoids 2022-23 Idaho potato spike; positive = hand produce rose faster"
  ))
}

# S6f: Official BLS PPI Farm Gate (Fresh Produce 011 vs Grains 012 / Oilseeds 018 / All Non-Produce Farm, 2024-2026)
ppi_raw <- as.data.table(read_parquet(file.path(int_dir, "bls_ppi_food_prices.parquet")))
ppi_01 <- ppi_raw[
  year >= 2024L & !is_annual_avg & !is.na(value) & value > 0 &
    (year * 100L + month) <= END_YM &
    area_or_group_code == "01" & substr(item_code, 1, 1) %in% c("1", "2", "3", "4", "6", "8")
]
ppi_01[, `:=`(
  ym = year * 100L + month,
  log_p = log(value),
  post = as.integer(year * 100L + month >= 202510L),
  p1 = substr(item_code, 1, 1),
  is_prod = as.integer(substr(item_code, 1, 1) == "1")
)]
for (cfg in list(
  list(id = "S6_bls_ppi_prod_vs_grains_24_26", lbl = "S6: BLS PPI Farm Gate Produce (011) vs Grains (012) [24-26]", dt = ppi_01[p1 %in% c("1", "2")], notes = "75 produce series vs 4 grain series"),
  list(id = "S6_bls_ppi_prod_vs_oilseeds_24_26", lbl = "S6: BLS PPI Farm Gate Produce (011) vs Oilseeds/Hay (018) [24-26]", dt = ppi_01[p1 %in% c("1", "8")], notes = "75 produce series vs hay/oilseeds"),
  list(id = "S6_bls_ppi_prod_vs_nonprod_24_26", lbl = "S6: BLS PPI Farm Gate Produce (011) vs All Non-Produce Farm [24-26]", dt = ppi_01, notes = "75 produce series vs grains, livestock, poultry, milk, oilseeds")
)) {
  d6 <- copy(cfg$dt)
  d6[, treat_bin := post * is_prod]
  ft6 <- safe_feols(log_p ~ treat_bin | series_id^month + ym, d6, ~series_id)
  est_rows <- add_est_row(est_rows, ft6, "treat_bin", list(
    design_group = "S6_cross_crop", design_id = cfg$id, label = cfg$lbl,
    tier = "bls_ppi_farm", window = "2024_2026", estimand_type = "binary_did",
    notes = cfg$notes
  ))
}

# ===========================================================================
# RECONCILIATION AUDIT: NONPARAMETRIC 4-BIN DOSE-RESPONSE & PURE-US QUARTILES
# ON SUBNATIONAL COL. 3 (TERMINAL 10 HUBS & RETAIL 5 REGIONS)
# ===========================================================================
run_4bin_spec <- function(dt, spec_id, tier, sample_lbl, dest_col, wt_formula) {
  d <- copy(dt)
  d[, dose_bin := fcase(
    dest_dlog_w_us_s1 > -0.03, 0L,
    dest_dlog_w_us_s1 > -0.10, 1L,
    dest_dlog_w_us_s1 > -0.16, 2L,
    default = 3L
  )]
  blbls <- c("Bin 0: Import-Dom. (0% to -3%)", "Bin 1: Mixed (-3% to -10%)",
             "Bin 2: US Censored (-10% to -16%)", "Bin 3: US Deep-Cut (< -16%)")
  fml <- as.formula(paste0("mean_log_price ~ i(dose_bin, post, ref = 0) | unit_id^month + canonical_crop^ym + ", dest_col, "^ym"))
  fit <- safe_feols(fml, d, ~canonical_crop, wt_formula)
  ct <- coeftable(fit)
  rn <- rownames(ct)
  out <- list()
  for (b_idx in 0L:3L) {
    sub_b <- d[dose_bin == b_idx]
    if (b_idx == 0L) {
      est <- 0.0; se_v <- 0.0; pv <- NA_real_
    } else {
      idx <- which(grepl(paste0("::", b_idx, ":"), rn, fixed = TRUE))
      est <- unname(ct[idx[1], "Estimate"])
      se_v <- unname(ct[idx[1], "Std. Error"])
      pv <- unname(ct[idx[1], "Pr(>|t|)"])
    }
    out[[length(out) + 1L]] <- list(
      spec_id = spec_id, tier = tier, sample = sample_lbl,
      bin_idx = b_idx, bin_label = blbls[b_idx + 1L],
      mean_dlog_w = mean(sub_b$dest_dlog_w_us_s1),
      mean_us_share = mean(sub_b$dest_us_share),
      n_bin_obs = as.integer(nrow(sub_b)),
      estimate = est, se = se_v, p_value = pv,
      ci95_lo = est - 1.96 * se_v, ci95_hi = est + 1.96 * se_v,
      n_obs = as.integer(fit$nobs)
    )
  }
  out
}

run_us75_quartiles <- function(dt, spec_id, tier, sample_lbl, dest_col, wt_formula) {
  d <- copy(dt[dest_us_share >= 0.75])
  # Q1 = smallest cut (least negative), Q4 = deepest cut (most negative)
  qs <- quantile(d$dest_dlog_w_us_s1, probs = c(0.25, 0.50, 0.75), na.rm = TRUE)
  d[, dose_bin := fcase(
    dest_dlog_w_us_s1 >= qs[3], 0L,
    dest_dlog_w_us_s1 >= qs[2], 1L,
    dest_dlog_w_us_s1 >= qs[1], 2L,
    default = 3L
  )]
  blbls <- c("Q1: Mildest US Cut (Ref.)", "Q2: Moderate US Cut",
             "Q3: Large US Cut", "Q4: Deepest US Cut")
  fml <- as.formula(paste0("mean_log_price ~ i(dose_bin, post, ref = 0) | unit_id^month + canonical_crop^ym + ", dest_col, "^ym"))
  fit <- safe_feols(fml, d, ~canonical_crop, wt_formula)
  ct <- coeftable(fit)
  rn <- rownames(ct)
  out <- list()
  for (b_idx in 0L:3L) {
    sub_b <- d[dose_bin == b_idx]
    if (b_idx == 0L) {
      est <- 0.0; se_v <- 0.0; pv <- NA_real_
    } else {
      idx <- which(grepl(paste0("::", b_idx, ":"), rn, fixed = TRUE))
      est <- unname(ct[idx[1], "Estimate"])
      se_v <- unname(ct[idx[1], "Std. Error"])
      pv <- unname(ct[idx[1], "Pr(>|t|)"])
    }
    out[[length(out) + 1L]] <- list(
      spec_id = spec_id, tier = tier, sample = sample_lbl,
      bin_idx = b_idx, bin_label = blbls[b_idx + 1L],
      mean_dlog_w = mean(sub_b$dest_dlog_w_us_s1),
      mean_us_share = mean(sub_b$dest_us_share),
      n_bin_obs = as.integer(nrow(sub_b)),
      estimate = est, se = se_v, p_value = pv,
      ci95_lo = est - 1.96 * se_v, ci95_hi = est + 1.96 * se_v,
      n_obs = as.integer(fit$nobs)
    )
  }
  out
}

tm_22_all50 <- tm[year >= 2022L & crop_class %in% c("hand_harvested", "import_placebo") & !is.na(dest_dlog_w_us_s1)]
tm_22_hi <- tm_22_all50[canonical_crop %in% hi_h2a_crops]
rt_22_all50 <- rt_reg[year >= 2022L & crop_class %in% c("hand_harvested", "import_placebo") & !is.na(dest_dlog_w_us_s1)]
rt_22_hi <- rt_22_all50[canonical_crop %in% hi_h2a_crops]

bin_rows <- c(
  bin_rows,
  run_4bin_spec(tm_22_hi, "terminal_high_h2a_4bin", "ams_terminal", "high_direct_h2a_crops", "hub_city", ~n_quotes),
  run_4bin_spec(rt_22_hi, "retail_high_h2a_4bin", "ams_retail_price_reg", "high_direct_h2a_crops", "region", ~total_store_ads),
  run_4bin_spec(tm_22_all50, "terminal_all50_4bin", "ams_terminal", "hand_plus_placebo", "hub_city", ~n_quotes),
  run_4bin_spec(rt_22_all50, "retail_all50_4bin", "ams_retail_price_reg", "hand_plus_placebo", "region", ~total_store_ads),
  run_us75_quartiles(tm_22_hi, "terminal_high_h2a_us75_q4", "ams_terminal", "high_direct_h2a_us75", "hub_city", ~n_quotes),
  run_us75_quartiles(rt_22_hi, "retail_high_h2a_us75_q4", "ams_retail_price_reg", "high_direct_h2a_us75", "region", ~total_store_ads)
)

# Binary & Pure-US (>=75%) linear reconciliation regressions for High-H-2A Col. 3
for (cfg in list(
  list(id = "R1_terminal_high_h2a_binary_cut15", lbl = "Audit: Terminal High-H2A Binary (Cut <= -15% vs > -15%)", tier = "ams_terminal", dt = tm_22_hi, dest_col = "hub_city", wt = ~n_quotes, mode = "binary15", notes = "Binary split on High-H2A Col. 3 sample"),
  list(id = "R2_terminal_high_h2a_us75_linear", lbl = "Audit: Terminal High-H2A Linear (US Share >= 75% Only)", tier = "ams_terminal", dt = tm_22_hi[dest_us_share >= 0.75], dest_col = "hub_city", wt = ~n_quotes, mode = "linear", notes = "Driven by Sweet_Potatoes leverage (-38% cut); quartiles flat/positive (0.00%, +1.99%, +3.26%, +1.55%)"),
  list(id = "R3_terminal_high_h2a_us75_no_swpot", lbl = "Audit: Terminal High-H2A Linear (US >= 75%, Excl. Sweet Potatoes)", tier = "ams_terminal", dt = tm_22_hi[dest_us_share >= 0.75 & canonical_crop != "Sweet_Potatoes"], dest_col = "hub_city", wt = ~n_quotes, mode = "linear", notes = "Dropping Sweet_Potatoes halves linear slope"),
  list(id = "R4_retail_high_h2a_binary_cut15", lbl = "Audit: Retail High-H2A Binary (Cut <= -15% vs > -15%)", tier = "ams_retail_price_reg", dt = rt_22_hi, dest_col = "region", wt = ~total_store_ads, mode = "binary15", notes = "Binary split on High-H2A Retail Col. 3 sample"),
  list(id = "R5_retail_high_h2a_us75_linear", lbl = "Audit: Retail High-H2A Linear (US Share >= 75% Only)", tier = "ams_retail_price_reg", dt = rt_22_hi[dest_us_share >= 0.75], dest_col = "region", wt = ~total_store_ads, mode = "linear", notes = "Pure US-sourced hub-crop-months (US share >= 75%); Q1-Q3 flat, Q4 -3.93% (p=0.112)"),
  list(id = "R6_retail_high_h2a_us75_no_swpot", lbl = "Audit: Retail High-H2A Linear (US >= 75%, Excl. Sweet Potatoes)", tier = "ams_retail_price_reg", dt = rt_22_hi[dest_us_share >= 0.75 & canonical_crop != "Sweet_Potatoes"], dest_col = "region", wt = ~total_store_ads, mode = "linear", notes = "Dropping Sweet_Potatoes yields insignificant slope")
)) {
  dr <- copy(cfg$dt)
  dr[, treat_cont := post * dest_dlog_w_us_s1]
  fml_fe <- paste0("unit_id^month + canonical_crop^ym + ", cfg$dest_col, "^ym")
  if (cfg$mode == "binary15") {
    dr[, treat_bin := post * as.integer(dest_dlog_w_us_s1 <= -0.15)]
    ft <- safe_feols(as.formula(paste0("mean_log_price ~ treat_bin | ", fml_fe)), dr, ~canonical_crop, cfg$wt)
    fs <- safe_feols(as.formula(paste0("treat_cont ~ treat_bin | ", fml_fe)), dr, ~canonical_crop, cfg$wt)
    est_rows <- add_est_row(est_rows, ft, "treat_bin", list(
      design_group = "R_reconciliation", design_id = cfg$id, label = cfg$lbl,
      tier = cfg$tier, window = "2022_2026", estimand_type = "binary_did", notes = cfg$notes
    ), fs_fit = fs)
  } else {
    ft <- safe_feols(as.formula(paste0("mean_log_price ~ treat_cont | ", fml_fe)), dr, ~canonical_crop, cfg$wt)
    est_rows <- add_est_row(est_rows, ft, "treat_cont", list(
      design_group = "R_reconciliation", design_id = cfg$id, label = cfg$lbl,
      tier = cfg$tier, window = "2022_2026", estimand_type = "continuous_elasticity", notes = cfg$notes
    ))
  }
}

# ---------------------------------------------------------------------------
# Write CSV ledgers
# ---------------------------------------------------------------------------
est_dt <- rbindlist(est_rows, fill = TRUE)
es_dt <- rbindlist(es_rows, fill = TRUE)
bin_dt <- rbindlist(bin_rows, fill = TRUE)

fwrite(est_dt, file.path(out_dir, "simple_designs_estimates.csv"))
fwrite(es_dt, file.path(out_dir, "simple_designs_event_studies.csv"))
fwrite(bin_dt, file.path(out_dir, "simple_designs_binscatter.csv"))

message(sprintf(
  "[02b] Wrote simple_designs_estimates.csv (%d rows), simple_designs_event_studies.csv (%d rows), simple_designs_binscatter.csv (%d rows).",
  nrow(est_dt), nrow(es_dt), nrow(bin_dt)
))
