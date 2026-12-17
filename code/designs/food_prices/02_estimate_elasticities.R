# Purpose: Estimate food and specialty-crop price and quantity elasticities
# w.r.t. the AEWR across AMS FOB, BLS PPI, AMS Terminal, AMS Movement,
# AMS FVWRETAIL, BLS Average Price, and BLS CPI-U (2008-2026).
# Inputs: data/processed/food_prices/*.parquet
# Outputs: outputs/tables/food_prices/{main_elasticities,event_study_quarters,
#          mechanisms_and_asymmetry,movement_quantities,placebo_october_tests,
#          cost_share_heterogeneity,high_h2a_audit,high_h2a_event_study,
#          high_h2a_placebos}.csv

source("code/paths.R")

suppressPackageStartupMessages({
  library(arrow)
  library(data.table)
  library(fixest)
})

setFixest_notes(FALSE)

in_dir <- path_processed("food_prices")
out_dir <- path_tables("food_prices")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# Offered-wage pass-through benchmark from policy_2025 (R7 continuing filers)
PI_OFFERED_WAGE <- 0.6229
# Synchronized complete-month ceiling across all AMS + BLS datasets (BLS ends 2026-11;
# AMS Dec 2026 is partial through Dec 5-16).
END_YM <- 202611L

add_time_fields <- function(dt) {
  dt[, ym := year * 100L + month]
  dt[, post_ifr := as.integer(ym >= 202510L)]
  dt[, post_early := as.integer(ym >= 202510L & ym <= 202603L)]
  dt[, post_late := as.integer(ym >= 202604L)]
  dt[, qtr := ((month - 1L) %/% 3L) + 1L]
  # 2024Q4=-3, 2025Q1=-2, 2025Q2=-1, 2025Q3=0 (4-quarter pre-IFR baseline year)
  # 2025Q4=+1, 2026Q1=+2, 2026Q2=+3, 2026Q3=+4, 2026Q4=+5
  dt[, yq_idx := (year - 2025L) * 4L + qtr - 3L]
  dt[ym <= END_YM]
}

extract_coef_row <- function(fit, coef_name, meta) {
  ct <- coeftable(fit)
  if (!(coef_name %in% rownames(ct))) {
    return(NULL)
  }
  b <- unname(ct[coef_name, "Estimate"])
  se <- unname(ct[coef_name, "Std. Error"])
  tv <- unname(ct[coef_name, "t value"])
  pv <- unname(ct[coef_name, "Pr(>|t|)"])
  ci_lo <- b - 1.96 * se
  ci_hi <- b + 1.96 * se
  mde80 <- 2.8 * se
  c(
    meta,
    list(
      coef_name = coef_name,
      estimate = b,
      se = se,
      t_stat = tv,
      p_value = pv,
      ci95_lo = ci_lo,
      ci95_hi = ci_hi,
      mde80 = mde80,
      wald_offered_wage = b / PI_OFFERED_WAGE,
      n_obs = fit$nobs,
      r2_within = tryCatch(unname(fitstat(fit, "wr2")[[1]]), error = function(e) NA_real_)
    )
  )
}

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

# ---------------------------------------------------------------------------
# Load panels (harmonized through 2026-11)
# ---------------------------------------------------------------------------
fob <- add_time_fields(as.data.table(read_parquet(file.path(in_dir, "panel_fob_sku_monthly.parquet"))))
fob[, unit_id := paste(canonical_crop, district_raw, origin_geo_type, sku_key, sep = "::")]

tm <- add_time_fields(as.data.table(read_parquet(file.path(in_dir, "panel_terminal_hub_sku_monthly.parquet"))))
tm[, unit_id := paste(hub_city, canonical_crop, sku_key, sep = "::")]

rt <- add_time_fields(as.data.table(read_parquet(file.path(in_dir, "panel_retail_sku_region_monthly.parquet"))))
rt[, unit_id := paste(region, canonical_crop, sku_key, sep = "::")]

ppi <- add_time_fields(as.data.table(read_parquet(file.path(in_dir, "panel_bls_ppi_monthly.parquet"))))
ap <- add_time_fields(as.data.table(read_parquet(file.path(in_dir, "panel_bls_ap_monthly.parquet"))))
cpi <- add_time_fields(as.data.table(read_parquet(file.path(in_dir, "panel_bls_cpi_monthly.parquet"))))

mv_nat <- add_time_fields(as.data.table(read_parquet(file.path(in_dir, "panel_movement_crop_monthly.parquet"))))
mv_nat_bal <- mv_nat[is_balanced_movement_reporter == TRUE]
mv_st <- add_time_fields(as.data.table(read_parquet(file.path(in_dir, "panel_movement_state_crop_monthly.parquet"))))

# ---------------------------------------------------------------------------
# 1. MAIN NESTED ELASTICITY LADDER (Oct 2, 2025 IFR)
#    Estimated over both 2022-01..2026-11 (full recent window) and
#    2024-01..2026-11 (tight post-inflation window, post 2022-23 potato spike).
# ---------------------------------------------------------------------------
main_rows <- list()

run_tier_ladder <- function(dt, outcome_col, tier_label, unit_col, dose_col,
                            dose_label, weight_col = NULL, sample_label = "all_crops",
                            window_label = "2022_2026",
                            subnational_dest_col = NULL, dest_dose_col = NULL) {
  d <- copy(dt)
  if (sample_label == "hand_harvested") {
    d <- d[crop_class == "hand_harvested"]
  } else if (sample_label == "hand_plus_placebo") {
    d <- d[crop_class %in% c("hand_harvested", "import_placebo")]
  } else if (sample_label == "mechanized_only") {
    d <- d[crop_class == "mechanized"]
  }
  d <- d[!is.na(get(outcome_col)) & !is.na(get(dose_col))]
  if (nrow(d) < 50L) return(invisible(NULL))

  d[, treat_nat := post_ifr * get(dose_col)]
  w_fml <- if (is.null(weight_col)) NULL else as.formula(paste0("~", weight_col))

  # Col 1: National cross-crop + seasonal (Unit x Month + Year-Month FE)
  f1 <- as.formula(paste0(outcome_col, " ~ treat_nat | ", unit_col, "^month + ym"))
  m1 <- safe_feols(f1, d, ~canonical_crop, w_fml)
  if (!is.null(m1)) {
    main_rows[[length(main_rows) + 1L]] <<- extract_coef_row(
      m1, "treat_nat",
      list(
        tier = tier_label, outcome = outcome_col, column = "col1_national",
        window = window_label, sample = sample_label, dose = dose_label,
        weighted = !is.null(weight_col), n_crops = uniqueN(d$canonical_crop)
      )
    )
  }

  # Col 1B: Intensive cross-state margin controlling for post x us_share_19_24
  if ("us_share_19_24" %in% names(d) && sample_label %in% c("all_crops", "hand_harvested", "hand_plus_placebo")) {
    d[, ctrl_us := post_ifr * us_share_19_24]
    f1b <- as.formula(paste0(outcome_col, " ~ treat_nat + ctrl_us | ", unit_col, "^month + ym"))
    m1b <- safe_feols(f1b, d, ~canonical_crop, w_fml)
    if (!is.null(m1b)) {
      main_rows[[length(main_rows) + 1L]] <<- extract_coef_row(
        m1b, "treat_nat",
        list(
          tier = tier_label, outcome = outcome_col, column = "col1_intensive_us_ctrl",
          window = window_label, sample = sample_label, dose = dose_label,
          weighted = !is.null(weight_col), n_crops = uniqueN(d$canonical_crop)
        )
      )
    }
  }

  # Col 2: Pure within-crop seasonal (+ Crop x Year FE)
  f2 <- as.formula(paste0(outcome_col, " ~ treat_nat | ", unit_col, "^month + ym + canonical_crop^year"))
  m2 <- safe_feols(f2, d, ~canonical_crop, w_fml)
  if (!is.null(m2)) {
    main_rows[[length(main_rows) + 1L]] <<- extract_coef_row(
      m2, "treat_nat",
      list(
        tier = tier_label, outcome = outcome_col, column = "col2_within_crop_seasonal",
        window = window_label, sample = sample_label, dose = dose_label,
        weighted = !is.null(weight_col), n_crops = uniqueN(d$canonical_crop)
      )
    )
  }

  # Col 3: Pure subnational destination sourcing wedge (Crop x YM + Dest x YM FE)
  if (!is.null(subnational_dest_col) && !is.null(dest_dose_col)) {
    ds <- d[!is.na(get(dest_dose_col))]
    if (nrow(ds) >= 50L) {
      ds[, treat_dest := post_ifr * get(dest_dose_col)]
      f3 <- as.formula(paste0(
        outcome_col, " ~ treat_dest | ", unit_col, "^month + canonical_crop^ym + ",
        subnational_dest_col, "^ym"
      ))
      m3 <- safe_feols(f3, ds, ~canonical_crop, w_fml)
      if (!is.null(m3)) {
        main_rows[[length(main_rows) + 1L]] <<- extract_coef_row(
          m3, "treat_dest",
          list(
            tier = tier_label, outcome = outcome_col, column = "col3_subnational_sourcing",
            window = window_label, sample = sample_label, dose = dose_label,
            weighted = !is.null(weight_col), n_crops = uniqueN(ds$canonical_crop)
          )
        )
      }
      if ("dest_us_share" %in% names(ds) && sample_label %in% c("all_crops", "hand_harvested", "hand_plus_placebo")) {
        ds[, ctrl_dest_us := post_ifr * dest_us_share]
        f3b <- as.formula(paste0(
          outcome_col, " ~ treat_dest + ctrl_dest_us | ", unit_col, "^month + canonical_crop^ym + ",
          subnational_dest_col, "^ym"
        ))
        m3b <- safe_feols(f3b, ds, ~canonical_crop, w_fml)
        if (!is.null(m3b)) {
          main_rows[[length(main_rows) + 1L]] <<- extract_coef_row(
            m3b, "treat_dest",
            list(
              tier = tier_label, outcome = outcome_col, column = "col3_subnational_us_ctrl",
              window = window_label, sample = sample_label, dose = dose_label,
              weighted = !is.null(weight_col), n_crops = uniqueN(ds$canonical_crop)
            )
          )
        }
      }
    }
  }
}

for (win in list(list(label = "2022_2026", start_yr = 2022L), list(label = "2024_2026", start_yr = 2024L))) {
  fob_w <- fob[year >= win$start_yr]
  tm_w <- tm[year >= win$start_yr]
  rt_nat_w <- rt[year >= win$start_yr & is_national == TRUE]
  rt_reg_w <- rt[year >= win$start_yr & is_contiguous_region == TRUE & !is.na(dest_dlog_w_us_s1)]
  ppi_w <- ppi[year >= win$start_yr]
  ap_nat_w <- ap[year >= win$start_yr & is_national == TRUE]
  ap_reg_w <- ap[year >= win$start_yr & is_national == FALSE & !is.na(dest_dlog_w_us_s1)]
  cpi_w <- cpi[year >= win$start_yr]

  for (samp in c("all_crops", "hand_harvested", "hand_plus_placebo", "mechanized_only")) {
    run_tier_ladder(fob_w, "mean_log_price", "ams_fob", "unit_id", "dlog_w_us_s1", "us_skill1_eff", "n_quotes", samp, win$label)
    run_tier_ladder(ppi_w, "log_price", "bls_ppi", "series_id", "dlog_w_us_s1", "us_skill1_eff", NULL, samp, win$label)
    run_tier_ladder(tm_w, "mean_log_price", "ams_terminal", "unit_id", "dlog_w_us_s1", "us_skill1_eff", "n_quotes", samp, win$label, "hub_city", "dest_dlog_w_us_s1")
    run_tier_ladder(rt_nat_w, "mean_log_price", "ams_retail_price", "unit_id", "dlog_w_us_s1", "us_skill1_eff", "total_store_ads", samp, win$label)
    run_tier_ladder(rt_reg_w, "mean_log_price", "ams_retail_price_reg", "unit_id", "dlog_w_us_s1", "us_skill1_eff", "total_store_ads", samp, win$label, "region", "dest_dlog_w_us_s1")
    run_tier_ladder(rt_nat_w, "log_avg_weekly_ads", "ams_retail_ads", "unit_id", "dlog_w_us_s1", "us_skill1_eff", NULL, samp, win$label)
    run_tier_ladder(rt_reg_w, "log_avg_weekly_ads", "ams_retail_ads_reg", "unit_id", "dlog_w_us_s1", "us_skill1_eff", NULL, samp, win$label, "region", "dest_dlog_w_us_s1")
    run_tier_ladder(ap_nat_w, "log_price", "bls_ap_nat", "series_id", "dlog_w_us_s1", "us_skill1_eff", NULL, samp, win$label)
    run_tier_ladder(ap_reg_w, "log_price", "bls_ap_reg", "series_id", "dlog_w_us_s1", "us_skill1_eff", NULL, samp, win$label, "area_or_group_code", "dest_dlog_w_us_s1")
    if (samp %in% c("all_crops", "hand_harvested", "hand_plus_placebo")) {
      run_tier_ladder(cpi_w, "log_price", "bls_cpi_nat", "series_id", "dlog_w_us_s1", "us_skill1_eff", NULL, samp, win$label)
    }
  }

  # Subnational origin-state FOB check (single-state US + foreign imports with Crop x YM FE)
  fob_orig <- fob_w[origin_geo_type %in% c("us_single_state", "foreign_import") & !is.na(origin_dlog_w_us_s1)]
  fob_orig[, treat_orig := post_ifr * origin_dlog_w_us_s1]
  for (samp in c("all_crops", "hand_harvested", "hand_plus_placebo")) {
    dsub <- if (samp == "hand_harvested") {
      fob_orig[crop_class == "hand_harvested"]
    } else if (samp == "hand_plus_placebo") {
      fob_orig[crop_class %in% c("hand_harvested", "import_placebo")]
    } else {
      fob_orig
    }
    m_orig <- safe_feols(mean_log_price ~ treat_orig | unit_id^month + canonical_crop^ym, dsub, ~canonical_crop, ~n_quotes)
    if (!is.null(m_orig)) {
      main_rows[[length(main_rows) + 1L]] <- extract_coef_row(
        m_orig, "treat_orig",
        list(
          tier = "ams_fob_origin_state", outcome = "mean_log_price",
          column = "col3_origin_state_within_crop_ym", window = win$label,
          sample = samp, dose = "us_skill1_eff", weighted = TRUE,
          n_crops = uniqueN(dsub$canonical_crop)
        )
      )
    }
    dsub_us <- dsub[origin_geo_type == "us_single_state"]
    m_orig_us <- safe_feols(mean_log_price ~ treat_orig | unit_id^month + canonical_crop^ym, dsub_us, ~canonical_crop, ~n_quotes)
    if (!is.null(m_orig_us)) {
      main_rows[[length(main_rows) + 1L]] <- extract_coef_row(
        m_orig_us, "treat_orig",
        list(
          tier = "ams_fob_origin_state", outcome = "mean_log_price",
          column = "col3_origin_state_us_only", window = win$label,
          sample = samp, dose = "us_skill1_eff", weighted = TRUE,
          n_crops = uniqueN(dsub_us$canonical_crop)
        )
      )
    }
  }
}

# Dose sensitivities (H-2A Skill-I after housing ACA + equal-weight unweighted checks) on 2022_2026 & 2024_2026
for (win in list(list(label = "2022_2026", start_yr = 2022L), list(label = "2024_2026", start_yr = 2024L))) {
  fob_w <- fob[year >= win$start_yr]
  tm_w <- tm[year >= win$start_yr]
  rt_nat_w <- rt[year >= win$start_yr & is_national == TRUE]
  rt_reg_w <- rt[year >= win$start_yr & is_contiguous_region == TRUE & !is.na(dest_dlog_w_us_s1)]
  ppi_w <- ppi[year >= win$start_yr]
  ap_nat_w <- ap[year >= win$start_yr & is_national == TRUE]

  for (samp in c("all_crops", "hand_harvested", "hand_plus_placebo")) {
    run_tier_ladder(fob_w, "mean_log_price", "ams_fob", "unit_id", "dlog_w_h2a_s1", "h2a_skill1_eff", "n_quotes", samp, win$label)
    run_tier_ladder(fob_w, "mean_log_price", "ams_fob", "unit_id", "dlog_w_us_s1", "us_skill1_eff", NULL, samp, win$label)
    run_tier_ladder(ppi_w, "log_price", "bls_ppi", "series_id", "dlog_w_h2a_s1", "h2a_skill1_eff", NULL, samp, win$label)
    run_tier_ladder(tm_w, "mean_log_price", "ams_terminal", "unit_id", "dlog_w_h2a_s1", "h2a_skill1_eff", "n_quotes", samp, win$label, "hub_city", "dest_dlog_w_h2a_s1")
    run_tier_ladder(tm_w, "mean_log_price", "ams_terminal", "unit_id", "dlog_w_us_s1", "us_skill1_eff", NULL, samp, win$label, "hub_city", "dest_dlog_w_us_s1")
    run_tier_ladder(rt_nat_w, "mean_log_price", "ams_retail_price", "unit_id", "dlog_w_h2a_s1", "h2a_skill1_eff", "total_store_ads", samp, win$label)
    run_tier_ladder(rt_reg_w, "mean_log_price", "ams_retail_price_reg", "unit_id", "dlog_w_h2a_s1", "h2a_skill1_eff", "total_store_ads", samp, win$label, "region", "dest_dlog_w_h2a_s1")
    run_tier_ladder(rt_nat_w, "mean_log_price", "ams_retail_price", "unit_id", "dlog_w_us_s1", "us_skill1_eff", NULL, samp, win$label)
    run_tier_ladder(ap_nat_w, "log_price", "bls_ap_nat", "series_id", "dlog_w_h2a_s1", "h2a_skill1_eff", NULL, samp, win$label)
  }
}

main_dt <- rbindlist(Filter(Negate(is.null), main_rows), fill = TRUE)
fwrite(main_dt, file.path(out_dir, "main_elasticities.csv"))
cat(sprintf("[02] Wrote main_elasticities.csv (%d rows)\n", nrow(main_dt)))

# ---------------------------------------------------------------------------
# 2. SEASONALLY MATCHED QUARTERLY EVENT STUDY (2022Q1..2026Q4)
#    Because dose(unit, month) varies by calendar month while unit_id^month FE
#    are absorbed, exact identification requires omitting ONE reference year per
#    calendar quarter: the 4-quarter immediate pre-IFR year 2024Q4..2025Q3
#    (rel_qtr in {-3, -2, -1, 0}). Every pre-quarter (2022Q1..2024Q3) and ALL
#    FIVE post-quarters (2025Q4..2026Q4) are identified against their exact
#    same-season counterpart in 2024Q4..2025Q3.
# ---------------------------------------------------------------------------
es_rows <- list()

run_event_study <- function(dt, outcome_col, tier_label, unit_col, dose_col,
                            fe_rhs, weight_col = NULL, sample_label = "hand_plus_placebo",
                            spec_label = "col1_national") {
  d <- copy(dt[yq_idx >= -14L & yq_idx <= 5L])
  if (sample_label == "hand_harvested") {
    d <- d[crop_class == "hand_harvested"]
  } else if (sample_label == "hand_plus_placebo") {
    d <- d[crop_class %in% c("hand_harvested", "import_placebo")]
  }
  d <- d[!is.na(get(outcome_col)) & !is.na(get(dose_col))]
  if (nrow(d) < 100L) return(invisible(NULL))

  d[, dose_val := get(dose_col)]
  w_fml <- if (is.null(weight_col)) NULL else as.formula(paste0("~", weight_col))
  fml <- as.formula(paste0(outcome_col, " ~ i(yq_idx, dose_val, ref = c(-3, -2, -1, 0)) | ", fe_rhs))
  fit <- safe_feols(fml, d, ~canonical_crop, w_fml)
  if (is.null(fit)) return(invisible(NULL))

  # Joint Wald pre-trend test across 2023Q4..2024Q3 (rel_qtr -7..-4, i.e. 1 year prior to baseline)
  pre_terms <- intersect(paste0("yq_idx::", -7L:-4L, ":dose_val"), names(coef(fit)))
  pre_p <- tryCatch(
    if (length(pre_terms) >= 2L) unname(wald(fit, pre_terms, print = FALSE)$p) else NA_real_,
    error = function(e) NA_real_
  )

  ct <- coeftable(fit)
  for (rn in rownames(ct)) {
    m <- regmatches(rn, regexec("yq_idx::(-?[0-9]+):dose_val", rn))[[1]]
    if (length(m) == 2L) {
      k <- as.integer(m[2])
      es_rows[[length(es_rows) + 1L]] <<- list(
        tier = tier_label,
        outcome = outcome_col,
        spec = spec_label,
        sample = sample_label,
        rel_qtr = k,
        estimate = unname(ct[rn, "Estimate"]),
        se = unname(ct[rn, "Std. Error"]),
        p_value = unname(ct[rn, "Pr(>|t|)"]),
        ci95_lo = unname(ct[rn, "Estimate"]) - 1.96 * unname(ct[rn, "Std. Error"]),
        ci95_hi = unname(ct[rn, "Estimate"]) + 1.96 * unname(ct[rn, "Std. Error"]),
        pretrend_wald_p = pre_p,
        n_obs = fit$nobs
      )
    }
  }
  # Append exact zero reference points for the 4 baseline-year quarters (-3..0)
  for (rk in -3L:0L) {
    es_rows[[length(es_rows) + 1L]] <<- list(
      tier = tier_label, outcome = outcome_col, spec = spec_label,
      sample = sample_label, rel_qtr = rk, estimate = 0.0, se = 0.0,
      p_value = NA_real_, ci95_lo = 0.0, ci95_hi = 0.0,
      pretrend_wald_p = pre_p, n_obs = fit$nobs
    )
  }
}

fob_ifr <- fob[year >= 2022L]
tm_ifr <- tm[year >= 2022L]
rt_nat_ifr <- rt[year >= 2022L & is_national == TRUE]
rt_reg_ifr <- rt[year >= 2022L & is_contiguous_region == TRUE & !is.na(dest_dlog_w_us_s1)]
ppi_ifr <- ppi[year >= 2022L]
ap_nat_ifr <- ap[year >= 2022L & is_national == TRUE]
mv_nat_ifr <- mv_nat_bal[year >= 2022L]
mv_st_ifr <- mv_st[year >= 2022L]

for (samp in c("all_crops", "hand_harvested", "hand_plus_placebo")) {
  run_event_study(fob_ifr, "mean_log_price", "ams_fob", "unit_id", "dlog_w_us_s1", "unit_id^month + ym", "n_quotes", samp, "col1_national")
  run_event_study(ppi_ifr, "log_price", "bls_ppi", "series_id", "dlog_w_us_s1", "series_id^month + ym", NULL, samp, "col1_national")
  run_event_study(tm_ifr, "mean_log_price", "ams_terminal", "unit_id", "dlog_w_us_s1", "unit_id^month + ym", "n_quotes", samp, "col1_national")
  run_event_study(tm_ifr, "mean_log_price", "ams_terminal", "unit_id", "dest_dlog_w_us_s1", "unit_id^month + canonical_crop^ym + hub_city^ym", "n_quotes", samp, "col3_subnational")
  run_event_study(rt_nat_ifr, "mean_log_price", "ams_retail_price", "unit_id", "dlog_w_us_s1", "unit_id^month + ym", "total_store_ads", samp, "col1_national")
  run_event_study(rt_reg_ifr, "mean_log_price", "ams_retail_price_reg", "unit_id", "dest_dlog_w_us_s1", "unit_id^month + canonical_crop^ym + region^ym", "total_store_ads", samp, "col3_subnational")
  run_event_study(rt_nat_ifr, "log_avg_weekly_ads", "ams_retail_ads", "unit_id", "dlog_w_us_s1", "unit_id^month + ym", NULL, samp, "col1_national")
  run_event_study(mv_nat_ifr, "domestic_share", "ams_movement_dom_share", "canonical_crop", "dlog_w_us_s1", "canonical_crop^month + ym", NULL, samp, "col1_national")
  run_event_study(ap_nat_ifr, "log_price", "bls_ap_nat", "series_id", "dlog_w_us_s1", "series_id^month + ym", NULL, samp, "col1_national")
}

es_dt <- rbindlist(es_rows, fill = TRUE)[order(tier, spec, sample, rel_qtr)]
fwrite(es_dt, file.path(out_dir, "event_study_quarters.csv"))
cat(sprintf("[02] Wrote event_study_quarters.csv (%d rows)\n", nrow(es_dt)))

# ---------------------------------------------------------------------------
# 3. MECHANISMS (Annual vs Perennial Early/Late) & ROCKETS-AND-FEATHERS (2010-2026)
# ---------------------------------------------------------------------------
mech_rows <- list()

run_bio_lag <- function(dt, outcome_col, tier_label, unit_col, weight_col = NULL, window_label = "2024_2026") {
  for (lc in c("annual", "perennial")) {
    d <- copy(dt[crop_class == "hand_harvested" & crop_lifecycle == lc & !is.na(get(outcome_col)) & !is.na(dlog_w_us_s1)])
    if (nrow(d) < 50L) next
    d[, treat_early := post_early * dlog_w_us_s1]
    d[, treat_late := post_late * dlog_w_us_s1]
    w_fml <- if (is.null(weight_col)) NULL else as.formula(paste0("~", weight_col))
    fml <- as.formula(paste0(outcome_col, " ~ treat_early + treat_late | ", unit_col, "^month + ym"))
    fit <- safe_feols(fml, d, ~canonical_crop, w_fml)
    if (is.null(fit)) next
    for (cn in c("treat_early", "treat_late")) {
      mech_rows[[length(mech_rows) + 1L]] <<- extract_coef_row(
        fit, cn,
        list(
          analysis = "biological_lag", tier = tier_label, outcome = outcome_col,
          window = window_label, subgroup = lc,
          period_window = ifelse(cn == "treat_early", "early_2025Q4_2026Q1", "late_2026Q2_2026Q4"),
          n_crops = uniqueN(d$canonical_crop)
        )
      )
    }
  }
}

for (win in list(list(label = "2022_2026", start_yr = 2022L), list(label = "2024_2026", start_yr = 2024L))) {
  run_bio_lag(fob[year >= win$start_yr], "mean_log_price", "ams_fob", "unit_id", "n_quotes", win$label)
  run_bio_lag(ppi[year >= win$start_yr], "log_price", "bls_ppi", "series_id", NULL, win$label)
  run_bio_lag(tm[year >= win$start_yr], "mean_log_price", "ams_terminal", "unit_id", "n_quotes", win$label)
  run_bio_lag(rt[year >= win$start_yr & is_national == TRUE], "mean_log_price", "ams_retail_price", "unit_id", "total_store_ads", win$label)
  run_bio_lag(rt[year >= win$start_yr & is_national == TRUE], "log_avg_weekly_ads", "ams_retail_ads", "unit_id", NULL, win$label)
  run_bio_lag(mv_nat_bal[year >= win$start_yr], "domestic_share", "ams_movement_dom_share", "canonical_crop", NULL, win$label)
}

# Historical Rockets & Feathers: 2010-2025Q3 continuous FLS log_w_eff vs Oct 2025-2026 IFR cut
run_rockets_feathers <- function(dt_full, outcome_col, tier_label, unit_col, weight_col = NULL) {
  for (samp in c("all_crops", "hand_harvested", "hand_plus_placebo")) {
    d <- copy(dt_full[year >= 2010L & !is.na(get(outcome_col)) & !is.na(log_w_eff_us_s1_t)])
    if (samp == "hand_harvested") {
      d <- d[crop_class == "hand_harvested"]
    } else if (samp == "hand_plus_placebo") {
      d <- d[crop_class %in% c("hand_harvested", "import_placebo")]
    }
    if (nrow(d) < 100L) next
    w_fml <- if (is.null(weight_col)) NULL else as.formula(paste0("~", weight_col))

    # Pre-IFR FLS era (2010-01 .. 2025-09): predominantly upward AEWR moves (Col 1, Col 2, and US-share controlled)
    d_pre <- d[ym <= 202509L]
    for (spec_cfg in list(
      list(lbl = "pre_ifr_fls_col1", rhs = "log_w_eff_us_s1_t", fe = paste0(unit_col, "^month + ym"), sub = d_pre),
      list(lbl = "pre_ifr_fls_col2_within_crop_yr", rhs = "log_w_eff_us_s1_t", fe = paste0(unit_col, "^month + ym + canonical_crop^year"), sub = d_pre),
      list(lbl = "pre_ifr_fls_col2_us_share_ctrl", rhs = "log_w_eff_us_s1_t + i(year, us_share_19_24)", fe = paste0(unit_col, "^month + ym + canonical_crop^year"), sub = d_pre),
      list(lbl = "pre_ifr_fls_us80_col1", rhs = "log_w_eff_us_s1_t", fe = paste0(unit_col, "^month + ym"), sub = d_pre[us_share_19_24 >= 0.80])
    )) {
      if (nrow(spec_cfg$sub) < 100L) next
      m_pre <- safe_feols(as.formula(paste0(outcome_col, " ~ ", spec_cfg$rhs, " | ", spec_cfg$fe)), spec_cfg$sub, ~canonical_crop, w_fml)
      if (!is.null(m_pre)) {
        mech_rows[[length(mech_rows) + 1L]] <<- extract_coef_row(
          m_pre, "log_w_eff_us_s1_t",
          list(
            analysis = "rockets_feathers", tier = tier_label, outcome = outcome_col,
            window = "2010_2025Q3", subgroup = samp, period_window = spec_cfg$lbl,
            n_crops = uniqueN(spec_cfg$sub$canonical_crop)
          )
        )
      }
    }

    # Joint 2010-2026 continuous panel: separates baseline FLS wage trajectory from Oct 2025 IFR cut
    d[, ifr_shift := post_ifr * dlog_w_us_s1]
    d[, log_w_baseline_fls := ifelse(ym <= 202509L, log_w_eff_us_s1_t, log_w_eff_us_s1_t - dlog_w_us_s1)]
    f_both <- as.formula(paste0(outcome_col, " ~ log_w_baseline_fls + ifr_shift | ", unit_col, "^month + ym"))
    m_both <- safe_feols(f_both, d, ~canonical_crop, w_fml)
    if (!is.null(m_both)) {
      for (cn in c("log_w_baseline_fls", "ifr_shift")) {
        mech_rows[[length(mech_rows) + 1L]] <<- extract_coef_row(
          m_both, cn,
          list(
            analysis = "rockets_feathers_joint", tier = tier_label, outcome = outcome_col,
            window = "2010_2026", subgroup = samp,
            period_window = ifelse(cn == "log_w_baseline_fls", "joint_fls_2010_2026", "joint_ifr_cut_2025Q4_2026"),
            n_crops = uniqueN(d$canonical_crop)
          )
        )
      }
    }
  }
}

run_rockets_feathers(fob, "mean_log_price", "ams_fob", "unit_id", "n_quotes")
run_rockets_feathers(ppi, "log_price", "bls_ppi", "series_id", NULL)
run_rockets_feathers(tm, "mean_log_price", "ams_terminal", "unit_id", "n_quotes")
run_rockets_feathers(rt[is_national == TRUE], "mean_log_price", "ams_retail_price", "unit_id", "total_store_ads")
run_rockets_feathers(ap[is_national == TRUE], "log_price", "bls_ap_nat", "series_id", NULL)
run_rockets_feathers(cpi, "log_price", "bls_cpi_nat", "series_id", NULL)

mech_dt <- rbindlist(Filter(Negate(is.null), mech_rows), fill = TRUE)
fwrite(mech_dt, file.path(out_dir, "mechanisms_and_asymmetry.csv"))
cat(sprintf("[02] Wrote mechanisms_and_asymmetry.csv (%d rows)\n", nrow(mech_dt)))

# ---------------------------------------------------------------------------
# 4. MOVEMENT PHYSICAL QUANTITY & IMPORT SUBSTITUTION MARGIN (BALANCED REPORTERS)
# ---------------------------------------------------------------------------
mv_rows <- list()

for (win in list(list(label = "2022_2026", start_yr = 2022L), list(label = "2024_2026", start_yr = 2024L))) {
  mv_nw <- mv_nat_bal[year >= win$start_yr]
  mv_sw <- mv_st[year >= win$start_yr]

  for (samp in c("all_crops", "hand_harvested", "hand_plus_placebo")) {
    d <- if (samp == "hand_harvested") {
      copy(mv_nw[crop_class == "hand_harvested"])
    } else if (samp == "hand_plus_placebo") {
      copy(mv_nw[crop_class %in% c("hand_harvested", "import_placebo")])
    } else {
      copy(mv_nw)
    }
    d[, treat_nat := post_ifr * dlog_w_us_s1]
    for (outc in c("domestic_share", "log_domestic_lbs", "log_import_lbs", "log_total_lbs")) {
      ds <- d[!is.na(get(outc)) & !is.na(treat_nat)]
      m1 <- safe_feols(as.formula(paste0(outc, " ~ treat_nat | canonical_crop^month + ym")), ds, ~canonical_crop)
      if (!is.null(m1)) {
        mv_rows[[length(mv_rows) + 1L]] <- extract_coef_row(
          m1, "treat_nat",
          list(level = "national_crop_month", outcome = outc, column = "col1_national", window = win$label, sample = samp, n_crops = uniqueN(ds$canonical_crop))
        )
      }
      ds[, ctrl_us := post_ifr * us_share_19_24]
      m1b <- safe_feols(as.formula(paste0(outc, " ~ treat_nat + ctrl_us | canonical_crop^month + ym")), ds, ~canonical_crop)
      if (!is.null(m1b)) {
        mv_rows[[length(mv_rows) + 1L]] <- extract_coef_row(
          m1b, "treat_nat",
          list(level = "national_crop_month", outcome = outc, column = "col1_intensive_us_ctrl", window = win$label, sample = samp, n_crops = uniqueN(ds$canonical_crop))
        )
      }
      m2 <- safe_feols(as.formula(paste0(outc, " ~ treat_nat | canonical_crop^month + ym + canonical_crop^year")), ds, ~canonical_crop)
      if (!is.null(m2)) {
        mv_rows[[length(mv_rows) + 1L]] <- extract_coef_row(
          m2, "treat_nat",
          list(level = "national_crop_month", outcome = outc, column = "col2_within_crop_seasonal", window = win$label, sample = samp, n_crops = uniqueN(ds$canonical_crop))
        )
      }
    }
  }

  # Subnational state x crop x month physical volume & market-share response
  for (samp in c("all_crops", "hand_harvested")) {
    d <- if (samp == "hand_harvested") copy(mv_sw[crop_class == "hand_harvested"]) else copy(mv_sw)
    d[, treat_st := post_ifr * dlog_w_us_s1]
    d[, sc_unit := paste(state_fips, canonical_crop, sep = "::")]
    for (outc in c("log_state_lbs", "state_share_of_total", "state_share_of_us")) {
      ds <- d[!is.na(get(outc)) & !is.na(treat_st)]
      m_st <- safe_feols(as.formula(paste0(outc, " ~ treat_st | sc_unit^month + canonical_crop^ym")), ds, ~state_fips + canonical_crop)
      if (!is.null(m_st)) {
        mv_rows[[length(mv_rows) + 1L]] <- extract_coef_row(
          m_st, "treat_st",
          list(level = "state_crop_month", outcome = outc, column = "col3_origin_state_within_crop_ym", window = win$label, sample = samp, n_crops = uniqueN(ds$canonical_crop))
        )
      }
    }
  }
}

mv_dt <- rbindlist(Filter(Negate(is.null), mv_rows), fill = TRUE)
fwrite(mv_dt, file.path(out_dir, "movement_quantities.csv"))
cat(sprintf("[02] Wrote movement_quantities.csv (%d rows)\n", nrow(mv_dt)))

# ---------------------------------------------------------------------------
# 5. HISTORICAL OCTOBER-2 PLACEBO TESTS (2016-2023 pseudo-Oct-2 shocks)
#    Matched 14-month post window (Oct py .. Nov py+1) vs 33-month pre window
#    across Col 1, Col 2, and Col 3 on hand_plus_placebo & all_crops.
# ---------------------------------------------------------------------------
plac_rows <- list()
for (py in 2016L:2023L) {
  pre_start <- (py - 3L) * 100L + 1L
  post_start <- py * 100L + 10L
  post_end <- (py + 1L) * 100L + 11L

  run_plac <- function(dt_full, outcome_col, tier_label, unit_col, dose_col, fe_rhs,
                       weight_col = NULL, spec_label = "col1_national", sample_label = "hand_plus_placebo") {
    d <- copy(dt_full[ym >= pre_start & ym <= post_end & !is.na(get(outcome_col)) & !is.na(get(dose_col))])
    if (sample_label == "hand_plus_placebo") {
      d <- d[crop_class %in% c("hand_harvested", "import_placebo")]
    }
    if (nrow(d) < 100L) return(invisible(NULL))
    d[, p_treat := as.integer(ym >= post_start) * get(dose_col)]
    w_fml <- if (is.null(weight_col)) NULL else as.formula(paste0("~", weight_col))
    fit <- safe_feols(as.formula(paste0(outcome_col, " ~ p_treat | ", fe_rhs)), d, ~canonical_crop, w_fml)
    if (!is.null(fit)) {
      plac_rows[[length(plac_rows) + 1L]] <<- extract_coef_row(
        fit, "p_treat",
        list(placebo_year = py, tier = tier_label, outcome = outcome_col, spec = spec_label, sample = sample_label)
      )
    }
  }

  for (sl in c("hand_plus_placebo", "all_crops")) {
    run_plac(fob, "mean_log_price", "ams_fob", "unit_id", "dlog_w_us_s1", "unit_id^month + ym", "n_quotes", "col1_national", sl)
    run_plac(fob, "mean_log_price", "ams_fob", "unit_id", "dlog_w_us_s1", "unit_id^month + ym + canonical_crop^year", "n_quotes", "col2_within_crop_seasonal", sl)
    run_plac(ppi, "log_price", "bls_ppi", "series_id", "dlog_w_us_s1", "series_id^month + ym", NULL, "col1_national", sl)
    run_plac(tm, "mean_log_price", "ams_terminal", "unit_id", "dlog_w_us_s1", "unit_id^month + ym", "n_quotes", "col1_national", sl)
    run_plac(tm, "mean_log_price", "ams_terminal", "unit_id", "dlog_w_us_s1", "unit_id^month + ym + canonical_crop^year", "n_quotes", "col2_within_crop_seasonal", sl)
    run_plac(tm, "mean_log_price", "ams_terminal", "unit_id", "dest_dlog_w_us_s1", "unit_id^month + canonical_crop^ym + hub_city^ym", "n_quotes", "col3_subnational", sl)
    run_plac(rt[is_national == TRUE], "mean_log_price", "ams_retail_price", "unit_id", "dlog_w_us_s1", "unit_id^month + ym", "total_store_ads", "col1_national", sl)
    run_plac(rt[is_national == TRUE], "mean_log_price", "ams_retail_price", "unit_id", "dlog_w_us_s1", "unit_id^month + ym + canonical_crop^year", "total_store_ads", "col2_within_crop_seasonal", sl)
    run_plac(rt[is_contiguous_region == TRUE & !is.na(dest_dlog_w_us_s1)], "mean_log_price", "ams_retail_price_reg", "unit_id", "dest_dlog_w_us_s1", "unit_id^month + canonical_crop^ym + region^ym", "total_store_ads", "col3_subnational", sl)
  }
}

plac_dt <- rbindlist(Filter(Negate(is.null), plac_rows), fill = TRUE)
fwrite(plac_dt, file.path(out_dir, "placebo_october_tests.csv"))
cat(sprintf("[02] Wrote placebo_october_tests.csv (%d rows)\n", nrow(plac_dt)))

# ---------------------------------------------------------------------------
# 6. CROP H-2A COST-SHARE, SEASONAL & REGIONAL HETEROGENEITY (2022-2026 & 2024-2026)
# ---------------------------------------------------------------------------
het_rows <- list()

east_se_mw_hubs <- c("Atlanta", "Columbia", "Miami", "Baltimore", "Philadelphia", "Bronx", "Everett", "Chicago", "Detroit")
east_se_mw_regs <- c("Southeast", "Northeast", "Midwest")

run_het_spec <- function(dt, outcome_col, tier_label, spec_label, fe_rhs, dose_col,
                         weight_col, window_label, slice_label) {
  d <- copy(dt[!is.na(get(outcome_col)) & !is.na(get(dose_col))])
  if (nrow(d) < 80L || uniqueN(d$canonical_crop) < 4L) return(invisible(NULL))
  d[, treat_val := post_ifr * get(dose_col)]
  w_fml <- if (is.null(weight_col)) NULL else as.formula(paste0("~", weight_col))
  fit <- safe_feols(as.formula(paste0(outcome_col, " ~ treat_val | ", fe_rhs)), d, ~canonical_crop, w_fml)
  if (!is.null(fit)) {
    het_rows[[length(het_rows) + 1L]] <<- extract_coef_row(
      fit, "treat_val",
      list(
        tier = tier_label, spec = spec_label, window = window_label,
        slice = slice_label, dose = dose_col, n_crops = uniqueN(d$canonical_crop)
      )
    )
  }
}

run_het_interaction <- function(dt, outcome_col, tier_label, spec_label, fe_rhs, dose_col,
                                weight_col, window_label, interact_col, slice_label) {
  d <- copy(dt[crop_class == "hand_harvested" & !is.na(get(outcome_col)) & !is.na(get(dose_col)) & !is.na(get(interact_col))])
  if (nrow(d) < 100L) return(invisible(NULL))
  d[, treat_base := post_ifr * get(dose_col)]
  d[, treat_inter := post_ifr * get(dose_col) * as.integer(get(interact_col))]
  w_fml <- if (is.null(weight_col)) NULL else as.formula(paste0("~", weight_col))
  fit <- safe_feols(as.formula(paste0(outcome_col, " ~ treat_base + treat_inter | ", fe_rhs)), d, ~canonical_crop, w_fml)
  if (!is.null(fit)) {
    het_rows[[length(het_rows) + 1L]] <<- extract_coef_row(
      fit, "treat_inter",
      list(
        tier = tier_label, spec = spec_label, window = window_label,
        slice = slice_label, dose = dose_col, n_crops = uniqueN(d$canonical_crop)
      )
    )
  }
}

for (win in list(list(label = "2022_2026", start_yr = 2022L), list(label = "2024_2026", start_yr = 2024L))) {
  fob_h <- fob[year >= win$start_yr & crop_class %in% c("hand_harvested", "import_placebo")]
  tm_h <- tm[year >= win$start_yr & crop_class %in% c("hand_harvested", "import_placebo") & !is.na(dest_dlog_w_us_s1)]
  rt_nh <- rt[year >= win$start_yr & is_national == TRUE & crop_class %in% c("hand_harvested", "import_placebo")]
  rt_rh <- rt[year >= win$start_yr & is_contiguous_region == TRUE & crop_class %in% c("hand_harvested", "import_placebo") & !is.na(dest_dlog_w_us_s1)]

  # Terminal Col 3 Subnational (our cleanest placebo-validated benchmark)
  fe_tm3 <- "unit_id^month + canonical_crop^ym + hub_city^ym"
  run_het_spec(tm_h[is_high_direct_h2a_crop == TRUE], "mean_log_price", "ams_terminal", "col3_subnational", fe_tm3, "dest_dlog_w_us_s1", "n_quotes", win$label, "high_direct_h2a_crops")
  run_het_spec(tm_h[crop_class == "hand_harvested" & is_high_direct_h2a_crop == FALSE], "mean_log_price", "ams_terminal", "col3_subnational", fe_tm3, "dest_dlog_w_us_s1", "n_quotes", win$label, "low_direct_h2a_crops")
  run_het_spec(tm_h[is_high_geo_h2a_crop == TRUE], "mean_log_price", "ams_terminal", "col3_subnational", fe_tm3, "dest_dlog_w_us_s1", "n_quotes", win$label, "high_geo_h2a_crops")
  run_het_spec(tm_h[crop_class == "hand_harvested" & is_high_geo_h2a_crop == FALSE], "mean_log_price", "ams_terminal", "col3_subnational", fe_tm3, "dest_dlog_w_us_s1", "n_quotes", win$label, "low_geo_h2a_crops")
  run_het_spec(tm_h[month %in% 5L:10L], "mean_log_price", "ams_terminal", "col3_subnational", fe_tm3, "dest_dlog_w_us_s1", "n_quotes", win$label, "summer_us_peak")
  run_het_spec(tm_h[month %in% c(1L:4L, 11L:12L)], "mean_log_price", "ams_terminal", "col3_subnational", fe_tm3, "dest_dlog_w_us_s1", "n_quotes", win$label, "winter_import_peak")
  run_het_spec(tm_h[dest_us_share >= 0.75], "mean_log_price", "ams_terminal", "col3_subnational", fe_tm3, "dest_dlog_w_us_s1", "n_quotes", win$label, "domestic_dominated_75")
  run_het_spec(tm_h[hub_city %in% east_se_mw_hubs & month %in% 5L:10L], "mean_log_price", "ams_terminal", "col3_subnational", fe_tm3, "dest_dlog_w_us_s1", "n_quotes", win$label, "eastern_se_mw_summer")
  run_het_spec(tm_h[hub_city %in% east_se_mw_hubs & month %in% 5L:10L & is_high_direct_h2a_crop == TRUE], "mean_log_price", "ams_terminal", "col3_subnational", fe_tm3, "dest_dlog_w_us_s1", "n_quotes", win$label, "ultra_h2a_eastern_summer")
  run_het_spec(tm_h, "mean_log_price", "ams_terminal", "col3_subnational", fe_tm3, "dest_dlog_w_h2a_int", "n_quotes", win$label, "h2a_intensity_weighted_dose")
  run_het_spec(tm_h[month %in% 5L:10L], "mean_log_price", "ams_terminal", "col3_subnational", fe_tm3, "dest_dlog_w_h2a_int", "n_quotes", win$label, "h2a_intensity_weighted_summer")
  run_het_interaction(tm_h, "mean_log_price", "ams_terminal", "col3_subnational", fe_tm3, "dest_dlog_w_us_s1", "n_quotes", win$label, "is_high_direct_h2a_crop", "diff_high_minus_low_direct_h2a")
  run_het_interaction(tm_h, "mean_log_price", "ams_terminal", "col3_subnational", fe_tm3, "dest_dlog_w_us_s1", "n_quotes", win$label, "is_high_geo_h2a_crop", "diff_high_minus_low_geo_h2a")

  # Retail Regional Col 3 Subnational
  fe_rt3 <- "unit_id^month + canonical_crop^ym + region^ym"
  run_het_spec(rt_rh[is_high_direct_h2a_crop == TRUE], "mean_log_price", "ams_retail_price_reg", "col3_subnational", fe_rt3, "dest_dlog_w_us_s1", "total_store_ads", win$label, "high_direct_h2a_crops")
  run_het_spec(rt_rh[crop_class == "hand_harvested" & is_high_direct_h2a_crop == FALSE], "mean_log_price", "ams_retail_price_reg", "col3_subnational", fe_rt3, "dest_dlog_w_us_s1", "total_store_ads", win$label, "low_direct_h2a_crops")
  run_het_spec(rt_rh[is_high_geo_h2a_crop == TRUE], "mean_log_price", "ams_retail_price_reg", "col3_subnational", fe_rt3, "dest_dlog_w_us_s1", "total_store_ads", win$label, "high_geo_h2a_crops")
  run_het_spec(rt_rh[crop_class == "hand_harvested" & is_high_geo_h2a_crop == FALSE], "mean_log_price", "ams_retail_price_reg", "col3_subnational", fe_rt3, "dest_dlog_w_us_s1", "total_store_ads", win$label, "low_geo_h2a_crops")
  run_het_spec(rt_rh[month %in% 5L:10L], "mean_log_price", "ams_retail_price_reg", "col3_subnational", fe_rt3, "dest_dlog_w_us_s1", "total_store_ads", win$label, "summer_us_peak")
  run_het_spec(rt_rh[month %in% c(1L:4L, 11L:12L)], "mean_log_price", "ams_retail_price_reg", "col3_subnational", fe_rt3, "dest_dlog_w_us_s1", "total_store_ads", win$label, "winter_import_peak")
  run_het_spec(rt_rh[dest_us_share >= 0.75], "mean_log_price", "ams_retail_price_reg", "col3_subnational", fe_rt3, "dest_dlog_w_us_s1", "total_store_ads", win$label, "domestic_dominated_75")
  run_het_spec(rt_rh[region %in% east_se_mw_regs & month %in% 5L:10L], "mean_log_price", "ams_retail_price_reg", "col3_subnational", fe_rt3, "dest_dlog_w_us_s1", "total_store_ads", win$label, "eastern_se_mw_summer")
  run_het_spec(rt_rh[region %in% east_se_mw_regs & month %in% 5L:10L & is_high_direct_h2a_crop == TRUE], "mean_log_price", "ams_retail_price_reg", "col3_subnational", fe_rt3, "dest_dlog_w_us_s1", "total_store_ads", win$label, "ultra_h2a_eastern_summer")
  run_het_spec(rt_rh, "mean_log_price", "ams_retail_price_reg", "col3_subnational", fe_rt3, "dest_dlog_w_h2a_int", "total_store_ads", win$label, "h2a_intensity_weighted_dose")
  run_het_spec(rt_rh[month %in% 5L:10L], "mean_log_price", "ams_retail_price_reg", "col3_subnational", fe_rt3, "dest_dlog_w_h2a_int", "total_store_ads", win$label, "h2a_intensity_weighted_summer")
  run_het_interaction(rt_rh, "mean_log_price", "ams_retail_price_reg", "col3_subnational", fe_rt3, "dest_dlog_w_us_s1", "total_store_ads", win$label, "is_high_direct_h2a_crop", "diff_high_minus_low_direct_h2a")
  run_het_interaction(rt_rh, "mean_log_price", "ams_retail_price_reg", "col3_subnational", fe_rt3, "dest_dlog_w_us_s1", "total_store_ads", win$label, "is_high_geo_h2a_crop", "diff_high_minus_low_geo_h2a")

  # National FOB & Retail Col 1/2 H-2A intensity benchmarks (2022_2026 only)
  if (win$label == "2022_2026") {
    run_het_spec(fob_h[is_high_direct_h2a_crop == TRUE], "mean_log_price", "ams_fob", "col1_national", "unit_id^month + ym", "dlog_w_us_s1", "n_quotes", win$label, "high_direct_h2a_crops")
    run_het_spec(fob_h[crop_class == "hand_harvested" & is_high_direct_h2a_crop == FALSE], "mean_log_price", "ams_fob", "col1_national", "unit_id^month + ym", "dlog_w_us_s1", "n_quotes", win$label, "low_direct_h2a_crops")
    run_het_spec(fob_h[us_share_19_24 >= 0.75], "mean_log_price", "ams_fob", "col1_national", "unit_id^month + ym", "dlog_w_us_s1", "n_quotes", win$label, "domestic_dominated_75")
    run_het_spec(fob_h, "mean_log_price", "ams_fob", "col1_national", "unit_id^month + ym", "dlog_w_h2a_weighted", "n_quotes", win$label, "h2a_intensity_weighted_dose")
    run_het_spec(rt_nh[is_high_direct_h2a_crop == TRUE], "mean_log_price", "ams_retail_price", "col2_within_crop_seasonal", "unit_id^month + ym + canonical_crop^year", "dlog_w_us_s1", "total_store_ads", win$label, "high_direct_h2a_crops")
    run_het_spec(rt_nh[crop_class == "hand_harvested" & is_high_direct_h2a_crop == FALSE], "mean_log_price", "ams_retail_price", "col2_within_crop_seasonal", "unit_id^month + ym + canonical_crop^year", "dlog_w_us_s1", "total_store_ads", win$label, "low_direct_h2a_crops")
    run_het_spec(rt_nh, "mean_log_price", "ams_retail_price", "col2_within_crop_seasonal", "unit_id^month + ym + canonical_crop^year", "dlog_w_h2a_weighted", "total_store_ads", win$label, "h2a_intensity_weighted_dose")
  }
}

het_dt <- rbindlist(Filter(Negate(is.null), het_rows), fill = TRUE)
fwrite(het_dt, file.path(out_dir, "cost_share_heterogeneity.csv"))
cat(sprintf("[02] Wrote cost_share_heterogeneity.csv (%d rows)\n", nrow(het_dt)))

# ---------------------------------------------------------------------------
# 7. HIGH DIRECT H-2A CROP REFEREE AUDIT (LOO, EXACT DIFF, EVENT STUDY, PLACEBOS)
# ---------------------------------------------------------------------------
h2a_aud_rows <- list()
h2a_es_rows <- list()
h2a_plac_rows <- list()

run_high_h2a_audit <- function(dt_full, dest_col, wcol, tier_label) {
  d22 <- copy(dt_full[year >= 2022L & is_high_direct_h2a_crop == TRUE & !is.na(dest_dlog_w_us_s1)])
  w_fml <- as.formula(paste0("~", wcol))
  fe <- paste0("unit_id^month + canonical_crop^ym + ", dest_col, "^ym")

  d22[, t_us := post_ifr * dest_dlog_w_us_s1]
  d22[, t_h2a := post_ifr * dest_dlog_w_h2a_s1]
  d22[, c_us := post_ifr * dest_us_share]

  m0 <- safe_feols(as.formula(paste0("mean_log_price ~ t_us | ", fe)), d22, ~canonical_crop, w_fml)
  m_ctrl <- safe_feols(as.formula(paste0("mean_log_price ~ t_us + c_us | ", fe)), d22, ~canonical_crop, w_fml)
  m_h2a <- safe_feols(as.formula(paste0("mean_log_price ~ t_h2a | ", fe)), d22, ~canonical_crop, w_fml)
  m_unw <- safe_feols(as.formula(paste0("mean_log_price ~ t_us | ", fe)), d22, ~canonical_crop, NULL)

  # Exact High-minus-Low difference allowing group-specific dest x ym FE
  dh <- copy(dt_full[year >= 2022L & crop_class == "hand_harvested" & !is.na(dest_dlog_w_us_s1)])
  dh[, grp_dest_ym := paste(is_high_direct_h2a_crop, get(dest_col), ym, sep = "::")]
  dh[, t_base := post_ifr * dest_dlog_w_us_s1]
  dh[, t_diff := post_ifr * dest_dlog_w_us_s1 * as.integer(is_high_direct_h2a_crop)]
  m_diff <- safe_feols(mean_log_price ~ t_base + t_diff | unit_id^month + canonical_crop^ym + grp_dest_ym, dh, ~canonical_crop, w_fml)

  # 22-crop Leave-One-Crop-Out jackknife
  crops <- sort(unique(d22$canonical_crop))
  loo_b <- numeric(length(crops))
  loo_p <- numeric(length(crops))
  for (i in seq_along(crops)) {
    mf <- safe_feols(as.formula(paste0("mean_log_price ~ t_us | ", fe)), d22[canonical_crop != crops[i]], ~canonical_crop, w_fml)
    loo_b[i] <- unname(coef(mf)["t_us"])
    loo_p[i] <- unname(pvalue(mf)["t_us"])
  }

  for (item in list(
    list(lbl = "main_us_skill1", fit = m0, cn = "t_us"),
    list(lbl = "plus_dest_us_share_ctrl", fit = m_ctrl, cn = "t_us"),
    list(lbl = "h2a_skill1_after_housing", fit = m_h2a, cn = "t_h2a"),
    list(lbl = "unweighted_us_skill1", fit = m_unw, cn = "t_us"),
    list(lbl = "exact_high_minus_low_diff", fit = m_diff, cn = "t_diff")
  )) {
    if (!is.null(item$fit)) {
      row <- extract_coef_row(
        item$fit, item$cn,
        list(
          tier = tier_label, check = item$lbl,
          loo_min_b = if (item$lbl == "main_us_skill1") min(loo_b) else NA_real_,
          loo_max_b = if (item$lbl == "main_us_skill1") max(loo_b) else NA_real_,
          loo_max_p = if (item$lbl == "main_us_skill1") max(loo_p) else NA_real_,
          loo_min_drop_crop = if (item$lbl == "main_us_skill1") crops[which.min(loo_b)] else NA_character_,
          loo_max_drop_crop = if (item$lbl == "main_us_skill1") crops[which.max(loo_b)] else NA_character_
        )
      )
      h2a_aud_rows[[length(h2a_aud_rows) + 1L]] <<- row
    }
  }

  # Seasonally matched quarterly event study (2022Q1..2026Q4, ref = 2024Q4..2025Q3)
  d_es <- copy(d22[yq_idx >= -14L & yq_idx <= 5L])
  d_es[, dv := dest_dlog_w_us_s1]
  m_es <- safe_feols(as.formula(paste0("mean_log_price ~ i(yq_idx, dv, ref = c(-3, -2, -1, 0)) | ", fe)), d_es, ~canonical_crop, w_fml)
  if (!is.null(m_es)) {
    pre_t <- intersect(paste0("yq_idx::", -7L:-4L, ":dv"), names(coef(m_es)))
    pre_p <- tryCatch(unname(wald(m_es, pre_t, print = FALSE)$p), error = function(e) NA_real_)
    ct <- coeftable(m_es)
    for (rn in rownames(ct)) {
      mm <- regmatches(rn, regexec("yq_idx::(-?[0-9]+):dv", rn))[[1]]
      if (length(mm) == 2L) {
        h2a_es_rows[[length(h2a_es_rows) + 1L]] <<- list(
          tier = tier_label, rel_qtr = as.integer(mm[2]),
          estimate = unname(ct[rn, "Estimate"]), se = unname(ct[rn, "Std. Error"]),
          p_value = unname(ct[rn, "Pr(>|t|)"]),
          ci95_lo = unname(ct[rn, "Estimate"]) - 1.96 * unname(ct[rn, "Std. Error"]),
          ci95_hi = unname(ct[rn, "Estimate"]) + 1.96 * unname(ct[rn, "Std. Error"]),
          pretrend_wald_p = pre_p, n_obs = m_es$nobs
        )
      }
    }
    for (rk in -3L:0L) {
      h2a_es_rows[[length(h2a_es_rows) + 1L]] <<- list(
        tier = tier_label, rel_qtr = rk, estimate = 0.0, se = 0.0,
        p_value = NA_real_, ci95_lo = 0.0, ci95_hi = 0.0,
        pretrend_wald_p = pre_p, n_obs = m_es$nobs
      )
    }
  }

  # Historical Oct-2 placebos (2016..2023)
  for (py in 2016L:2023L) {
    dp <- copy(dt_full[ym >= (py - 3L) * 100L + 1L & ym <= (py + 1L) * 100L + 11L & is_high_direct_h2a_crop == TRUE & !is.na(dest_dlog_w_us_s1)])
    dp[, pt := as.integer(ym >= py * 100L + 10L) * dest_dlog_w_us_s1]
    mp <- safe_feols(as.formula(paste0("mean_log_price ~ pt | ", fe)), dp, ~canonical_crop, w_fml)
    if (!is.null(mp)) {
      h2a_plac_rows[[length(h2a_plac_rows) + 1L]] <<- extract_coef_row(
        mp, "pt", list(tier = tier_label, placebo_year = py)
      )
    }
  }
}

run_high_h2a_audit(tm, "hub_city", "n_quotes", "ams_terminal")
run_high_h2a_audit(rt[is_contiguous_region == TRUE], "region", "total_store_ads", "ams_retail_price_reg")

h2a_aud_dt <- rbindlist(Filter(Negate(is.null), h2a_aud_rows), fill = TRUE)
h2a_es_dt <- rbindlist(h2a_es_rows, fill = TRUE)[order(tier, rel_qtr)]
h2a_plac_dt <- rbindlist(Filter(Negate(is.null), h2a_plac_rows), fill = TRUE)
fwrite(h2a_aud_dt, file.path(out_dir, "high_h2a_audit.csv"))
fwrite(h2a_es_dt, file.path(out_dir, "high_h2a_event_study.csv"))
fwrite(h2a_plac_dt, file.path(out_dir, "high_h2a_placebos.csv"))
cat(sprintf("[02] Wrote high_h2a_{audit,event_study,placebos}.csv (%d, %d, %d rows)\n",
  nrow(h2a_aud_dt), nrow(h2a_es_dt), nrow(h2a_plac_dt)))
