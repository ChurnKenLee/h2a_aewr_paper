# Shared imperative helpers for the standalone agricultural wages empirical branch.
# Consumes only local cached public inputs; never modifies frozen upstream artifacts.

here::i_am("code/paths.R")
source(here::here("code", "paths.R"))
source(path_code("c00_shared", "geography.R"))

suppressPackageStartupMessages({
  library(arrow)
  library(dplyr)
  library(tidyr)
  library(fixest)
  library(readr)
  library(jsonlite)
  library(tibble)
})

setFixest_nthreads(1)
setFixest_notes(FALSE)
setFixest_ssc(ssc(K.adj = TRUE, K.fixef = "nonnested", G.adj = TRUE))

AGW_DIR <- path_code("designs", "ag_wages")
AGW_EVENT1 <- as.Date("2025-10-02")
AGW_EVENT2 <- as.Date("2026-08-03")

agw_work_dir <- function() {
  out <- Sys.getenv("AG_WAGES_WORK")
  if (!nzchar(out)) {
    stop("Run scripts/run_ag_wages.sh or set AG_WAGES_WORK to an external scratch directory")
  }
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  out <- normalizePath(out)
  if (startsWith(paste0(out, "/"), paste0(normalizePath(path_root()), "/"))) {
    stop("AG_WAGES_WORK must be outside the repository")
  }
  out
}

agw_assert_keys <- function(d, keys) {
  stopifnot(nrow(d) > 0, !anyDuplicated(d[keys]), !anyNA(d[keys]))
}

agw_write_csv <- function(x, out_dir, filename) {
  readr::write_csv(x, file.path(out_dir, filename))
}

# Build state-level October 2, 2025 AEWR cut and former-region frame.
# Matches policy_2025/helpers.R::ep_state_frame() exactly while remaining self-contained.
agw_state_frame <- function() {
  region <- arrow::open_dataset(path_processed("county_year_panel.parquet")) %>%
    filter(year == 2024L) %>%
    select(state_fips, aewr_region_id) %>%
    collect() %>%
    distinct() %>%
    mutate(
      state_fips = state_fips(state_fips),
      aewr_region_id = as.character(aewr_region_id)
    )
  agw_assert_keys(region, "state_fips")

  rate25 <- read_parquet(path_int("aewr_rate_schedule.parquet")) %>%
    mutate(state_fips = state_fips(state_fips)) %>%
    filter(
      effective_start <= as.Date("2025-04-01"),
      effective_end_exclusive > as.Date("2025-04-01")
    ) %>%
    group_by(state_fips) %>%
    summarise(rate25 = unique(aewr), .groups = "drop")

  sw <- read_parquet(path_int("aewr_occupation_skill_rates.parquet")) %>%
    mutate(state_fips = state_fips(state_fips)) %>%
    filter(
      soc_code == "FIELD_LIVESTOCK_COMBINED",
      skill_level == 1L,
      effective_start %in% c(AGW_EVENT1, AGW_EVENT2)
    ) %>%
    transmute(
      state_fips,
      key = paste0(
        tolower(worker_category),
        ifelse(effective_start == AGW_EVENT1, "_e1", "_e2")
      ),
      rate = as.numeric(hourly_aewr)
    ) %>%
    distinct()
  agw_assert_keys(sw, c("state_fips", "key"))
  sw <- tidyr::pivot_wider(sw, names_from = key, values_from = rate)

  frame <- region %>%
    inner_join(rate25, by = "state_fips") %>%
    inner_join(sw, by = "state_fips") %>%
    group_by(aewr_region_id) %>%
    mutate(region_states = n()) %>%
    ungroup() %>%
    mutate(
      multi_state_region = region_states > 1L,
      cut_us = us_e1 - rate25,
      cut_h2a = h2a_e1 - rate25,
      ln_cut_us = log(us_e1 / rate25),
      ln_cut_h2a = log(h2a_e1 / rate25),
      dose2_us = us_e2 - us_e1,
      dose2_h2a = h2a_e2 - h2a_e1
    )
  agw_assert_keys(frame, "state_fips")
  stopifnot(!anyNA(frame$cut_us), !anyNA(frame$ln_cut_us))
  frame
}

# Load verified statutory UI H-2A coverage classification across all 48 contiguous states.
agw_load_ui <- function(state_codes) {
  raw <- jsonlite::read_json(file.path(AGW_DIR, "sources", "ui_h2a_statutes_verified.json"))
  out <- bind_rows(lapply(sort(unique(state_fips(state_codes))), function(s) {
    entry <- raw$states[[s]]
    if (is.null(entry)) {
      tibble(
        state_fips = s,
        ui_verified = raw$default_status,
        ui_verified_no_tx = raw$default_status,
        ui_contractor = raw$default_status,
        ui_policy_2025_frozen = raw$default_status,
        statute = "",
        sunset_clause = "unverified"
      )
    } else {
      tibble(
        state_fips = s,
        ui_verified = as.character(entry$direct_agriculture),
        ui_verified_no_tx = if (s == "48") "ambiguous" else as.character(entry$direct_agriculture),
        ui_contractor = as.character(entry$contractor_agriculture),
        ui_policy_2025_frozen = as.character(entry$policy_2025_frozen),
        statute = as.character(entry$statute),
        sunset_clause = as.character(entry$sunset_clause)
      )
    }
  }))
  agw_assert_keys(out, "state_fips")
  out
}

# Build complete-pair YoY log earnings change over a declared target quarter set.
# Strict complete-window rule: a county must have valid disclosed current AND prior
# observations in EVERY quarter of `target_quarters` (zero imputation).
agw_complete_yoy_window <- function(q, target_quarters, min_emp = 10) {
  need <- bind_rows(
    target_quarters,
    target_quarters %>% mutate(year = year - 1L)
  ) %>% distinct()
  missing_q <- anti_join(need, distinct(q, year, qtr), by = c("year", "qtr"))
  if (nrow(missing_q) > 0) {
    stop(
      "Missing required quarters for complete YoY window: ",
      paste(paste0(missing_q$year, "Q", missing_q$qtr), collapse = ", ")
    )
  }
  agw_assert_keys(q, c("county_fips", "year", "qtr"))
  n_req <- nrow(target_quarters)
  z <- q %>%
    semi_join(need, by = c("year", "qtr")) %>%
    filter(
      disclosed,
      is.finite(emp),
      emp >= min_emp,
      is.finite(wage),
      wage > 0
    ) %>%
    mutate(lw = log(wage))

  z %>%
    semi_join(target_quarters, by = c("year", "qtr")) %>%
    inner_join(
      z %>% transmute(county_fips, year = year + 1L, qtr, lw_l = lw, emp_l = emp),
      by = c("county_fips", "year", "qtr")
    ) %>%
    group_by(county_fips) %>%
    summarise(
      nq = n(),
      change = mean(lw - lw_l),
      emp_l = mean(emp_l),
      .groups = "drop"
    ) %>%
    filter(nq == n_req)
}

# Exact leave-one-cluster-out jackknife (CV3J) with t(G - 1) inference and 80% MDE.
# Every requested fit produces a deterministic output row, preserving identification
# or cluster-deletion failures explicitly.
agw_fit_cv3j <- function(
  d,
  formula_str,
  terms,
  cluster_var = "state_fips",
  spec = "",
  weight = NULL,
  pillar = "",
  window = "",
  tau = NA_integer_,
  sample_label = ""
) {
  f <- as.formula(formula_str)
  vars <- unique(c(all.vars(f), weight, cluster_var))
  df <- as.data.frame(d)
  for (v in vars) {
    if (!v %in% names(df)) stop("Missing variable in model frame: ", v)
    keep <- !is.na(df[[v]]) &
      if (is.numeric(df[[v]])) is.finite(df[[v]]) else nzchar(as.character(df[[v]]))
    df <- df[keep, , drop = FALSE]
  }
  if (!is.null(weight)) {
    df <- df[df[[weight]] > 0, , drop = FALSE]
  }
  meta <- tibble(
    pillar = pillar,
    window = window,
    tau = as.integer(tau),
    sample_label = sample_label,
    specification = spec,
    cluster_var = cluster_var,
    weights = if (is.null(weight)) "equal" else weight,
    formula = formula_str
  )
  make_fail <- function(reason) {
    bind_cols(
      meta[rep(1L, length(terms)), ],
      tibble(
        term = terms,
        status = reason,
        n = nrow(df),
        clusters = n_distinct(df[[cluster_var]]),
        estimate = NA_real_,
        se_jackknife = NA_real_,
        low = NA_real_,
        high = NA_real_,
        p = NA_real_,
        se_crv1 = NA_real_,
        mde_80 = NA_real_
      )
    )
  }
  if (nrow(df) < 4L || n_distinct(df[[cluster_var]]) < 3L) {
    return(list(rows = make_fail("insufficient_support"), loo = tibble()))
  }

  wf <- if (is.null(weight)) NULL else as.formula(paste0("~", weight))
  vc <- as.formula(paste0("~", cluster_var))
  run_feols <- function(dd) {
    tryCatch(feols(f, data = dd, weights = wf, vcov = vc), error = function(e) NULL)
  }
  m <- run_feols(df)
  if (is.null(m)) {
    return(list(rows = make_fail("fit_failed"), loo = tibble()))
  }

  used <- df[obs(m), , drop = FALSE]
  clusters <- sort(unique(as.character(used[[cluster_var]])))
  G <- length(clusters)
  if (G < 3L) {
    return(list(rows = make_fail("insufficient_support"), loo = tibble()))
  }

  loo_list <- lapply(clusters, function(cl) {
    mm <- run_feols(used[as.character(used[[cluster_var]]) != cl, , drop = FALSE])
    b <- if (is.null(mm)) numeric() else coef(mm)
    tibble(
      omitted_cluster = cl,
      term = terms,
      estimate = unname(b[terms])
    )
  })
  loo <- bind_rows(loo_list)

  t_crit <- qt(0.975, df = G - 1L)
  t_pow <- qt(0.80, df = G - 1L)
  rows <- lapply(terms, function(trm) {
    b <- unname(coef(m)[trm])
    bs <- loo$estimate[loo$term == trm]
    ok <- length(bs) == G && all(is.finite(bs)) && is.finite(b)
    sj <- if (ok) sqrt(((G - 1) / G) * sum((bs - mean(bs))^2)) else NA_real_
    status <- if (!is.finite(b)) {
      "term_not_identified"
    } else if (!ok) {
      "jackknife_not_identified"
    } else {
      "estimated"
    }
    bind_cols(
      meta,
      tibble(
        term = trm,
        status = status,
        n = as.integer(nobs(m)),
        clusters = as.integer(G),
        estimate = b,
        se_jackknife = sj,
        low = if (ok) b - t_crit * sj else NA_real_,
        high = if (ok) b + t_crit * sj else NA_real_,
        p = if (ok && sj > 0) 2 * pt(-abs(b / sj), df = G - 1L) else NA_real_,
        se_crv1 = unname(se(m)[trm]),
        mde_80 = if (ok) (t_crit + t_pow) * sj else NA_real_
      )
    )
  })
  list(
    rows = bind_rows(rows),
    loo = bind_cols(meta[rep(1L, nrow(loo)), ], loo)
  )
}

# Build 2008-2024 county-level pre-period (2008-2010) H-2A intensity S_0810 + AEWR/min-wage panel.
agw_build_county_intensity_frame <- function() {
  panel <- read_parquet(path_processed("county_year_panel.parquet")) %>%
    mutate(
      county_fips = county_fips(county_fips),
      state_fips = state_fips(state_fips),
      aewr_region_id = as.character(aewr_region_id)
    )
  assert_geo_columns(panel, c("county_fips", "state_fips"))

  s0810 <- panel %>%
    filter(year >= 2008L, year <= 2010L) %>%
    group_by(county_fips) %>%
    summarise(
      h2a_0810 = mean(coalesce(nbr_workers_certified_start_year, 0), na.rm = TRUE),
      emp_0810_crop = mean(qcew_crop_sector_annual_avg_emplvl, na.rm = TRUE),
      emp_0810_farm = mean(emp_farm, na.rm = TRUE),
      .groups = "drop"
    ) %>%
    mutate(
      emp_0810_base = if_else(
        is.finite(emp_0810_crop) & emp_0810_crop > 0,
        emp_0810_crop,
        emp_0810_farm
      ),
      S_0810_raw = if_else(
        is.finite(emp_0810_base) & emp_0810_base > 0,
        h2a_0810 / emp_0810_base,
        0
      ),
      S_0810_farm_raw = if_else(
        is.finite(emp_0810_farm) & emp_0810_farm > 0,
        h2a_0810 / emp_0810_farm,
        0
      )
    ) %>%
    mutate(
      S_0810 = pmin(S_0810_raw, quantile(S_0810_raw[S_0810_raw > 0], 0.99, na.rm = TRUE)),
      S_0810_farm = pmin(
        S_0810_farm_raw,
        quantile(S_0810_farm_raw[S_0810_farm_raw > 0], 0.99, na.rm = TRUE)
      )
    )

  panel %>%
    select(
      county_fips, state_fips, year, aewr_region_id,
      aewr, prevailing_ag_min_wage, prevailing_min_wage,
      nbr_workers_certified_start_year,
      qcew_crop_sector_annual_avg_emplvl,
      qcew_crop_sector_total_annual_wages,
      qcew_crop_sector_disclosed,
      emp_farm
    ) %>%
    left_join(s0810, by = "county_fips") %>%
    mutate(
      ln_aewr = if_else(is.finite(aewr) & aewr > 0, log(aewr), NA_real_),
      ln_ag_min_wage = if_else(
        is.finite(prevailing_ag_min_wage) & prevailing_ag_min_wage > 0,
        log(prevailing_ag_min_wage),
        NA_real_
      )
    )
}
