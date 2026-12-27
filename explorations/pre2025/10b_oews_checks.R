# Follow-up after inspecting the positive OEWS coefficient in 10.
# Apply the same comparisons to hours and positions. The 2024 reference
# is the last one used to build the forward change.
source("code/paths.R")
source(path_code("designs", "bite", "helpers.R"))
source("explorations/pre2025/bite_helpers.R")
p <- as.data.table(read_parquet(path_processed("bite_county_year_panel.parquet"),
  col_select = c("year", "county_fips", "state_fips", "aewr_region_id", "E_oews", "ln_aewr",
                 "E_oews_x_ln_aewr", "nbr_workers_certified_start_year", "man_hours_certified_start_year")))
assert_geo_columns(p, c("county_fips", "state_fips", "aewr_region_id"))
x <- p[year %in% 2011:2024 & is.finite(E_oews)]
setorder(x, county_fips, year)
stopifnot(!anyDuplicated(x, by = c("county_fips", "year")), all(x[, .N, by = county_fips]$N == 14L))
x[, next_change := E_oews * (shift(ln_aewr, type = "lead") - ln_aewr), by = county_fips]
x[, trend := E_oews * (year - 2011)]
models <- list()
for (k in c("pre2020", "since2020", "state_year", "to2023", "lead", "regional_trends")) {
  z <- switch(k, pre2020 = x[year < 2020], since2020 = x[year >= 2020],
              to2023 = x[year <= 2023], lead = x[year <= 2023], x)
  terms <- if (k == "lead") c("E_oews_x_ln_aewr", "next_change") else "E_oews_x_ln_aewr"
  fe <- if (k == "state_year") "county_fips + state_fips^year" else "county_fips + aewr_region_id^year"
  # Separate exposure trends by region, with the common trend already
  # absorbed by the exposure-year interactions.
  if (k == "regional_trends") fe <- paste(fe, "+ aewr_region_id[trend]")
  rhs <- paste(paste(terms, collapse = " + "), sprintf("+ i(year,E_oews,ref=%d)", min(z$year)), "|", fe)
  for (v in c("nbr_workers_certified_start_year", "man_hours_certified_start_year")) {
    model <- bite_fit_cv3j(z, as.formula(paste(v, "~", rhs)), terms, "fepois", "aewr_region_id",
                           k, "oews_followup", k, v, "E_oews", rhs, paste(range(z$year), collapse = "-"))
    models[[length(models) + 1L]] <- as.data.table(model$summary)
  }
}
result <- rbindlist(models)
stopifnot(nrow(result) == 14L, all(is.finite(result$se_cv3j)))
print(result[, .(spec_id, outcome, term, estimate, se_cv3j)], digits = 3)
fwrite(result, file.path(out, "bite_oews_followup.csv"))
