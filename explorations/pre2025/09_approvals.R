# Fiscal-year changes at distinct steps in the program. No approvals are
# imputed in the regressions. Initial approvals are not unique arrivals.
source("code/paths.R")
source("code/c00_shared/geography.R")
suppressPackageStartupMessages({
  library(arrow)
  library(data.table)
  library(fixest)
})
setDTthreads(4L)
setFixest_nthreads(4L)
out <- path_root("explorations", "pre2025")
u <- as.data.table(read_parquet(path_int("downstream", "uscis_h2a_hub_fy18_26.parquet"),
  col_select = c("fiscal_year", "employer_name", "tax_id", "work_site_state", "petitioner_state",
                 "initial_approval", "total_approval")))
u <- u[fiscal_year %in% 2018:2024]
stopifnot(all(is.finite(u$initial_approval)), all(u$initial_approval >= 0))
# Worksite and petitioner strings in FY2022 are full names. Use the source
# strings for the audit and the shared reference for geographic identifiers.
label <- function(x) {
  k <- match(x, toupper(state.name))
  fifelse(is.na(k), x, state.abb[k])
}
u[, `:=`(site = label(work_site_state), petitioner = label(petitioner_state),
         name = gsub("[^A-Z0-9]", "", toupper(employer_name)))]
u[, known := site %in% state.abb]
coverage <- u[, .(rows = .N, approvals = sum(initial_approval),
                 unknown = sum(initial_approval[is.na(site) | site == "N/A"]),
                 known_50 = sum(initial_approval[known])), by = fiscal_year]
fwrite(coverage[order(fiscal_year)], file.path(out, "approval_coverage.csv"))

# Mask observed locations and try a single prior worksite among positive
# initial approvals. A last-four tax ID by itself is never a matching key.
key <- c("name", "tax_id", "petitioner")
audit <- rbindlist(lapply(2019:2024, function(y) {
  training <- u[fiscal_year < y & fiscal_year != 2022 & known & initial_approval > 0 &
                  !is.na(tax_id) & grepl("^[0-9]{4}$", tax_id) & !is.na(name) & nzchar(name) &
                  petitioner %in% state.abb,
                .(predicted = first(site), count = uniqueN(site)), by = key][count == 1L]
  sample <- u[fiscal_year == y & initial_approval > 0 & (known | is.na(site) | site == "N/A")]
  test <- merge(sample, training, by = key, all.x = TRUE)
  stopifnot(nrow(test) == nrow(sample))
  test[, .(approvals = sum(initial_approval), linked = sum(initial_approval[!is.na(predicted)]),
          correct = if (first(known)) sum(initial_approval[!is.na(predicted) & predicted == site]) else NA_real_,
          petitioner_correct = if (first(known)) sum(initial_approval[petitioner == site], na.rm = TRUE) else NA_real_),
       by = .(fiscal_year, known)]
}))
fwrite(audit, file.path(out, "approval_linkage.csv"))

schedule <- as.data.table(read_parquet(path_int("aewr_rate_schedule.parquet")))
schedule <- schedule[reference_year %in% 2017:2024, .(state_fips = state_fips(state_fips), state_name,
                    aewr, start = as.Date(effective_start), end = as.Date(effective_end_exclusive))]
regions <- as.data.table(read_parquet(path_processed("county_year_panel.parquet"),
  col_select = c("state_fips", "aewr_region_id", "year")))
regions <- unique(regions[year == 2024, .(state_fips = state_fips(state_fips), region = aewr_region_id)])
lookup <- merge(unique(schedule[, .(state_fips, state_name)]), regions, by = "state_fips")
lookup[, site := state.abb[match(state_name, state.name)]]
stopifnot(nrow(lookup) == 48, !anyNA(lookup), !anyDuplicated(lookup$site))
grid <- CJ(state_fips = lookup$state_fips, fiscal_year = 2018:2024)
grid[, `:=`(from = as.Date(sprintf("%d-10-01", fiscal_year - 1L)), until = as.Date(sprintf("%d-10-01", fiscal_year)))]
dates <- merge(grid, schedule, by = "state_fips", allow.cartesian = TRUE)[start < until & end > from]
dates[, days := as.integer(pmin(end, until) - pmax(start, from))]
id <- c("state_fips", "fiscal_year")
rates <- dates[, .(ref = weighted.mean(log(aewr), days),
                   full = sum(days) == as.integer(first(until) - first(from))), by = id]
stopifnot(nrow(rates) == nrow(grid), all(rates$full))
cases <- as.data.table(read_parquet(path_int("downstream", "case_cohorts.parquet"),
  col_select = c("state_fips", "fiscal_year", "case_number", "req", "cert0")))
cases <- cases[fiscal_year %in% 2018:2024 & !is.na(state_fips)]
stopifnot(!anyDuplicated(cases$case_number), all(is.finite(cases$req)))
counts <- cases[, .(requested = sum(req), certified = sum(cert0)), by = .(state_fips = state_fips(state_fips), fiscal_year)]
approved <- merge(u[fiscal_year != 2022], lookup, by = "site")[,
            .(initial = sum(initial_approval), total = sum(total_approval)), by = id]
z <- merge(merge(merge(rates, counts, by = id), approved, by = id, all.x = TRUE), lookup, by = "state_fips")
setorder(z, state_fips, fiscal_year)
stopifnot(nrow(z) == 48 * 7, !anyDuplicated(z, by = id), all(is.na(z$initial) == (z$fiscal_year == 2022)))
z[, `:=`(current = ref - shift(ref), baseline = certified[1]), by = state_fips]
z[, future := shift(current, type = "lead"), by = state_fips]
stopifnot(all(z$baseline > 0))
outcomes <- c("requested", "certified", "initial", "total")
for (v in outcomes) {
  z[, (paste0("d_", v)) := log1p(get(v)) - shift(log1p(get(v))), by = state_fips]
}
z[, wedge := d_initial - d_certified]
fit <- function(y, weighting, spec) {
  s <- copy(z[is.finite(d_initial)])
  if (spec == "lead") s <- s[is.finite(future)]
  if (spec == "all_DOL") s <- copy(z[is.finite(current)])
  s[, `:=`(w = if (weighting == "equal") 1 else baseline, outcome = get(y))]
  f <- if (spec == "lead") outcome ~ current + future | state_fips + fiscal_year else
    outcome ~ current | state_fips + fiscal_year
  estimate <- function(d) coef(feols(f, data = d, weights = ~w))
  b <- estimate(s)
  r <- unique(s$region)
  drops <- do.call(cbind, lapply(r, function(k) estimate(s[region != k])))
  se <- sqrt((length(r) - 1) / length(r) * rowSums((drops - rowMeans(drops))^2))
  data.table(spec, weighting, series = y, term = names(b), n = nrow(s), regions = length(r),
             slope = unname(b), jack_se = se, min_drop = apply(drops, 1, min), max_drop = apply(drops, 1, max))
}
results <- rbindlist(lapply(c("equal", "FY2018"), function(w) {
  a <- rbindlist(lapply(c(paste0("d_", outcomes), "wedge"), function(y) {
    rbind(fit(y, w, "matched"), fit(y, w, "lead"))
  }))
  rbind(a, fit("d_requested", w, "all_DOL"), fit("d_certified", w, "all_DOL"))
}))
stopifnot(nrow(results) == 34, all(is.finite(results$jack_se)), all(results[spec == "matched", n] == 192))
print(results[spec == "matched"], digits = 3)
fwrite(results, file.path(out, "approval_changes.csv"))
