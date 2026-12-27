# June 2015. Scheduled positions, shipments and quotes are separate checks.
source("code/paths.R")
source("code/c00_shared/geography.R")
suppressPackageStartupMessages({
  library(arrow)
  library(data.table)
})
setDTthreads(4L)
out <- path_root("explorations", "pre2025")
years <- 2004:2024
district <- data.table(county_fips = county_fips(c("06053", "06087", "06079", "06083")),
                       area = c("SW", "SW", "SM", "SM"))
job <- as.data.table(read_parquet(path_int("downstream", "case_cohorts.parquet"),
  col_select = c("fiscal_year", "case_number", "filer", "decision", "begin", "cert0", "job_title", "state_fips")))
job <- job[state_fips(state_fips) == "06" & grepl("berr", job_title, ignore.case = TRUE) &
           decision < as.Date("2015-06-09") & cert0 > 0 & begin %between% as.Date(c("2015-05-01", "2015-06-30"))]
sites <- as.data.table(read_parquet(path_int("h2a_disclosure_records.parquet"),
  col_select = c("fiscal_year", "case_number", "worksite_city")))
j <- merge(job, unique(sites), by = c("fiscal_year", "case_number"), all.x = TRUE)
j[, area := fcase(worksite_city %in% c("Moss Landing", "Watsonville", "Salinas", "Castroville"), "SW",
                  worksite_city %in% c("Nipomo", "Santa Maria"), "SM")]
j[, exposed := begin >= as.Date("2015-06-09")]
stopifnot(!anyDuplicated(j$case_number), !anyNA(j$area), all(j[exposed == TRUE, begin] == as.Date("2015-06-15")))
e <- as.data.table(read_parquet(path_int("downstream", "qcew_county_month_4digit.parquet")))
e <- e[industry_code == "1113" & year %in% 2012:2014 & month == 6 & disclosed == TRUE]
e[, county_fips := county_fips(county_fips)]
e <- merge(e, district, by = "county_fips")
stopifnot(nrow(e) == 12L, !anyDuplicated(e, by = c("county_fips", "year")))
support <- j[, .(cases = .N, filers = uniqueN(filer), broad = sum(cert0),
                 named = sum(cert0[grepl("strawberr", job_title, ignore.case = TRUE)]),
                 shared_filer = sum(cert0[filer %in% j[exposed == TRUE, .(k = uniqueN(area)), by = filer][k > 1, filer]])),
             by = .(area, exposed)]
support <- merge(support, e[, .(baseline = sum(emp) / 3), by = area], by = "area")
support[, `:=`(broad_per_1k = 1000 * broad / baseline, named_per_1k = 1000 * named / baseline)]
print(support)
fwrite(support, file.path(out, "outage_support.csv"))

weather <- rbindlist(lapply(as.vector(outer(years, 5:7, function(y, m) sprintf("%d%02d.parquet", y, m))), function(f) {
  w <- as.data.table(read_parquet(path_raw("epinoaa_nclimgrid", f)))
  w[region_type == "cty" & !is.na(date) & fips %in% district$county_fips,
    .(county_fips = county_fips(fips), date = as.Date(date), high = as.numeric(tmax), rain = as.numeric(prcp))]
}))
weather <- merge(weather, district, by = "county_fips")
stopifnot(nrow(weather) == 4L * 92L * length(years), all(complete.cases(weather)))
weather[, `:=`(year = year(date), day = as.integer(date - as.Date(sprintf("%d-06-15", year(date)))))]
movement <- as.data.table(read_parquet(path_int("ams_movement_daily.parquet"),
  col_select = c("year", "report_date", "commodity", "district_raw", "state_fips", "is_import",
                 "pounds", "movement_source", "is_export")))
fob <- as.data.table(read_parquet(path_int("ams_shipping_point_daily.parquet"),
  col_select = c("year", "report_date", "commodity", "district_raw", "state_fips",
                 "sku_key", "log_price", "has_valid_price")))
daily <- function(x) {
  z <- x[year %in% years & month(report_date) %in% 5:7 & commodity %in% c("Strawberries", "Cherries")]
  z[, area := fcase(district_raw == "SALINAS-WATSONVILLE CALIFORNIA", "SW",
                    district_raw == "SANTA MARIA CALIFORNIA", "SM",
                    state_fips == "53", "WA", state_fips == "41", "OR", default = "other")]
  z[, day := as.integer(report_date - as.Date(sprintf("%d-06-15", year))) +
          fifelse(commodity == "Cherries", 6L, 0L)]
  z
}
m <- daily(movement[movement_source == "truck_air_boat" & is_export == FALSE])
p <- daily(fob[has_valid_price == TRUE & is.finite(log_price)])
terminal <- as.data.table(read_parquet(path_int("ams_terminal_market_sku_weekly.parquet"),
  col_select = c("year", "week_min_date", "week_max_date", "commodity", "sku_key",
                 "hub_city", "mean_log_price")))
tq <- terminal[year %in% years & commodity == "Strawberries" & is.finite(mean_log_price)]
tq[, `:=`(lo = as.integer(week_min_date - as.Date(sprintf("%d-06-15", year))),
          hi = as.integer(week_max_date - as.Date(sprintf("%d-06-15", year))))]
paired <- function(x, keys) {
  a <- x[, .(v = mean(price)), by = c(keys, "post")][, post := fifelse(post, "after", "before")]
  z <- merge(a[post == "after"], a[post == "before"], by = keys)
  z[, .(pairs = .N, price = mean(v.x - v.y)), by = .(year, area)]
}
contrast <- function(crop, a, b, label, left, right, end) {
  # Baseline and comparison intervals are [left,left+14) and [right,end).
  tab <- data.table(year = years, crop, label)
  flow <- m[commodity == crop & (day %between% c(left, left + 13L) | day %between% c(right, end - 1L))]
  flow[, post := day >= right]
  volume <- function(z) {
    z[, .(dates = uniqueN(report_date), pounds = sum(pounds)), by = .(year, post, area)]
  }
  v <- rbind(volume(flow[area %in% c(a, b)]), volume(copy(flow)[, area := "all"]),
             volume(copy(flow[is_import == TRUE])[, area := "imports"]))
  v <- dcast(v, year + area ~ post, value.var = c("dates", "pounds"))
  v[dates_FALSE >= 7 & dates_TRUE >= (end - right) / 2 & pounds_FALSE > 0 & pounds_TRUE > 0,
    delta := log((pounds_TRUE / (end - right)) / (pounds_FALSE / 14))]
  col <- function(d, what, place) {
    u <- d[area == place]
    u[[what]][match(years, u$year)]
  }
  diff <- function(d, what) col(d, what, a) - col(d, what, b)
  tab[, `:=`(pre_a = col(v, "dates_FALSE", a), pre_b = col(v, "dates_FALSE", b),
             post_a = col(v, "dates_TRUE", a), post_b = col(v, "dates_TRUE", b),
             delta_a = col(v, "delta", a), delta_b = col(v, "delta", b),
             relative = diff(v, "delta"), market = col(v, "delta", "all"), imports = col(v, "delta", "imports"))]
  if (crop == "Strawberries") {
    w <- weather[, lapply(.SD, function(y) mean(y[day >= right & day < end]) -
                              mean(y[day >= left & day < left + 14])),
                 by = .(year, area), .SDcols = c("high", "rain")]
    f <- paired(p[commodity == crop & area %in% c(a, b) &
                  (day %between% c(left, left + 13L) | day %between% c(right, end - 1L)),
                  .(year, area, sku_key, price = log_price, post = day >= right)], c("year", "area", "sku_key"))
    t <- paired(tq[(lo >= left & hi < left + 14) | (lo >= right & hi < end),
                   .(year, area = "all", hub_city, sku_key, price = mean_log_price, post = lo >= right)],
                c("year", "area", "hub_city", "sku_key"))
    tab[, `:=`(temp = diff(w, "high"), precip = diff(w, "rain"), fob = diff(f, "price"),
               fob_a = col(f, "pairs", a), fob_b = col(f, "pairs", b),
               terminal = col(t, "price", "all"), terminal_n = col(t, "pairs", "all"))]
  }
  tab
}
periods <- list(lead = c(-28, -14, 0), pre_outage = c(-34, -20, -6),
                first = c(-14, 0, 7), second = c(-14, 7, 14),
                two = c(-14, 0, 14), clean = c(-20, 0, 14), recovery = c(-14, 14, 28), four = c(-14, 0, 28))
obs <- rbindlist(lapply(names(periods), function(k) {
  z <- periods[[k]]
  rbind(contrast("Strawberries", "SW", "SM", k, z[1], z[2], z[3]),
        contrast("Cherries", "WA", "OR", k, z[1], z[2], z[3]), fill = TRUE)
}))
stopifnot(!anyDuplicated(obs, by = c("year", "crop", "label")), nrow(obs) == 2 * length(years) * length(periods))
fwrite(obs, file.path(out, "outage_windows.csv"))
check <- function(d, metric, adjust = FALSE) {
  z <- d[is.finite(get(metric)), .(y = get(metric), year, temp, precip)]
  result <- data.table(metric, adjust, others = sum(z$year != 2015), observed = NA_real_,
                       predicted = NA_real_, residual = NA_real_, other_rms = NA_real_, as_large = NA_integer_)
  if (!2015 %in% z$year || nrow(z) < 8) return(result)
  z[, error := vapply(year, function(k) {
    train <- z[year != k]
    pred <- if (adjust) predict(lm(y ~ temp + precip, data = train), z[year == k]) else mean(train$y)
    z[year == k, y] - pred
  }, numeric(1))]
  event <- z[year == 2015]
  other <- z[year != 2015, error]
  result[, `:=`(observed = event$y, predicted = event$y - event$error, residual = event$error,
                other_rms = sqrt(mean(other^2)), as_large = sum(abs(other) >= abs(event$error)))]
  result
}
tests <- obs[, rbindlist(lapply(c("relative", "delta_a", "delta_b", "market", "imports", "fob", "terminal"),
                                 function(v) check(.SD, v))), by = .(crop, label)]
tests <- rbind(tests, obs[crop == "Strawberries", check(.SD, "relative", TRUE), by = .(crop, label)])
print(tests[label == "two"], digits = 3)
fwrite(tests, file.path(out, "outage_checks.csv"))
