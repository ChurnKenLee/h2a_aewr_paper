# Purpose: Define every candidate the harness runs. Each builder returns a spec:
# a panel with an outcome, the keys that link it to an exposure table, fixed
# effects and a cluster. Post-inspection exploratory work.
# Inputs: data/processed/food_prices/panel_*.parquet,
#         data/intermediate/{ams_terminal_market_sku_weekly,ams_shipping_point_daily,
#         ams_retail_specialty_crops_weekly}.parquet,
#         data/intermediate/price_effects/*.parquet,
#         code/designs/food_prices/sources/crop_crosswalk.csv
# Outputs: none (sourced by the numbered scripts)

source(file.path("explorations", "price_effects", "harness.R"))

read_px <- function(name) as.data.table(read_parquet(file.path(PX_DIR, paste0(name, ".parquet"))))
read_fp <- function(name, cols) {
  as.data.table(read_parquet(file.path(FP_DIR, paste0(name, ".parquet")), col_select = tidyselect::all_of(cols)))
}

TIER <- fromJSON(file.path(PX_DIR, "tier_factors.json"))
RHO_FARM <- TIER$farm_gate$rho_full
RHO_WHOLESALE <- TIER$wholesale$rho_full
RHO_RETAIL <- TIER$retail$rho_full
PRODUCE <- c("hand_harvested", "import_placebo")

# Inner-join the static exposure (rule fully binding) by cell and calendar
# month; cells without sourcing weights drop out.
attach_static <- function(d, month_tab, keys) {
  st <- month_tab[, c(keys, "month", paste0(VARIANTS, "_static")), with = FALSE]
  setnames(st, paste0(VARIANTS, "_static"), paste0("S_", VARIANTS))
  merge(d, st, by = c(keys, "month"), sort = FALSE)
}

make_spec <- function(id, label, route, tier, data, keys, exposure_k, fe, rho_full, expected,
                      outcome = "mean_log_price", cluster = "canonical_crop", weights = NULL,
                      dose_mode = "phase_in", variants = VARIANTS, placebo_years = NULL,
                      loo_col = NULL) {
  list(
    id = id, label = label, route = route, tier = tier, data = data, keys = keys,
    exposure_k = exposure_k, fe = fe, rho_full = rho_full, expected = expected,
    outcome = outcome, cluster = cluster, weights = weights, dose_mode = dose_mode,
    variants = variants, placebo_years = placebo_years, loo_col = loo_col
  )
}

# ---------------------------------------------------------------------------
# Exposure tables
# ---------------------------------------------------------------------------
EX <- list(
  crop_k = read_px("exposure_crop_k"), crop_m = read_px("exposure_crop_month"),
  hub_k = read_px("exposure_hub_k"), hub_m = read_px("exposure_hub_month"),
  region_k = read_px("exposure_region_k"), region_m = read_px("exposure_region_month"),
  origin_k = read_px("exposure_origin_k"),
  crop_sector = as.data.table(read_parquet(file.path(FP_DIR, "crop_sector_map.parquet")))
)
# Origin exposure does not vary by calendar month once the rule binds fully.
EX$origin_m <- local({
  u <- unique(EX$origin_k[, c("state_fips", "sector", paste0(VARIANTS, "_static")), with = FALSE])
  u <- u[rep(seq_len(nrow(u)), each = 12L)]
  u[, month := rep(1:12, times = nrow(u) / 12L)]
  u
})

# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------
load_fob <- function() {
  d <- read_fp("panel_fob_sku_monthly", c(
    "year", "month", "canonical_crop", "crop_class", "district_raw", "origin_geo_type",
    "sku_key", "mean_log_price", "n_quotes", "us_share_19_24"
  ))
  d <- d[crop_class %in% PRODUCE]
  d[, ym := year * 100L + month]
  d <- d[ym <= END_YM]
  d[, unit_id := .GRP, by = .(canonical_crop, district_raw, origin_geo_type, sku_key)]
  d[, c("district_raw", "origin_geo_type", "sku_key") := NULL]
  attach_static(d, EX$crop_m, "canonical_crop")
}

load_terminal <- function() {
  d <- read_fp("panel_terminal_hub_sku_monthly", c(
    "year", "month", "hub_city", "canonical_crop", "crop_class", "sku_key",
    "mean_log_price", "n_quotes", "dest_dlog_w_us_s1"
  ))
  d <- d[crop_class %in% PRODUCE]
  d[, ym := year * 100L + month]
  d <- d[ym <= END_YM]
  d[, unit_id := .GRP, by = .(hub_city, canonical_crop, sku_key)]
  d[, sku_key := NULL]
  d
}

load_retail <- function() {
  d <- read_fp("panel_retail_sku_region_monthly", c(
    "year", "month", "region", "is_contiguous_region", "is_national", "canonical_crop",
    "crop_class", "sku_key", "mean_log_price", "total_store_ads", "log_avg_weekly_ads"
  ))
  d <- d[crop_class %in% PRODUCE]
  d[, ym := year * 100L + month]
  d <- d[ym <= END_YM]
  d[, unit_id := .GRP, by = .(region, canonical_crop, sku_key)]
  d
}

crosswalk_map <- function(column) {
  xw <- fread(path_code("designs", "food_prices", "sources", "crop_crosswalk.csv"))
  rbindlist(lapply(seq_len(nrow(xw)), function(i) {
    toks <- trimws(strsplit(xw[[column]][i], "|", fixed = TRUE)[[1]])
    toks <- toks[nzchar(toks)]
    if (length(toks) == 0L) return(NULL)
    data.table(commodity = toks, canonical_crop = xw$canonical_crop[i], crop_class = xw$crop_class[i])
  }))[, .SD[1], by = commodity]
}

# Same hub, same item, different U.S. origin states (monthly).
load_origin_pairs <- function() {
  d <- as.data.table(read_parquet(
    path_int("ams_terminal_market_sku_weekly.parquet"),
    col_select = c("year", "month", "hub_city", "is_balanced_core_hub", "origin_geo_type",
                   "state_fips", "commodity", "sku_key", "n_quotes", "mean_log_price")
  ))
  d <- d[is_balanced_core_hub == TRUE & origin_geo_type == "us_single_state"]
  d <- merge(d, crosswalk_map("ams_commodities"), by = "commodity")
  d <- d[crop_class %in% PRODUCE]
  d <- d[, .(mean_log_price = sum(mean_log_price * n_quotes) / sum(n_quotes), n_quotes = sum(n_quotes)),
         by = .(year, month, hub_city, canonical_crop, sku_key, state_fips)]
  d[, ym := year * 100L + month]
  d <- d[ym <= END_YM]
  d <- merge(d, EX$crop_sector[, .(canonical_crop, sector)], by = "canonical_crop")
  d[, unit_id := .GRP, by = .(hub_city, canonical_crop, sku_key, state_fips)]
  d[, hub_crop_ym := .GRP, by = .(hub_city, canonical_crop, ym)]
  d[, sku_key := NULL]
  attach_static(d, EX$origin_m, c("state_fips", "sector"))
}

load_movement_state <- function() {
  d <- read_fp("panel_movement_state_crop_monthly", c(
    "year", "month", "state_fips", "canonical_crop", "crop_class", "state_lbs",
    "log_state_lbs", "state_share_of_us"
  ))
  d <- d[crop_class %in% PRODUCE]
  d[, ym := year * 100L + month]
  d <- d[ym <= END_YM]
  d <- merge(d, EX$crop_sector[, .(canonical_crop, sector)], by = "canonical_crop")
  d[, unit_id := .GRP, by = .(state_fips, canonical_crop)]
  attach_static(d, EX$origin_m, c("state_fips", "sector"))
}

# Reporter's supply description at shipping points, on a 1 (very light) to
# 7 (very heavy) scale; free-text comments are left out.
load_supply_tone <- function() {
  d <- as.data.table(read_parquet(
    path_int("ams_shipping_point_daily.parquet"),
    col_select = c("year", "month", "origin_geo_type", "state_fips", "commodity", "supply_tone")
  ))
  scale <- c("VERY LIGHT" = 1, "LIGHT" = 2, "FAIRLY LIGHT" = 3, "MODERATE" = 4,
             "FAIRLY HEAVY" = 5, "HEAVY" = 6, "VERY HEAVY" = 7)
  # AMS writes the standard terms with or without a trailing period; "NONE" means no comment.
  d[, tone := scale[sub("\\.$", "", toupper(trimws(supply_tone)))]]
  d <- d[!is.na(tone) & origin_geo_type == "us_single_state"]
  d <- merge(d, crosswalk_map("ams_commodities"), by = "commodity")
  d <- d[crop_class %in% PRODUCE]
  d <- d[, .(supply_tone_index = mean(tone), n_reports = .N), by = .(year, month, state_fips, canonical_crop)]
  d[, ym := year * 100L + month]
  d <- d[ym <= END_YM]
  d <- merge(d, EX$crop_sector[, .(canonical_crop, sector)], by = "canonical_crop")
  d[, unit_id := .GRP, by = .(state_fips, canonical_crop)]
  attach_static(d, EX$origin_m, c("state_fips", "sector"))
}

# Lowest advertised price in the week's range, by region, item and month.
load_retail_low_price <- function() {
  d <- as.data.table(read_parquet(
    path_int("ams_retail_specialty_crops_weekly.parquet"),
    col_select = c("year", "month", "region", "is_contiguous_region", "commodity", "sku_key",
                   "store_count", "price_range")
  ))
  d <- d[is_contiguous_region == TRUE & !is.na(price_range) & nzchar(price_range)]
  d[, low := suppressWarnings(as.numeric(sub("^\\s*([0-9.]+).*$", "\\1", price_range)))]
  d <- d[is.finite(low) & low > 0]
  d <- merge(d, crosswalk_map("retail_commodities"), by = "commodity")
  d[, w := pmax(fcoalesce(as.numeric(store_count), 1), 1)]
  d[, .(log_low_price = sum(log(low) * w) / sum(w)), by = .(year, month, region, canonical_crop, sku_key)]
}

# Composition-adjusted crop-by-month price index: each item's log price minus
# that item's own mean, averaged over items with the tier's weights.
crop_index <- function(d, weight_col, value_name) {
  x <- d[, .(unit_id, canonical_crop, year, month, ym, y = mean_log_price, w = as.numeric(get(weight_col)))]
  x[, y := y - weighted.mean(y, w), by = unit_id]
  x <- x[, .(v = weighted.mean(y, w)), by = .(canonical_crop, year, month, ym)]
  setnames(x, "v", value_name)
  x
}

# ---------------------------------------------------------------------------
# Candidate list. Loaded once; the numbered scripts pick from it.
# ---------------------------------------------------------------------------
build_candidates <- function() {
  fob <- load_fob()
  tm <- load_terminal()
  rt <- load_retail()
  tm_hub <- attach_static(tm, EX$hub_m, c("hub_city", "canonical_crop"))
  tm_nat <- attach_static(tm, EX$crop_m, "canonical_crop")
  rt_reg <- attach_static(rt[is_contiguous_region == TRUE], EX$region_m, c("region", "canonical_crop"))
  rt_nat <- attach_static(rt[is_national == TRUE], EX$crop_m, "canonical_crop")

  low <- load_retail_low_price()
  rt_low <- merge(rt_reg, low, by = c("year", "month", "region", "canonical_crop", "sku_key"))

  idx <- Reduce(function(a, b) merge(a, b, by = c("canonical_crop", "year", "month", "ym"), all = TRUE), list(
    crop_index(fob, "n_quotes", "idx_fob"),
    crop_index(tm_nat, "n_quotes", "idx_terminal"),
    crop_index(rt_nat, "total_store_ads", "idx_retail")
  ))
  idx[, `:=`(spread_farm_wholesale = idx_terminal - idx_fob, spread_wholesale_retail = idx_retail - idx_terminal)]
  idx[, unit_id := .GRP, by = canonical_crop]
  idx <- attach_static(idx, EX$crop_m, "canonical_crop")

  mv <- load_movement_state()
  tone <- load_supply_tone()
  pairs <- load_origin_pairs()

  fe_nat <- "unit_id^month + ym"
  fe_hub <- "unit_id^month + canonical_crop^ym + hub_city^ym"
  fe_reg <- "unit_id^month + canonical_crop^ym + region^ym"
  price_up <- "positive: a cost cut that is passed on lowers price"

  specs <- list(
    make_spec("A1", "Farm gate, all produce, market-level exposure", "A", "farm_gate", fob,
              "canonical_crop", EX$crop_k, fe_nat, RHO_FARM, price_up, weights = "n_quotes"),
    make_spec("A2", "Farm gate, crop-months at least 75% U.S.-sourced", "A", "farm_gate",
              fob[us_share_19_24 >= 0.75], "canonical_crop", EX$crop_k, fe_nat, RHO_FARM, price_up,
              weights = "n_quotes"),
    make_spec("A3", "Wholesale, hub-by-crop exposure", "A", "wholesale", tm_hub,
              c("hub_city", "canonical_crop"), EX$hub_k, fe_hub, RHO_WHOLESALE, price_up, weights = "n_quotes"),
    make_spec("A4", "Retail advertised price, region-by-crop exposure", "A", "retail", rt_reg,
              c("region", "canonical_crop"), EX$region_k, fe_reg, RHO_RETAIL, price_up,
              weights = "total_store_ads", placebo_years = 2011L:2023L),
    make_spec("A5a", "Farm gate, within crop and year across seasons", "A", "farm_gate", fob,
              "canonical_crop", EX$crop_k, "unit_id^month + ym + canonical_crop^year", RHO_FARM, price_up,
              weights = "n_quotes"),
    make_spec("A5b", "Wholesale, within crop and year across seasons", "A", "wholesale", tm_nat,
              "canonical_crop", EX$crop_k, "unit_id^month + ym + canonical_crop^year", RHO_WHOLESALE,
              price_up, weights = "n_quotes"),
    make_spec("A6", "Same hub and item, U.S. origin pairs (market-integration check)", "A", "wholesale",
              pairs, c("state_fips", "sector"), EX$origin_k, "unit_id^month + hub_crop_ym", RHO_WHOLESALE,
              "zero if one price holds within a hub", weights = "n_quotes"),
    make_spec("A8a", "Farm-to-wholesale price spread", "A", "spread", idx[!is.na(spread_farm_wholesale)],
              "canonical_crop", EX$crop_k, "unit_id^month + ym", RHO_FARM,
              "negative if the farm price falls and the wholesale price does not",
              outcome = "spread_farm_wholesale"),
    make_spec("A8b", "Wholesale-to-retail price spread", "A", "spread", idx[!is.na(spread_wholesale_retail)],
              "canonical_crop", EX$crop_k, "unit_id^month + ym", RHO_FARM,
              "negative if the wholesale price falls and the retail price does not",
              outcome = "spread_wholesale_retail", placebo_years = 2011L:2023L),
    make_spec("A9a", "Retail promotion frequency (stores advertising)", "A", "retail_other", rt_reg,
              c("region", "canonical_crop"), EX$region_k, fe_reg, NA_real_,
              "negative: a cost cut raises promotion", outcome = "log_avg_weekly_ads",
              placebo_years = 2011L:2023L),
    make_spec("A9b", "Retail promotion depth (lowest advertised price)", "A", "retail", rt_low,
              c("region", "canonical_crop"), EX$region_k, fe_reg, RHO_RETAIL, price_up,
              outcome = "log_low_price", weights = "total_store_ads", placebo_years = 2014L:2023L),
    make_spec("B1a", "Origin shipments (log pounds)", "B", "quantity", mv[!is.na(log_state_lbs)],
              c("state_fips", "sector"), EX$origin_k, "unit_id^month + canonical_crop^ym", NA_real_,
              "negative: a cost cut raises shipments", outcome = "log_state_lbs", cluster = "state_fips",
              loo_col = "state_fips"),
    make_spec("B1b", "Origin share of U.S. shipments", "B", "quantity", mv[!is.na(state_share_of_us)],
              c("state_fips", "sector"), EX$origin_k, "unit_id^month + canonical_crop^ym", NA_real_,
              "negative: a cost cut raises the origin's share", outcome = "state_share_of_us",
              cluster = "state_fips", loo_col = "state_fips"),
    make_spec("B1c", "Shipping-point supply description (1 very light to 7 very heavy)", "B", "quantity",
              tone, c("state_fips", "sector"), EX$origin_k, "unit_id^month + canonical_crop^ym", NA_real_,
              "negative: a cost cut makes supply heavier", outcome = "supply_tone_index",
              cluster = "state_fips", weights = "n_reports", loo_col = "state_fips")
  )
  names(specs) <- vapply(specs, function(s) s$id, character(1))
  list(specs = specs, index = idx, terminal = tm)
}
