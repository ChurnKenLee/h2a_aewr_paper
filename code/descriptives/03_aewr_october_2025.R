# Map the October 1 regional AEWR and the first October 2 state rate changes.
here::i_am("code/paths.R")
source(here::here("code", "paths.R"))
source(path_code("c00_shared", "geography.R"))
library(arrow)
library(dplyr)
library(ggplot2)
library(sf)

rule_date <- as.Date("2025-10-02")
region_names <- read_parquet(
  path_int("fls_region.parquet"), col_select = c(aewr_region_id, region_name)
) %>% distinct()
regions <- readr::read_csv(
  path_raw("geographic_crosswalks", "phil", "aewr_regions.csv"),
  col_types = readr::cols(.default = readr::col_character())
) %>%
  mutate(aewr_region_id = aewr_region_id(aewr_region_num)) %>%
  left_join(region_names, by = "aewr_region_id", relationship = "many-to-one") %>%
  select(state_abbrev, region_name) %>%
  add_row(state_abbrev = "HI", region_name = "Hawaii")
fips <- readr::read_csv(
  path_raw("geographic_crosswalks", "phil", "fips_codes.csv"),
  col_types = readr::cols(.default = readr::col_character())
) %>% transmute(state_fips = state_fips(fips), state_abbrev)

old <- read_parquet(path_int("aewr_rate_schedule.parquet")) %>%
  filter(effective_start <= rule_date - 1,
         is.na(effective_end_exclusive) | effective_end_exclusive > rule_date - 1) %>%
  select(state_fips, prior = aewr) %>%
  left_join(fips, by = "state_fips", relationship = "one-to-one") %>%
  left_join(regions, by = "state_abbrev", relationship = "one-to-one")
stopifnot(nrow(old) == 49L, setequal(old$state_abbrev, setdiff(state.abb, "AK")),
          !anyNA(old), all(is.finite(old$prior)),
          nrow(distinct(old, region_name, prior)) == 18L, n_distinct(old$region_name) == 18L)

changes <- read_parquet(path_int("aewr_occupation_skill_rates.parquet")) %>%
  filter(effective_start == rule_date, soc_code == "FIELD_LIVESTOCK_COMBINED") %>%
  inner_join(old, by = "state_fips", relationship = "many-to-one") %>%
  mutate(delta = round(hourly_aewr - prior, 2),
         worker = factor(worker_category, c("H2A", "US"), c("H-2A workers", "U.S. workers")),
         skill = factor(skill_level, 1:2, c("Level I", "Level II")))
stopifnot(nrow(changes) == 4L * nrow(old), !anyNA(changes[c("delta", "skill", "worker")]),
          all(is.finite(changes$delta)),
          !anyDuplicated(changes[c("state_fips", "worker_category", "skill_level")]))

# The project-locked tidycensus package includes shoreline-clipped state
# polygons in an equal-area projection, with Hawaii already inset and enlarged.
states <- tidycensus::state_laea %>%
  transmute(state_fips = state_fips(GEOID)) %>%
  inner_join(old, by = "state_fips", relationship = "one-to-one")
# Move the Hawaiian inset west to keep the Gulf Coast clear.
hawaii_index <- which(states$state_abbrev == "HI")
st_geometry(states)[hawaii_index] <- st_geometry(states)[hawaii_index] + c(-950000, 300000)
outlines <- states %>%
  group_by(region_name, prior) %>%
  summarise(geometry = st_union(geometry), .groups = "drop")
stopifnot(setequal(states$state_fips, old$state_fips), nrow(states) == 49L,
          nrow(outlines) == 18L, !any(st_is_empty(states)), !any(st_is_empty(outlines)))

# Anchor labels in each region. Shift crowded eastern labels into the Atlantic.
anchors <- tibble::tribble(
  ~region_name,       ~lon,  ~lat,     ~dx,     ~dy,
  "Pacific",        -120.6,  45.5,       0,       0,
  "California",     -119.9,  36.8, -445000,  -50000,
  "Mountain I",     -110.8,  45.1,       0,       0,
  "Mountain II",    -111.6,  39.0,       0,       0,
  "Mountain III",   -109.0,  34.2,       0,       0,
  "Northern Plains",-100.4,  44.9,       0,       0,
  "Southern Plains", -99.2,  32.9,       0,       0,
  "Lake",            -89.8,  45.1,       0,       0,
  "Cornbelt I",      -85.3,  40.7,       0,       0,
  "Cornbelt II",     -93.7,  40.6,       0,       0,
  "Delta",           -91.3,  33.6,       0,       0,
  "Southeast",       -83.8,  32.6,       0,  -50000,
  "Florida",         -82.1,  28.2,  445000,  -90000,
  "Appalachian I",   -78.8,  36.4,  610000, -110000,
  "Appalachian II",  -86.1,  36.9,       0,       0,
  "Northeast I",     -74.7,  43.3,  710000,  315000,
  "Northeast II",    -76.6,  40.7,  620000,   10000
)
xy <- anchors %>% st_as_sf(coords = c("lon", "lat"), crs = 4326) %>%
  st_transform(st_crs(states)) %>% st_coordinates()
hi_point <- st_coordinates(st_point_on_surface(st_geometry(states)[hawaii_index]))
labels <- anchors %>%
  mutate(x = xy[, "X"], y = xy[, "Y"]) %>%
  add_row(region_name = "Hawaii", x = hi_point[1, "X"], y = hi_point[1, "Y"],
          dx = -490000, dy = -120000) %>%
  left_join(st_drop_geometry(outlines), by = "region_name", relationship = "one-to-one") %>%
  mutate(label = sprintf("%s\n$%.2f", region_name, prior))
stopifnot(setequal(labels$region_name, outlines$region_name), !anyNA(labels$prior))

map_coord <- coord_sf(crs = st_crs(states), datum = NA, expand = FALSE,
                      xlim = c(-2490000, 3050000), ylim = c(-2180000, 825000))
map_theme <- theme_void(base_size = 12) +
  theme(plot.title = element_text(face = "bold", size = 15),
        plot.subtitle = element_text(size = 10, margin = margin(b = 3)),
        plot.title.position = "plot", plot.margin = margin(8, 13, 1, 13))
region_lines <- geom_sf(data = outlines, fill = NA, colour = "#263c46", linewidth = 0.38)

before <- ggplot(states) +
  geom_sf(aes(fill = prior), colour = "white", linewidth = 0.23) +
  region_lines +
  geom_segment(data = filter(labels, dx != 0 | dy != 0),
               aes(x = x, y = y, xend = x + dx, yend = y + dy),
               colour = "#3b5057", linewidth = 0.3) +
  geom_text(data = filter(labels, dx == 0, dy == 0),
            aes(x = x, y = y, label = label),
            size = 3.1, lineheight = 0.93, colour = "#10282e") +
  geom_label(data = filter(labels, dx != 0 | dy != 0),
             aes(x = x + dx, y = y + dy, label = label),
             size = 3.1, lineheight = 0.93, colour = "#10282e", linewidth = 0,
             fill = scales::alpha("white", 0.88), label.padding = grid::unit(0.05, "lines")) +
  scale_fill_gradient(low = "#f3f6ed", high = "#83b9b1", guide = "none") +
  map_coord + map_theme +
  labs(title = "Field and livestock AEWRs on October 1, 2025",
       subtitle = "Published rate per hour in each Farm Labor Survey region")

# Draw the same state and region boundaries in all four panels. A common
# diverging scale places zero at white and preserves comparable magnitudes.
change_states <- states %>%
  select(state_fips) %>%
  left_join(select(changes, state_fips, worker, skill, delta),
            by = "state_fips", relationship = "one-to-many")
stopifnot(all(changes$delta >= -9 & changes$delta <= 3))
delta_map <- ggplot(change_states) +
  geom_sf(aes(fill = delta), colour = "white", linewidth = 0.22) +
  region_lines +
  facet_grid(worker ~ skill, switch = "y") +
  scale_fill_gradientn(
    colours = c("#174770", "#548eb4", "#a1c6da", "#faf8f1", "#e7a06f", "#b85a34"),
    values = scales::rescale(c(-9, -6, -3, 0, 1.5, 3), from = c(-9, 3)),
    limits = c(-9, 3), breaks = c(-9, -6, -3, 0, 3),
    labels = function(x) ifelse(x > 0, paste0("+", x), x),
    name = "Change ($/hour)",
    guide = guide_colourbar(barwidth = grid::unit(65, "mm"), barheight = grid::unit(3, "mm"))
  ) +
  map_coord + map_theme +
  labs(title = "Change under the October 2 rule",
       subtitle = "First state rate for job orders submitted on or after October 2, minus the October 1 rate ($/hour)",
       caption = paste(
         "Dark borders mark pre-rule regions. Thin white lines mark states within a region. Hawaii is inset.",
         "H-2A rates include the housing adjustment. The 49 states shown have a comparable pre-rule rate.",
         "Sources: U.S. Department of Labor AEWR schedules and tidycensus state boundaries.",
         sep = "\n")) +
  theme(strip.text = element_text(size = 11, face = "bold"),
        strip.text.y.left = element_text(angle = 90),
        legend.position = "bottom", legend.title.position = "left",
        plot.caption = element_text(hjust = 0, size = 9, lineheight = 1.14),
        plot.caption.position = "plot")

# Open the output device before drawing so grid measures text at export size.
draw_maps <- function() {
  grid::grid.newpage()
  print(before, vp = grid::viewport(y = 0.80, height = 0.40))
  print(delta_map, vp = grid::viewport(y = 0.30, height = 0.60))
}
grDevices::cairo_pdf(path_figures("fig_aewr_october_2025.pdf"), width = 10, height = 12)
draw_maps()
invisible(dev.off())
grDevices::png(path_figures("fig_aewr_october_2025.png"), width = 10, height = 12,
               units = "in", res = 300, bg = "white")
draw_maps()
invisible(dev.off())
