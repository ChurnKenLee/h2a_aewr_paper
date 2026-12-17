# Shared descriptives

These figures depend only on source artifacts and the shared county panel:

| Script | Output |
| --- | --- |
| `01_h2a_workers.R` | `outputs/figures/fig_line_ts_h2a_workers_certified.png` |
| `02_aewr_p25_map.R` | `outputs/figures/map_aewr_cz_p25_change_from_trend_2022_2008.png` |
| `03_aewr_october_2025.R` | `outputs/figures/fig_aewr_october_2025.{pdf,png}` |

The October 2025 map labels each Farm Labor Survey region with its October 1
field and livestock AEWR from `aewr_rate_schedule.parquet`. The four change
maps subtract that rate from the first October 2 state schedule in
`aewr_occupation_skill_rates.parquet`, in dollars per hour. They use a common
color scale for skill levels I and II for sponsored H-2A workers (including
the housing adjustment) and U.S. workers in corresponding employment.
The new schedule applies by job order submission date. Other wage floors may
determine pay.

All maps outline the same 18 pre-rule regions across the 49 states with an
October 1 FLS rate. Hawaii appears in an inset. The script groups the state boundaries
bundled with the locked `tidycensus` package (`state_laea`) into regions using
`geographic_crosswalks/phil/aewr_regions.csv` and `fls_region.parquet`.
See the [October 2025 rule](https://www.govinfo.gov/content/pkg/FR-2025-10-02/pdf/2025-19365.pdf)
and the [DOL rate archive](https://flag.dol.gov/wage-data/adverse-effect-wage-rates).

Run:

```sh
./scripts/run_descriptives.sh
```

`panel_iv_intuition.py` is an interactive Marimo notebook that is not part of
the runner and writes nothing. It reads the panel-IV county-year panel, the
wage-reform case file and the AEWR and FLS region tables, and shows the
region-year AEWR variation, the cluster-year first stage, region-year reduced
forms, the concentration of H-2A use, whether the AEWR binds, and regional case
studies. Open it with:

```sh
uv run --no-sync marimo edit code/descriptives/panel_iv_intuition.py
```
