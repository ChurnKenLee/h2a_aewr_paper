# Crew adjustment, 15-region inference, and distributional CDF-DiD instructions

- Read `README.md`, `design.json`, and `content/designs/crew-adjustment.md`
  before editing. All analyses here are post-inspection; do not describe them
  as preregistrations.
- Keep this branch standalone outside `scripts/run_all.sh` and strictly
  read-only on shared `c01_clean`/`c02_build`/`b01_derived` artifacts and
  `code/designs/policy_2025` inputs (`9` pinned source inputs plus `2`
  reusable filer caches verified bit-for-bit in Stages 01 and 03).
- Never read from `explorations/` or download network inputs; default execution
  via `scripts/run_crew_adjustment.sh` consumes only cached canonical `data/`
  and `outputs/tables/policy_2025/` artifacts.
- Keep geographic identifiers as canonical strings via `h2a.geography`; never
  coerce `state_fips`, `county_fips`, or `aewr_region_id` to numeric storage.
- Always round `filer_cases.certified_workers` to exact integers (`round(0)`)
  for canonical employer count transitions while retaining the raw-float
  comparator row and float-dust audit explicitly.
- Preserve every honest null and diagnostic caveat: the FY2024--FY2025
  pre-policy placebo on small `1--4` farms (`+1.34` to `+1.40` pp at $g > 0$ and
  $g > +0.25$), null medium `5--24` / large `25+` / cap-100 worker-weighted
  CDF-DiD shifts, `AZ--NM` variance concentration (`80.3%`, Bell--McCaffrey
  effective df `1.29`), Arkansas variance concentration (`86.9%` on `net`), and
  idiosyncratic mega-firm exits behind the uncapped $w_0$-weighted left-tail
  shift.
- Never relax `1e-10` fixture validation or independent cross-checks in
  `03_validate_and_publish.py`, or hand-edit generated LaTeX tables, figures,
  or reports.
