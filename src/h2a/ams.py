"""Design-neutral harmonization helpers for USDA AMS MyMarketNews tables."""

from __future__ import annotations

import re

import polars as pl

from h2a.geography import normalize_geo_code

STATE_NAME_TO_FIPS: dict[str, str] = {
    "ALABAMA": "01",
    "ALASKA": "02",
    "ARIZONA": "04",
    "ARKANSAS": "05",
    "CALIFORNIA": "06",
    "COLORADO": "08",
    "CONNECTICUT": "09",
    "DELAWARE": "10",
    "DISTRICT OF COLUMBIA": "11",
    "FLORIDA": "12",
    "GEORGIA": "13",
    "HAWAII": "15",
    "IDAHO": "16",
    "ILLINOIS": "17",
    "INDIANA": "18",
    "IOWA": "19",
    "KANSAS": "20",
    "KENTUCKY": "21",
    "LOUISIANA": "22",
    "LOUSIANA": "22",  # Observed USDA AMS spelling typo
    "MAINE": "23",
    "MARYLAND": "24",
    "MASSACHUSETTS": "25",
    "MICHIGAN": "26",
    "MINNESOTA": "27",
    "MISSISSIPPI": "28",
    "MISSOURI": "29",
    "MONTANA": "30",
    "NEBRASKA": "31",
    "NEVADA": "32",
    "NEW HAMPSHIRE": "33",
    "NEW JERSEY": "34",
    "NEW MEXICO": "35",
    "NEW YORK": "36",
    "NORTH CAROLINA": "37",
    "N CAROLINA": "37",
    "NORTH DAKOTA": "38",
    "N DAKOTA": "38",
    "OHIO": "39",
    "OKLAHOMA": "40",
    "OREGON": "41",
    "PENNSYLVANIA": "42",
    "RHODE ISLAND": "44",
    "SOUTH CAROLINA": "45",
    "S CAROLINA": "45",
    "SOUTH DAKOTA": "46",
    "S DAKOTA": "46",
    "TENNESSEE": "47",
    "TEXAS": "48",
    "UTAH": "49",
    "VERMONT": "50",
    "VIRGINIA": "51",
    "WASHINGTON": "53",
    "WEST VIRGINIA": "54",
    "W VIRGINIA": "54",
    "WISCONSIN": "55",
    "WYOMING": "56",
    "PUERTO RICO": "72",
}

STATE_ABBR_TO_FIPS: dict[str, str] = {
    "AL": "01",
    "AK": "02",
    "AZ": "04",
    "AR": "05",
    "CA": "06",
    "CO": "08",
    "CT": "09",
    "DE": "10",
    "DC": "11",
    "FL": "12",
    "GA": "13",
    "HI": "15",
    "ID": "16",
    "IL": "17",
    "IN": "18",
    "IA": "19",
    "KS": "20",
    "KY": "21",
    "LA": "22",
    "ME": "23",
    "MD": "24",
    "MA": "25",
    "MI": "26",
    "MN": "27",
    "MS": "28",
    "MO": "29",
    "MT": "30",
    "NE": "31",
    "NV": "32",
    "NH": "33",
    "NJ": "34",
    "NM": "35",
    "NY": "36",
    "NC": "37",
    "ND": "38",
    "OH": "39",
    "OK": "40",
    "OR": "41",
    "PA": "42",
    "RI": "44",
    "SC": "45",
    "SD": "46",
    "TN": "47",
    "TX": "48",
    "UT": "49",
    "VT": "50",
    "VA": "51",
    "WA": "53",
    "WV": "54",
    "WI": "55",
    "WY": "56",
    "PR": "72",
}

# Ten metropolitan Terminal Market hubs reporting continuously in every year 2004-2026.
BALANCED_CORE_TERMINAL_HUBS: frozenset[tuple[str, str]] = frozenset(
    {
        ("Atlanta", "GA"),
        ("Baltimore", "MD"),
        ("Bronx", "NY"),
        ("Chicago", "IL"),
        ("Columbia", "SC"),
        ("Detroit", "MI"),
        ("Everett", "MA"),
        ("Los Angeles", "CA"),
        ("Miami", "FL"),
        ("Philadelphia", "PA"),
    }
)

CONTIGUOUS_RETAIL_REGIONS: frozenset[str] = frozenset(
    {
        "Northeast",
        "Southeast",
        "Midwest",
        "Southcentral",
        "Southwest",
        "Northwest",
    }
)

# Multi-state / named sub-state / tricky domestic overrides checked explicitly.
_EXACT_SPECIAL_US_MAP: dict[str, tuple[str, ...]] = {
    "VIDALIA DISTRICT": ("13",),
    "STOCKTON DELTA DISTRICT": ("06",),
    "LONG ISLAND": ("36",),
    "ARKANSAS VALLEY COLORADO": ("08",),
    "APPALACHIA": ("24", "42", "51", "54"),
    "NEW ENGLAND": ("09", "23", "25", "33", "44", "50"),
}

_US_BROAD_REGIONS: frozenset[str] = frozenset(
    {
        "UNITED STATES",
        "WEST COAST",
        "EAST COAST",
        "MID CENTRAL",
        "MIDWEST",
        "SOUTHWEST",
        "SOUTHEAST",
        "NORTHWEST",
        "NORTHEAST",
        "ROCKY MOUNTAIN",
        "UPPER MIDWEST",
    }
)

# Phrases that mention a U.S. state name inside a non-state geographic feature
# or repacking location rather than the state of production.
_FALSE_STATE_PHRASES: tuple[tuple[str, str], ...] = (
    ("ARKANSAS VALLEY COLORADO", "COLORADO"),
    ("REPACKED AT SAN LUIS VALLEY COLORADO SHIPPING POINT", ""),
    ("NEW YORK CITY AREA", ""),
    ("NEW YORK", "NEW YORK"),
)

_IMPORT_KEYWORDS: tuple[str, ...] = (
    "IMPORTS",
    "IMPORT ",
    "CROSSINGS",
    "CROSSING ",
    "PORT OF ENTRY",
    "PORTS OF ENTRY",
    "PORTS OF FREEPORT",
    "MX CROSSINGS",
)

_FOREIGN_ENTITY_TOKENS: tuple[tuple[str, str], ...] = (
    ("MEXICO", "Mexico"),
    ("MX ", "Mexico"),
    ("CANADA", "Canada"),
    ("BRITISH COLUMBIA", "Canada"),
    ("ONTARIO", "Canada"),
    ("QUEBEC", "Canada"),
    ("NEW BRUNSWICK", "Canada"),
    ("CHILE", "Chile"),
    ("PERU", "Peru"),
    ("ECUADOR", "Ecuador"),
    ("BRAZIL", "Brazil"),
    ("ARGENTINA", "Argentina"),
    ("URUGUAY", "Uruguay"),
    ("COLOMBIA", "Colombia"),
    ("CENTRAL AMERICA", "Central America"),
    ("CARIBBEAN", "Caribbean"),
    ("COSTA RICA", "Costa Rica"),
    ("GUATEMALA", "Guatemala"),
    ("HONDURAS", "Honduras"),
    ("NICARAGUA", "Nicaragua"),
    ("PANAMA", "Panama"),
    ("EL SALVADOR", "El Salvador"),
    ("BELIZE", "Belize"),
    ("DOMINICAN REPUBLIC", "Dominican Republic"),
    ("JAMAICA", "Jamaica"),
    ("HAITI", "Haiti"),
    ("SOUTH AFRICA", "South Africa"),
    ("NEW ZEALAND", "New Zealand"),
    ("AUSTRALIA", "Australia"),
    ("ITALY", "Italy"),
    ("SPAIN", "Spain"),
    ("GREECE", "Greece"),
    ("MOROCCO", "Morocco"),
    ("ISRAEL", "Israel"),
    ("NETHERLANDS", "Netherlands"),
    ("BELGIUM", "Belgium"),
    ("FRANCE", "France"),
    ("CHINA", "China"),
    ("SOUTH KOREA", "South Korea"),
    ("JAPAN", "Japan"),
    ("TAIWAN", "Taiwan"),
    ("THAILAND", "Thailand"),
    ("VIETNAM", "Vietnam"),
    ("INDIA", "India"),
    ("EGYPT", "Egypt"),
    ("TURKEY", "Turkey"),
    ("FIJI", "Fiji Islands"),
)

_MULTI_STATE_ABBR_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bCA\b"), "06"),
    (re.compile(r"\bAZ\b"), "04"),
    (re.compile(r"\bGA\b"), "13"),
    (re.compile(r"\bNC\b"), "37"),
    (re.compile(r"\bSC\b"), "45"),
    (re.compile(r"\bFL\b"), "12"),
    (re.compile(r"\bTX\b"), "48"),
    (re.compile(r"\bWA\b"), "53"),
    (re.compile(r"\bOR\b"), "41"),
    (re.compile(r"\bID\b"), "16"),
    (re.compile(r"\bMI\b"), "26"),
    (re.compile(r"\bNY\b"), "36"),
    (re.compile(r"\bNJ\b"), "34"),
    (re.compile(r"\bPA\b"), "42"),
    (re.compile(r"\bMD\b"), "24"),
    (re.compile(r"\bVA\b"), "51"),
    (re.compile(r"\bWV\b"), "54"),
    (re.compile(r"\bME\b"), "23"),
    (re.compile(r"\bNM\b"), "35"),
    (re.compile(r"\bCO\b"), "08"),
    (re.compile(r"\bWI\b"), "55"),
    (re.compile(r"\bMN\b"), "27"),
    (re.compile(r"\bND\b"), "38"),
)

# Longest state names first so "WEST VIRGINIA" matches before "VIRGINIA",
# "NEW MEXICO" before "MEXICO", "NORTH CAROLINA" before "CAROLINA", etc.
_SORTED_STATE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"\b{re.escape(name)}\b"), fips)
    for name, fips in sorted(
        STATE_NAME_TO_FIPS.items(), key=lambda kv: -len(kv[0])
    )
)


def _extract_us_state_fips_from_text(upper_text: str) -> list[str]:
    """Extract sorted canonical 2-digit US state FIPS mentioned in domestic text."""
    cleaned = upper_text
    if "ARKANSAS VALLEY COLORADO" in cleaned:
        cleaned = cleaned.replace("ARKANSAS VALLEY COLORADO", "COLORADO")
    if "REPACKED AT SAN LUIS VALLEY COLORADO SHIPPING POINT" in cleaned:
        cleaned = cleaned.replace(
            "REPACKED AT SAN LUIS VALLEY COLORADO SHIPPING POINT", ""
        )

    found: set[str] = set()

    # Exact whole-string special overrides
    if cleaned in _EXACT_SPECIAL_US_MAP:
        return sorted(_EXACT_SPECIAL_US_MAP[cleaned])

    # Named sub-state districts without a state name
    if "VIDALIA DISTRICT" in cleaned:
        found.add("13")
    if "STOCKTON DELTA DISTRICT" in cleaned:
        found.add("06")
    if "LONG ISLAND" in cleaned:
        found.add("36")

    # Full state names (remove matched substrings so "WEST VIRGINIA" does not also match "VIRGINIA")
    residual = cleaned
    for pat, fips in _SORTED_STATE_PATTERNS:
        if pat.search(residual):
            found.add(fips)
            residual = pat.sub(" ", residual)

    # Parenthesized abbreviation lists like "(MD, PA, VA, WV)" or "(GA, NC)"
    for paren_group in re.findall(r"\(([^)]+)\)", residual):
        for tok in re.split(r"[,/&;\s]+", paren_group.strip()):
            if tok in STATE_ABBR_TO_FIPS:
                found.add(STATE_ABBR_TO_FIPS[tok])

    # Explicit 2-letter state abbreviations in compound shipping districts
    for pat, fips in _MULTI_STATE_ABBR_PATTERNS:
        if pat.search(residual):
            found.add(fips)

    return sorted(
        normalize_geo_code(code, "state_fips")
        for code in found
        if code is not None
    )


def _detect_foreign_country(upper_text: str) -> str:
    """Return a normalized foreign origin label from an import text string."""
    # Remove "NEW MEXICO" before checking for "MEXICO"
    probe = re.sub(r"\bNEW MEXICO\b", " ", upper_text)
    matched: list[str] = []
    for token, label in _FOREIGN_ENTITY_TOKENS:
        if token in probe and label not in matched:
            matched.append(label)
    if len(matched) == 1:
        return matched[0]
    if len(matched) > 1:
        return " / ".join(matched)
    return "Foreign (Other)"


def _split_mixed_us_and_import_district(upper_text: str) -> tuple[str, str] | None:
    """Detect compound districts combining US growing areas with import crossings.

    Examples:
    - "SOUTH DISTRICT CALIFORNIA AND MEXICO CROSSINGS THROUGH OTAY MESA CALIFORNIA"
    - "IMPERIAL/COACHELLA/PALO VERDE VALLEYS CA, CENTRAL/W AZ, MX CROSSINGS THROUGH SOUTHERN CA/SAN LUIS AZ"
    """
    match = re.search(r"\b(?:AND\s+|,\s*)(?:MEXICO|MX)\s+CROSSINGS\b", upper_text)
    if not match:
        return None
    left_us_part = upper_text[: match.start()].strip(" ,-/")
    right_imp_part = upper_text[match.start() :].strip(" ,-/")
    if left_us_part and _extract_us_state_fips_from_text(left_us_part):
        return left_us_part, right_imp_part
    return None


def parse_ams_origin_geo(
    origin: str | None,
    district: str | None = None,
    import_export_flag: str | None = None,
) -> dict[str, object]:
    """Classify an AMS origin/district/flag triple into canonical geographic fields.

    Always evaluates import/crossing markers before domestic state extraction so
    port-of-entry strings (e.g., "MEXICO CROSSINGS THROUGH NOGALES ARIZONA") are
    never misclassified as U.S. state production.
    """
    orig_clean = (origin or "").strip()
    dist_clean = (district or "").strip()
    ie_clean = (import_export_flag or "").strip()

    orig_upper = orig_clean.upper()
    dist_upper = dist_clean.upper()
    ie_upper = ie_clean.upper()

    is_missing_orig = orig_upper in {"", "N/A", "NONE", "UNKNOWN"}
    is_missing_dist = dist_upper in {"", "N/A", "NONE", "UNKNOWN"}

    # --- Case 1: Explicit `origin` column present (Terminal Market / Movement) ---
    if not is_missing_orig:
        if orig_upper == "IMPORTS":
            return {
                "origin_geo_type": "foreign_import",
                "state_fips": None,
                "state_fips_list": "",
                "origin_country": "Foreign (Unspecified)",
                "is_import": True,
            }

        # Exact single-state name or 2-letter abbreviation
        if orig_upper in STATE_NAME_TO_FIPS:
            fips = normalize_geo_code(STATE_NAME_TO_FIPS[orig_upper], "state_fips")
            return {
                "origin_geo_type": "us_single_state",
                "state_fips": fips,
                "state_fips_list": fips,
                "origin_country": "US",
                "is_import": False,
            }
        if orig_upper in STATE_ABBR_TO_FIPS:
            fips = normalize_geo_code(STATE_ABBR_TO_FIPS[orig_upper], "state_fips")
            return {
                "origin_geo_type": "us_single_state",
                "state_fips": fips,
                "state_fips_list": fips,
                "origin_country": "US",
                "is_import": False,
            }

        # Exact multi-state or sub-state US special map
        if orig_upper in _EXACT_SPECIAL_US_MAP:
            fips_list = list(_EXACT_SPECIAL_US_MAP[orig_upper])
            return {
                "origin_geo_type": (
                    "us_single_state" if len(fips_list) == 1 else "us_multi_state"
                ),
                "state_fips": fips_list[0] if len(fips_list) == 1 else None,
                "state_fips_list": "|".join(fips_list),
                "origin_country": "US",
                "is_import": False,
            }

        if orig_upper in _US_BROAD_REGIONS:
            return {
                "origin_geo_type": "us_national_or_region",
                "state_fips": None,
                "state_fips_list": "",
                "origin_country": "US",
                "is_import": False,
            }

        # Hyphenated US state/sub-state strings like "California-Central", "Arizona-California"
        if "-" in orig_upper:
            parts = [p.strip() for p in orig_upper.split("-") if p.strip()]
            # Check if first part is a US state (e.g. "California-South", "California-Imperial Val")
            part_fips: set[str] = set()
            all_parts_us_or_sub = True
            for idx, part in enumerate(parts):
                if part in STATE_NAME_TO_FIPS:
                    part_fips.add(STATE_NAME_TO_FIPS[part])
                elif idx > 0 and part_fips and part in {
                    "NORTH", "SOUTH", "CENTRAL", "EAST", "WEST",
                    "IMPERIAL VAL", "IMPERIAL VALLEY", "COAST", "VALLEY",
                    "NORTHERN", "SOUTHERN", "EASTERN", "WESTERN",
                }:
                    continue
                else:
                    all_parts_us_or_sub = False
                    break
            if part_fips and all_parts_us_or_sub:
                sorted_fips = sorted(part_fips)
                return {
                    "origin_geo_type": (
                        "us_single_state"
                        if len(sorted_fips) == 1
                        else "us_multi_state"
                    ),
                    "state_fips": sorted_fips[0] if len(sorted_fips) == 1 else None,
                    "state_fips_list": "|".join(sorted_fips),
                    "origin_country": "US",
                    "is_import": False,
                }

        # Otherwise treat non-US origin strings in Terminal/Movement as foreign countries
        # (unless explicitly flagged domestic, in which case attempt US extraction).
        if ie_upper.startswith("D"):
            us_fips = _extract_us_state_fips_from_text(orig_upper)
            if us_fips:
                return {
                    "origin_geo_type": (
                        "us_single_state" if len(us_fips) == 1 else "us_multi_state"
                    ),
                    "state_fips": us_fips[0] if len(us_fips) == 1 else None,
                    "state_fips_list": "|".join(us_fips),
                    "origin_country": "US",
                    "is_import": False,
                }
        return {
            "origin_geo_type": "foreign_import",
            "state_fips": None,
            "state_fips_list": "",
            "origin_country": orig_clean,
            "is_import": True,
        }

    # --- Case 2: District-only classification (Shipping Point FOB) ---
    if is_missing_dist:
        if ie_upper.startswith("I"):
            return {
                "origin_geo_type": "foreign_import",
                "state_fips": None,
                "state_fips_list": "",
                "origin_country": "Foreign (Unspecified)",
                "is_import": True,
            }
        return {
            "origin_geo_type": "unknown",
            "state_fips": None,
            "state_fips_list": "",
            "origin_country": None,
            "is_import": None,
        }

    # Check mixed domestic + import districts first (e.g. CA + Mexico Crossings)
    mixed = _split_mixed_us_and_import_district(dist_upper)
    if mixed is not None:
        left_us_part, _ = mixed
        us_fips = _extract_us_state_fips_from_text(left_us_part)
        return {
            "origin_geo_type": "mixed_us_import",
            "state_fips": None,
            "state_fips_list": "|".join(us_fips),
            "origin_country": "US+Mexico",
            "is_import": None,
        }

    # Check import/crossing keywords BEFORE domestic state extraction!
    has_import_keyword = any(kw in dist_upper for kw in _IMPORT_KEYWORDS)
    if has_import_keyword or ie_upper.startswith("I"):
        return {
            "origin_geo_type": "foreign_import",
            "state_fips": None,
            "state_fips_list": "",
            "origin_country": _detect_foreign_country(dist_upper),
            "is_import": True,
        }

    # Pure domestic district extraction
    us_fips = _extract_us_state_fips_from_text(dist_upper)
    if len(us_fips) == 1:
        return {
            "origin_geo_type": "us_single_state",
            "state_fips": us_fips[0],
            "state_fips_list": us_fips[0],
            "origin_country": "US",
            "is_import": False,
        }
    if len(us_fips) > 1:
        return {
            "origin_geo_type": "us_multi_state",
            "state_fips": None,
            "state_fips_list": "|".join(us_fips),
            "origin_country": "US",
            "is_import": False,
        }

    return {
        "origin_geo_type": "unknown",
        "state_fips": None,
        "state_fips_list": "",
        "origin_country": None,
        "is_import": None,
    }


def build_origin_geo_lookup(
    unique_triples: list[tuple[str | None, str | None, str | None]],
) -> pl.DataFrame:
    """Build a small Polars lookup table mapping unique AMS origin triples."""
    records = []
    for origin_raw, district_raw, ie_raw in unique_triples:
        parsed = parse_ams_origin_geo(origin_raw, district_raw, ie_raw)
        records.append(
            {
                "origin_raw": origin_raw or "",
                "district_raw": district_raw or "",
                "import_export_raw": ie_raw or "",
                **parsed,
            }
        )
    return pl.DataFrame(
        records,
        schema={
            "origin_raw": pl.String,
            "district_raw": pl.String,
            "import_export_raw": pl.String,
            "origin_geo_type": pl.String,
            "state_fips": pl.String,
            "state_fips_list": pl.String,
            "origin_country": pl.String,
            "is_import": pl.Boolean,
        },
    )


def normalize_unit_sales_expr(col_name: str = "unit_sales") -> tuple[pl.Expr, pl.Expr]:
    """Return (unit_sales_norm, price_scale_factor) Polars expressions."""
    cleaned = pl.col(col_name).fill_null("").str.strip_chars().str.to_uppercase()
    unit_norm = (
        pl.when(cleaned.is_in(["", "N/A"]))
        .then(pl.lit("PER_PACKAGE"))
        .when(cleaned == "CENTS PER POUND")
        .then(pl.lit("PER LB"))
        .otherwise(cleaned)
        .alias("unit_sales_norm")
    )
    scale = (
        pl.when(cleaned == "CENTS PER POUND")
        .then(pl.lit(0.01))
        .otherwise(pl.lit(1.0))
        .alias("price_scale_factor")
    )
    return unit_norm, scale


def normalize_organic_expr(col_name: str = "organic") -> pl.Expr:
    cleaned = pl.col(col_name).fill_null("").str.strip_chars().str.to_uppercase()
    return (
        pl.when(cleaned.is_in(["Y", "YES", "ORGANIC"]))
        .then(pl.lit("Y"))
        .when(cleaned.is_in(["N", "NO", "CONVENTIONAL"]))
        .then(pl.lit("N"))
        .otherwise(pl.lit("N/A"))
        .alias("organic_norm")
    )


def normalize_grade_expr(col_name: str = "grade") -> pl.Expr:
    cleaned = (
        pl.col(col_name)
        .fill_null("")
        .str.strip_chars()
        .str.replace_all(r"\s+", " ")
        .str.to_uppercase()
    )
    return (
        pl.when(cleaned.is_in(["", "N/A"]))
        .then(pl.lit("N/A"))
        .when(cleaned.is_in(["NO GRADE MARKS", "NO GRADE MARKED"]))
        .then(pl.lit("NO GRADE MARKED"))
        .otherwise(cleaned)
        .alias("grade_norm")
    )


def normalize_token_expr(col_name: str, alias: str) -> pl.Expr:
    cleaned = (
        pl.col(col_name)
        .fill_null("")
        .str.strip_chars()
        .str.replace_all(r"\s+", " ")
    )
    return (
        pl.when(cleaned.str.to_uppercase().is_in(["", "N/A"]))
        .then(pl.lit("N/A"))
        .otherwise(cleaned)
        .alias(alias)
    )


def attach_parsed_prices(df: pl.DataFrame) -> pl.DataFrame:
    """Parse AMS string prices to dollars, preferring mostly midpoint over range."""
    df = df.with_columns(
        (
            pl.col("low_price").cast(pl.Float64, strict=False)
            * pl.col("price_scale_factor")
        ).alias("price_low"),
        (
            pl.col("high_price").cast(pl.Float64, strict=False)
            * pl.col("price_scale_factor")
        ).alias("price_high"),
        (
            pl.col("mostly_low_price").cast(pl.Float64, strict=False)
            * pl.col("price_scale_factor")
        ).alias("mostly_low"),
        (
            pl.col("mostly_high_price").cast(pl.Float64, strict=False)
            * pl.col("price_scale_factor")
        ).alias("mostly_high"),
    )

    has_mostly_both = (
        pl.col("mostly_low").is_not_null()
        & pl.col("mostly_high").is_not_null()
        & (pl.col("mostly_low") > 0)
        & (pl.col("mostly_high") > 0)
    )
    has_range_both = (
        pl.col("price_low").is_not_null()
        & pl.col("price_high").is_not_null()
        & (pl.col("price_low") > 0)
        & (pl.col("price_high") > 0)
    )
    has_low_only = pl.col("price_low").is_not_null() & (pl.col("price_low") > 0)
    has_high_only = pl.col("price_high").is_not_null() & (pl.col("price_high") > 0)

    return df.with_columns(
        pl.when(has_mostly_both)
        .then(0.5 * (pl.col("mostly_low") + pl.col("mostly_high")))
        .when(has_range_both)
        .then(0.5 * (pl.col("price_low") + pl.col("price_high")))
        .when(has_low_only)
        .then(pl.col("price_low"))
        .when(has_high_only)
        .then(pl.col("price_high"))
        .otherwise(None)
        .alias("price_mid"),
        pl.when(has_mostly_both)
        .then(pl.lit("mostly_mid"))
        .when(has_range_both)
        .then(pl.lit("range_mid"))
        .when(has_low_only)
        .then(pl.lit("low_only"))
        .when(has_high_only)
        .then(pl.lit("high_only"))
        .otherwise(pl.lit("missing"))
        .alias("price_basis"),
    ).with_columns(
        (
            pl.col("price_mid").is_not_null()
            & pl.col("price_mid").is_finite()
            & (pl.col("price_mid") > 0)
        ).alias("has_valid_price")
    )
