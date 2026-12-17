# Purpose: Predict county H-2A exposure using climate, soil, and economic features.
# Inputs: H-2A aggregates, BEA employment, NOAA climate, and gNATSGO soil artifacts.
# Outputs: cutoff-specific fitted-model parameters.

import marimo

__generated_with = "0.23.16"
app = marimo.App(width="full")


@app.cell
def _():
    import itertools
    import json
    import os
    import time
    from functools import partial

    import jax
    import jax.numpy as jnp
    import lineax as lx
    import marimo as mo
    import numpy as np
    import optax
    import polars as pl
    from jax.flatten_util import ravel_pytree

    # Enable float64 support so GMRES linear solves in train_bwd and ALO-CV can
    # promote operators locally to float64 while keeping FISTA and serialized
    # artifacts in float32.
    jax.config.update("jax_enable_x64", True)

    from h2a.geography import assert_geo_columns
    from h2a.paths import CODE, INTERMEDIATE

    return (
        CODE,
        INTERMEDIATE,
        assert_geo_columns,
        itertools,
        jax,
        jnp,
        json,
        lx,
        mo,
        np,
        optax,
        os,
        partial,
        pl,
        ravel_pytree,
        time,
    )


@app.cell
def _(CODE, INTERMEDIATE):
    binary_path = INTERMEDIATE
    code_path = CODE
    return binary_path, code_path


@app.cell
def _(os):
    model_spec = "climate_norm_static_v1"
    meta_objective = "county_blocked_5fold_cv_v1"
    _raw_cutoff_year = os.environ.get("H2A_CUTOFF_YEAR")
    cutoff_year_was_explicit = _raw_cutoff_year is not None
    if cutoff_year_was_explicit:
        try:
            cutoff_year = int(_raw_cutoff_year)
        except ValueError as exc:
            raise ValueError(
                "H2A_CUTOFF_YEAR must be an integer from 2008 through 2025; "
                f"received {_raw_cutoff_year!r}."
            ) from exc
    else:
        cutoff_year = 2011

    if not 2008 <= cutoff_year <= 2025:
        raise ValueError(
            f"H2A_CUTOFF_YEAR must be from 2008 through 2025; received {cutoff_year}."
        )

    print(
        f"H-2A model training window: 2008-{cutoff_year} "
        f"(cutoff explicitly supplied: {cutoff_year_was_explicit}); "
        f"model spec: {model_spec}; meta objective: {meta_objective}"
    )
    return cutoff_year, meta_objective, model_spec


@app.cell
def _(jax):
    # Check CUDA working
    print(jax.devices())
    print(jax.default_backend())
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Load and preprocess data for JAX
    """)
    return


@app.cell
def _(assert_geo_columns, binary_path, pl):
    # BEA farm employment in 2011 as baseline for calculating shares
    bea = pl.read_parquet(binary_path / "bea_farm_nonfarm_emp.parquet")
    assert_geo_columns(bea, ["county_fips"])
    bea = (
        bea.filter(pl.col("year") == 2011)
        .rename({"bea_farm_emp": "bea_farm_emp_2011"})
        .drop(["bea_nonfarm_emp", "year"])
    )
    return (bea,)


@app.cell
def _(assert_geo_columns, binary_path, cutoff_year, pl):
    h2a = pl.read_parquet(binary_path / "h2a_aggregated.parquet")
    assert_geo_columns(
        h2a,
        ["state_fips", "county_code", "county_fips"],
    )
    h2a = (
        h2a.with_columns(
            pl.col("year").cast(pl.Int32).alias("year"),
        )
        .rename({"nbr_workers_certified_start_year": "h2a_certified"})
        .select(
            [
                "year",
                "county_fips",
                "h2a_certified",
            ]
        )
        .filter(pl.col("year") >= 2008, pl.col("year") <= cutoff_year)
    )
    return (h2a,)


@app.cell
def _(assert_geo_columns, binary_path, cutoff_year, pl):
    # Climate normals are time-invariant county primitives. We validate the
    # balanced 2008-cutoff_year calendar here before collapsing to one row per
    # county using exact Poisson sufficient statistics (mean annual clipped count).
    climate = pl.read_parquet(
        binary_path / "county_h2a_prediction_climate_basis_annual.parquet"
    )
    assert_geo_columns(climate, ["county_fips"])
    climate = climate.select("year", "county_fips", pl.col("^normal_cb_.*$")).filter(
        pl.col("year") >= 2008,
        pl.col("year") <= cutoff_year,
    )
    if climate.select("county_fips", "year").unique().height != climate.height:
        raise ValueError("Climate inputs must be unique by county_fips and year.")
    if not all(
        climate.select(pl.all().exclude("county_fips", "year").is_finite().all()).row(0)
    ):
        raise ValueError("Climate-normal inputs must be finite.")
    normal_columns = [
        column for column in climate.columns if column.startswith("normal_cb_")
    ]
    if not normal_columns or len(normal_columns) != len(climate.columns) - 2:
        raise ValueError("The PPML county design must contain climate normals only.")
    if (
        climate.select("county_fips", *normal_columns).unique().height
        != climate["county_fips"].n_unique()
    ):
        raise ValueError("Climate normals must be constant within county.")

    print(
        f"Climate design contains {len(normal_columns)} time-invariant normal "
        f"features over 2008-{cutoff_year} ({climate['county_fips'].n_unique():,} counties)."
    )
    return (climate,)


@app.cell
def _(assert_geo_columns, binary_path, pl):
    soil = pl.read_parquet(
        binary_path / "county_h2a_prediction_gnatsgo_soil_cells.parquet"
    )
    assert_geo_columns(soil, ["county_fips"])
    return (soil,)


@app.cell
def _(climate):
    county_cont_cols = climate.columns.copy()
    county_cont_cols.remove("year")
    county_cont_cols.remove("county_fips")

    # Remember that obs_share merely captures the share within each cell that the variable is missing
    patch_cont_cols = [
        "slope_r",
        "slopegradwta",
        "resdept_r",
        "aws025wta",
        "aws050wta",
        "aws0100wta",
        "aws0150wta",
        "wtdepannmin",
        "wtdepaprjunmin",
        "brockdepmin",
        "cropprodindex",
        "slope_r_obs_share",
        "slopegradwta_obs_share",
        "resdept_r_obs_share",
        "aws025wta_obs_share",
        "aws050wta_obs_share",
        "aws0100wta_obs_share",
        "aws0150wta_obs_share",
        "wtdepannmin_obs_share",
        "wtdepaprjunmin_obs_share",
        "brockdepmin_obs_share",
        "cropprodindex_obs_share",
    ]

    # Not using order + suborder for now, to keep # of categoricals small, to keep JAX forward pass manageable (for now)
    cat_cols = [
        "taxgrtgroup",
        "drainagecl",
        "nirrcapcl",
    ]
    return cat_cols, county_cont_cols, patch_cont_cols


@app.cell
def _(itertools, jnp, np, pl):
    def prep_jax_composition_arrays(
        h2a,
        bea,
        soil,
        climate,
        county_cont_cols,
        patch_cont_cols,
        cat_cols,
        max_order,
        n_folds=5,
    ):
        """
        Merge static county/soil features, collapse the balanced county-year
        target to exact Poisson sufficient statistics (1 row per county),
        standardize continuous variables, map categorical interactions, and
        build deterministic county-blocked CV fold assignments.
        """
        if n_folds < 2:
            raise ValueError(f"n_folds must be at least 2; received {n_folds}.")

        # 1. Build the balanced county-year target panel first, preserving exact
        # annual rate clipping (clip at 2.0 per county-year) before averaging
        # across the balanced training years. Because climate normals, soil, and
        # bea_farm_emp_2011 are time-invariant within county, mean(mu_c - y_ct*log(mu_c))
        # over all county-years equals mean(mu_c - y_bar_c*log(mu_c)) over unique counties.
        county_years = (
            climate.select(["county_fips", "year"])
            .join(bea, on="county_fips", how="inner")
            .filter(
                pl.col("bea_farm_emp_2011").is_not_null()
                & (pl.col("bea_farm_emp_2011") > 0)
            )
            .join(soil.select("county_fips").unique(), on="county_fips", how="inner")
        )
        if county_years.height == 0:
            raise ValueError(
                "No rows remain after joining soil, climate, and BEA data. "
                "Check that county_fips keys overlap and BEA farm employment is positive."
            )

        training_year_min, training_year_max = county_years.select(
            pl.min("year").alias("year_min"),
            pl.max("year").alias("year_max"),
        ).row(0)
        expected_n_years = int(training_year_max) - int(training_year_min) + 1
        year_counts = county_years.group_by("county_fips").agg(
            pl.len().alias("n_training_years")
        )
        unique_year_counts = year_counts["n_training_years"].unique().to_list()
        if unique_year_counts != [expected_n_years]:
            raise ValueError(
                "Static county-level Poisson sufficient-statistic collapse requires "
                f"a balanced county-year panel with {expected_n_years} years per county; "
                f"observed year counts: {unique_year_counts!r}."
            )

        county_years = (
            county_years.join(h2a, on=["county_fips", "year"], how="left")
            .with_columns(pl.col("h2a_certified").fill_null(0).alias("h2a_certified"))
            .with_columns(
                (pl.col("h2a_certified") / pl.col("bea_farm_emp_2011"))
                .clip(0.0, 2.0)
                .alias("h2a_rate")
            )
            .with_columns(
                (pl.col("h2a_rate") * pl.col("bea_farm_emp_2011")).alias(
                    "h2a_target_count"
                )
            )
        )
        county_targets = county_years.group_by("county_fips").agg(
            pl.col("h2a_target_count").mean().alias("h2a_target_count")
        )

        # Collapse time-invariant climate normals to one row per county
        climate_county = climate.select(["county_fips"] + county_cont_cols).unique(
            subset=["county_fips"]
        )
        if climate_county.height != climate["county_fips"].n_unique():
            raise ValueError(
                "Climate normals failed to collapse cleanly to one row per county."
            )

        # Join soil patches with static county covariates, collapsed target, and BEA 2011
        merged = (
            soil.join(climate_county, on="county_fips", how="inner")
            .join(county_targets, on="county_fips", how="inner")
            .join(bea, on="county_fips", how="inner")
        )
        if merged.height == 0:
            raise ValueError(
                "No rows remain after joining soil, collapsed climate, targets, and BEA."
            )

        continuous_cols = county_cont_cols + patch_cont_cols

        # For continuous variables, fill missing with the column mean. Weighted
        # soil summaries can contain NaN when a soil cell has no observed acreage
        # for that attribute, so normalize NaN to null first. Keep the precise
        # values used here so future scoring never has to estimate transforms on
        # the scoring sample.
        merged = merged.with_columns(
            [
                pl.when(pl.col(c).is_nan()).then(None).otherwise(pl.col(c)).alias(c)
                for c in continuous_cols
            ]
        )

        imputation_values = {}
        for scope, columns in (
            ("county", county_cont_cols),
            ("patch", patch_cont_cols),
        ):
            means = merged.select([pl.col(c).mean().alias(c) for c in columns]).row(
                0, named=True
            )
            for c in columns:
                value = None if means[c] is None else float(np.float32(means[c]))
                if value is None or not np.isfinite(value):
                    raise ValueError(
                        f"Cannot impute continuous covariate {c!r}: "
                        "its training-sample mean is not finite."
                    )
                imputation_values[(scope, c)] = value

        merged = merged.with_columns(
            [
                pl.col(c).fill_null(pl.lit(imputation_values[("county", c)]))
                for c in county_cont_cols
            ]
            + [
                pl.col(c).fill_null(pl.lit(imputation_values[("patch", c)]))
                for c in patch_cont_cols
            ]
        ).with_columns(pl.col(c).fill_null("MISSING") for c in cat_cols)

        # Generate IDs for each unique county (no year repetition)
        merged = merged.with_columns(
            [pl.col("county_fips").rank("dense").cast(pl.Int32).alias("group_id") - 1]
        )

        # Calculate acreage fraction AND Patch Exposure (frac of total BEA farm emp allocated that patch)
        merged = merged.with_columns(
            (
                pl.col("total_acres") / pl.col("total_acres").sum().over("group_id")
            ).alias("acreage_frac")
        ).with_columns(
            (pl.col("acreage_frac") * pl.col("bea_farm_emp_2011")).alias(
                "patch_exposure"
            )
        )

        # Extract arrays
        patch_exposure = jnp.array(
            merged["patch_exposure"].to_numpy(), dtype=jnp.float32
        )
        group_ids = jnp.array(merged["group_id"].to_numpy(), dtype=jnp.int32)
        num_groups = int(merged["group_id"].max()) + 1

        # Table of unique counties (drops patch variation)
        county_design = (
            merged.select(["group_id", "county_fips"] + county_cont_cols)
            .unique()
            .sort("group_id")
        )
        assert county_design.height == num_groups  # Check we have every county

        # Extract unique mean-annual target counts per county
        unique_targets = (
            merged.group_by("group_id")
            .agg(
                pl.first("county_fips").alias("county_fips"),
                pl.first("h2a_target_count").alias("h2a_target_count"),
            )
            .sort("group_id")
        )
        y_count_county = jnp.array(
            unique_targets["h2a_target_count"].to_numpy(), dtype=jnp.float32
        )

        # Deterministic county-blocked CV folds stratified by state and target rank
        # so every fold has balanced geography and heavy-tail H-2A counts, with
        # zero county leakage across training years.
        fold_table = (
            unique_targets.with_columns(
                pl.col("county_fips").str.slice(0, 2).alias("state_fips")
            )
            .sort(["state_fips", "h2a_target_count", "county_fips"])
            .with_row_index("strat_rank")
            .with_columns((pl.col("strat_rank") % n_folds).cast(pl.Int32).alias("fold_id"))
            .sort("group_id")
        )
        fold_ids = jnp.array(fold_table["fold_id"].to_numpy(), dtype=jnp.int32)

        # Standardize continuous variables
        # County-specific continuous variables
        X_county_cont_raw = (
            county_design.select(county_cont_cols).to_numpy().astype(np.float32)
        )
        county_centers = X_county_cont_raw.mean(axis=0)
        county_scales = X_county_cont_raw.std(axis=0) + 1e-8
        X_county_cont = (X_county_cont_raw - county_centers) / county_scales
        X_county_cont = jnp.array(X_county_cont, dtype=jnp.float32)

        # Patch-specific continuous variables
        X_patch_cont_raw = merged.select(patch_cont_cols).to_numpy().astype(np.float32)
        patch_centers = X_patch_cont_raw.mean(axis=0)
        patch_scales = X_patch_cont_raw.std(axis=0) + 1e-8
        X_patch_cont = (X_patch_cont_raw - patch_centers) / patch_scales
        X_patch_cont = jnp.array(X_patch_cont, dtype=jnp.float32)

        continuous_transforms = []
        for scope, columns, centers, scales in (
            ("county", county_cont_cols, county_centers, county_scales),
            ("patch", patch_cont_cols, patch_centers, patch_scales),
        ):
            for column_index, column in enumerate(columns):
                continuous_transforms.append(
                    {
                        "covariate_scope": scope,
                        "covariate": column,
                        "imputation_value": imputation_values[(scope, column)],
                        "center": float(centers[column_index]),
                        "scale": float(scales[column_index]),
                    }
                )

        # Build categorical interaction matrices plus parent-specific heredity metadata
        feature_ids = {}
        feature_sizes = {}
        feature_names = {}
        feature_lookup = {}
        feature_meta = {}
        parent_ids = {}

        _KEY_SEP = "\x1f"

        for order in range(1, max_order + 1):
            cols = list(itertools.combinations(cat_cols, order))

            order_id_matrix = []
            order_names = []
            order_meta = []
            current_offset = 0

            for combo in cols:
                combo_df = merged.select(list(combo))
                combined_str = combo_df.select(
                    pl.concat_str(pl.all(), separator=_KEY_SEP)
                ).to_series()

                uniques, integer_ids = np.unique(combined_str, return_inverse=True)

                combo_label = "|".join(combo)
                readable_names = []

                for local_id, key in enumerate(uniques):
                    value_tuple = tuple(str(key).split(_KEY_SEP))
                    feature_id = current_offset + local_id
                    readable_name = f"{combo_label}: {'|'.join(value_tuple)}"

                    feature_lookup[(order, combo, value_tuple)] = feature_id
                    order_meta.append((feature_id, readable_name, combo, value_tuple))
                    readable_names.append(readable_name)

                order_names.extend(readable_names)
                order_id_matrix.append((integer_ids + current_offset).astype(np.int32))
                current_offset += len(uniques)

            feature_ids[order] = jnp.array(
                np.column_stack(order_id_matrix), dtype=jnp.int32
            )
            feature_sizes[order] = current_offset
            feature_names[order] = order_names
            feature_meta[order] = order_meta

        # Parent maps for heredity
        # For order 2, parents are order-1 terms
        # For order 3, parents are order-2 terms
        for order in range(2, max_order + 1):
            parent_id_rows = []

            for _, _, combo, value_tuple in sorted(
                feature_meta[order], key=lambda x: x[0]
            ):
                row_parent_ids = []

                for parent_positions in itertools.combinations(range(order), order - 1):
                    parent_combo = tuple(combo[i] for i in parent_positions)
                    parent_values = tuple(value_tuple[i] for i in parent_positions)
                    row_parent_ids.append(
                        feature_lookup[(order - 1, parent_combo, parent_values)]
                    )

                parent_id_rows.append(row_parent_ids)

            parent_ids[order] = jnp.array(parent_id_rows, dtype=jnp.int32)

        training_year_bounds = (int(training_year_min), int(training_year_max))

        return (
            feature_ids,
            feature_sizes,
            feature_names,
            feature_meta,
            parent_ids,
            X_county_cont,
            X_patch_cont,
            patch_exposure,
            group_ids,
            y_count_county,
            num_groups,
            merged,
            continuous_transforms,
            fold_ids,
            training_year_bounds,
        )

    return (prep_jax_composition_arrays,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # PPML objective function
    """)
    return


@app.cell
def _(jax, jnp):
    def initialize_params(
        feature_sizes,
        num_continuous: int,
    ) -> dict:
        """
        Strategy C: 1 Intercept + 27 Slopes per interaction combo.
        Give categorical IDs 1 slope + N-categorical slopes from interacting with each continuous variables.
        This sets random initial slope guess.
        """
        # Nest the parameters so the root keys are both strings ('bias' and 'weights')
        params = {"bias": jnp.array(0.0, dtype=jnp.float32), "weights": {}}

        key = jax.random.PRNGKey(42)
        feature_size_items = (
            feature_sizes.items() if hasattr(feature_sizes, "items") else feature_sizes
        )
        for order, size in sorted(feature_size_items):
            key, subkey = jax.random.split(key)
            shape = (size, 1 + num_continuous)
            # Store the integer-keyed interaction weights inside the 'weights' dictionary
            params["weights"][order] = (
                jax.random.normal(subkey, shape, dtype=jnp.float32) * 0.01
            )

        return params

    return (initialize_params,)


@app.cell
def _(jnp):
    def compute_patch_log_worker(
        params: dict,
        feature_ids: dict,
        X_county_cont: jnp.ndarray,
        X_patch_cont: jnp.ndarray,
        group_ids,
    ) -> jnp.ndarray:
        """
        Computes log(worker) for EACH specific soil group in a county.
        """
        num_county = X_county_cont.shape[1]
        X_county_by_patch = X_county_cont[group_ids]

        log_mu = jnp.full(
            (group_ids.shape[0],),
            params["bias"],
            dtype=params["bias"].dtype,
        )

        for order in sorted(feature_ids):
            ids_for_order = feature_ids[order]
            w_order = params["weights"][order]

            for combo_idx in range(ids_for_order.shape[1]):
                ids = ids_for_order[:, combo_idx]
                gathered = w_order[ids]

                log_mu += gathered[:, 0]
                log_mu += jnp.sum(
                    gathered[:, 1 : 1 + num_county] * X_county_by_patch,
                    axis=1,
                )
                log_mu += jnp.sum(
                    gathered[:, 1 + num_county :] * X_patch_cont,
                    axis=1,
                )

        return jnp.clip(log_mu, max=15.0)  # Clipped per-acre rates to prevent overflow

    return (compute_patch_log_worker,)


@app.cell
def _(compute_patch_log_worker, heredity_multiplier, jax, jnp):
    def ppml_objective_compositional(
        params: dict,
        feature_ids: dict,
        parent_ids: dict,
        X_county_cont: jnp.ndarray,
        X_patch_cont: jnp.ndarray,
        patch_exposure: jnp.ndarray,
        group_ids: jnp.ndarray,
        y_count_county: jnp.ndarray,
        num_groups: int,
        l1_rates: dict,
        l2_rates: dict,
        group_mask: jnp.ndarray | None = None,
    ) -> float:
        """
        The FULL objective function.
        Used for logging only! Gradients are NOT taken through this function anymore.
        It predicts the workers for every patch, sums them to the county level,
        and THEN calculates the Poisson Error.
        """
        log_worker_per_patch = compute_patch_log_worker(
            params,
            feature_ids,
            X_county_cont,
            X_patch_cont,
            group_ids,
        )
        workers_in_patch = patch_exposure * jnp.exp(log_worker_per_patch)
        mu_count_c = jax.ops.segment_sum(workers_in_patch, group_ids, num_groups)
        group_nlls = mu_count_c - y_count_county * jnp.log(mu_count_c + 1e-7)

        if group_mask is None:
            nll = jnp.mean(group_nlls)
        else:
            nll = jnp.sum(group_mask * group_nlls) / jnp.maximum(
                jnp.sum(group_mask), 1.0
            )

        total_penalty = 0.0
        for k in feature_ids:
            w_matrix = params["weights"][k]

            # Exact L1 Heredity Multiplier
            multiplier = heredity_multiplier(params, k, parent_ids)

            # EXACT L1 (jnp.abs) instead of Softplus approximation, so not differentiable
            l1_penalty = l1_rates[k] * jnp.sum(multiplier * jnp.abs(w_matrix))
            l2_penalty = l2_rates[k] * jnp.sum(w_matrix**2)

            total_penalty += l1_penalty + l2_penalty

        return nll + total_penalty

    return (ppml_objective_compositional,)


@app.cell
def _(compute_patch_log_worker, jax, jnp):
    def ppml_objective_compositional_smooth_only(
        params: dict,
        feature_ids: dict,
        X_county_cont: jnp.ndarray,
        X_patch_cont: jnp.ndarray,
        patch_exposure: jnp.ndarray,
        group_ids: jnp.ndarray,
        y_count_county: jnp.ndarray,
        num_groups: int,
        l2_rates: dict,
        group_mask: jnp.ndarray | None = None,
    ) -> float:
        """
        The smooth part of the PPML objective function (Poisson NLL + L2 Ridge).
        Used exclusively by FISTA's jax.grad and the VJP's exact_hvp.
        """
        log_worker_per_patch = compute_patch_log_worker(
            params,
            feature_ids,
            X_county_cont,
            X_patch_cont,
            group_ids,
        )
        workers_in_patch = patch_exposure * jnp.exp(log_worker_per_patch)
        mu_count_c = jax.ops.segment_sum(workers_in_patch, group_ids, num_groups)
        group_nlls = mu_count_c - y_count_county * jnp.log(mu_count_c + 1e-7)

        if group_mask is None:
            nll = jnp.mean(group_nlls)
        else:
            nll = jnp.sum(group_mask * group_nlls) / jnp.maximum(
                jnp.sum(group_mask), 1.0
            )

        # L2 ridge penalty only
        total_l2_penalty = 0.0
        for k in feature_ids:
            w_matrix = params["weights"][k]
            total_l2_penalty += l2_rates[k] * jnp.sum(w_matrix**2)

        return nll + total_l2_penalty

    return (ppml_objective_compositional_smooth_only,)


@app.cell
def _(jax, jnp):
    def heredity_multiplier(params, order, parent_ids, mode="strong"):
        """
        Returns a scalar multiplier for order 1 and a per-feature-row
        multiplier with shape (n_features_order, 1) for higher orders.
        """
        if order == 1:
            return jnp.array(1.0, dtype=params["bias"].dtype)

        parent_w = params["weights"][order - 1][parent_ids[order]]
        parent_strengths = jnp.mean(parent_w**2, axis=2)

        if mode == "strong":
            parent_strength = jnp.min(parent_strengths, axis=1)
        elif mode == "weak":
            parent_strength = jnp.max(parent_strengths, axis=1)
        elif mode == "mean":
            parent_strength = jnp.mean(parent_strengths, axis=1)
        else:
            raise ValueError(f"Unknown heredity mode: {mode}")

        parent_strength = jax.lax.stop_gradient(parent_strength)
        return jnp.maximum(1.0, 1e-3 / (parent_strength + 1e-8))[:, None]

    return (heredity_multiplier,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # JAX custom autodiff
    """)
    return


@app.cell
def _(heredity_multiplier, jnp):
    # This replaces softplus function used to make L1 penalty differentiable
    # Adds L1 penalty parameters to objective function using soft-thresholding and imposes heredity on higher order interaction terms
    # Also implements inheritance (global penalty multiplier currently)
    def prox_g(
        param_pytree,
        step_size,
        l1_rates,
        parent_ids,
    ):
        """
        Applies soft-thresholding to weights, considering heredity and zero-padding for bias.
        Bias is not regularized.
        """
        updated_params = {
            "bias": param_pytree["bias"],  # Bias is not regularized
            "weights": {},  # Initialize empty weights dictionary
        }

        # Get flattened current parameters to calculate parent magnitudes for heredity (stop_gradient)
        # We need the *current* state of the parameters (p, not y_mom) for heredity.
        # This implies that the heredity multipliers are based on the parameters from the *previous* FISTA iteration's `p`.
        # For simplicity in this structure, we'll assume `param_pytree` itself is the reference for heredity.
        # A more rigorous implementation might pass the previous `p` as a separate argument.

        for order in sorted(param_pytree["weights"]):
            w_matrix = param_pytree["weights"][order]
            l1_rate_k = l1_rates[order]

            # Impose heredity penalty
            multiplier = heredity_multiplier(param_pytree, order, parent_ids)
            threshold = step_size * l1_rate_k * multiplier

            # Apply EXACT SOFT-THRESHOLDING (Vectorized in JAX)
            updated_weights = jnp.sign(w_matrix) * jnp.maximum(
                0.0, jnp.abs(w_matrix) - threshold
            )

            updated_params["weights"][order] = updated_weights

        return updated_params

    return (prox_g,)


@app.cell
def _(
    jax,
    jnp,
    ppml_objective_compositional,
    ppml_objective_compositional_smooth_only,
    prox_g,
    ravel_pytree,
):
    # This is the inner loop that is actually solving the PPML optimization problem
    def train_model_inner(
        init_params,
        feature_ids,
        parent_ids,
        X_county_cont,
        X_patch_cont,
        patch_exposure,
        group_ids,
        y_county,
        num_groups,
        feature_sizes_tup,
        l1_rates,
        l2_rates,
        inner_iters,
        inner_tol,
        group_mask=None,
    ):  # note smaller tol, we are using FISTA
        X_county_cont.shape[1] + X_patch_cont.shape[1]
        param_dtype = init_params["bias"].dtype
        if group_mask is None:
            group_mask = jnp.ones((num_groups,), dtype=patch_exposure.dtype)

        # FISTA initializations
        p = init_params  # Current parameters
        y_mom = init_params  # Momentum point (y_k)
        t = jnp.array(1.0, dtype=param_dtype)  # Nesterov momentum scalar
        L = jnp.array(
            1.0, dtype=param_dtype
        )  # Initial Lipschitz constant (can be adaptive or fixed)

        # Smooth loss function (for backtracking and gradient calculation)
        def smooth_loss_fn(p_val):
            return ppml_objective_compositional_smooth_only(
                p_val,
                feature_ids,
                X_county_cont,
                X_patch_cont,
                patch_exposure,
                group_ids,
                y_county,
                num_groups,
                l2_rates,
                group_mask=group_mask,
            )

        # JIT the value and gradient for efficiency
        val_and_grad_smooth_fn = jax.jit(jax.value_and_grad(smooth_loss_fn))

        # Implement FISTA while loop
        # Placeholder for the previous max_param_change to initiate the loop
        prev_max_param_change = jnp.array(jnp.inf, dtype=param_dtype)

        def cond_fn_outer(carry):
            i, _, _, _, _, mpc, _, _ = carry
            # Loop continues if max_iter not reached AND not converged
            return jnp.logical_and(i < inner_iters, mpc > inner_tol)

        def body_fn_outer(carry):
            (i, p, y_mom, t, L, _prev_max_param_change, best_p, best_loss) = carry

            # --- Backtracking Line Search (Nested While Loop) ---
            # The line search requires the smooth part of the objective only
            loss_y_val, grad_y_val = val_and_grad_smooth_fn(y_mom)

            def cond_fn_bt(carry_bt):
                (k_bt, _, _loss_p_next_candidate, L_bt_current) = carry_bt
                # Majorization condition: f(p_next) <= f(y) + <grad f(y), p_next - y> + (L/2)*||p_next - y||^2

                # Compute p_next_candidate for the current L_bt_current
                grad_y_at_L = jax.tree_util.tree_map(
                    lambda ym, gy: ym - (1.0 / L_bt_current) * gy,
                    y_mom,
                    grad_y_val,
                )
                p_next_candidate_val = prox_g(
                    grad_y_at_L,
                    1.0 / L_bt_current,
                    l1_rates,
                    parent_ids,
                )

                # Re-evaluate loss_p_next_candidate with the new p_next_candidate_val
                loss_p_next_candidate_re_eval = smooth_loss_fn(p_next_candidate_val)

                # Sum each leaf to a scalar first, then sum the scalars
                diff_sq_leaves = jax.tree_util.tree_leaves(
                    jax.tree_util.tree_map(
                        lambda pn, ym: jnp.sum((pn - ym) ** 2),
                        p_next_candidate_val,
                        y_mom,
                    )
                )
                diff_p_y_norm_sq = jnp.sum(jnp.array(diff_sq_leaves))

                grad_dot_diff_leaves = jax.tree_util.tree_leaves(
                    jax.tree_util.tree_map(
                        lambda gy, pn, ym: jnp.sum(gy * (pn - ym)),
                        grad_y_val,
                        p_next_candidate_val,
                        y_mom,
                    )
                )
                grad_dot_diff = jnp.sum(jnp.array(grad_dot_diff_leaves))

                lhs = loss_p_next_candidate_re_eval
                rhs = (
                    loss_y_val + grad_dot_diff + (0.5 * L_bt_current * diff_p_y_norm_sq)
                )
                # Guard against float32 ULP cancellation when |loss| >> step decrease,
                # which otherwise triggers spurious backtracking and overflows L to inf.
                bt_tol = (
                    32.0
                    * jnp.finfo(param_dtype).eps
                    * jnp.maximum(jnp.asarray(1.0, dtype=param_dtype), jnp.abs(loss_y_val))
                )

                # Stop after 20 iterations to prevent infinite loop for ill-conditioned problems
                return jnp.logical_and(lhs > rhs + bt_tol, k_bt < 20)

            def body_fn_bt(carry_bt):
                (k_bt, _, _, L_bt_current) = carry_bt
                L_new_bt = L_bt_current * 1.5  # Grow L
                # Recalculate p_next_candidate and its loss in the condition, no need here.
                return (
                    k_bt + 1,
                    None,
                    None,
                    L_new_bt,
                )  # Only L is updated inside the loop

            # Initialize backtracking with current L
            bt_carry_init = (0, None, None, L)  # (k_bt, dummy_p, dummy_loss, L_init)
            final_k_bt, _, _, L_final_bt = jax.lax.while_loop(
                cond_fn_bt, body_fn_bt, bt_carry_init
            )

            # Decay L for next outer iteration while keeping it finite and strictly positive.
            L_new = jnp.clip(
                L_final_bt * 0.9,
                jnp.asarray(1e-8, dtype=param_dtype),
                jnp.asarray(1e12, dtype=param_dtype),
            )

            # Compute p_next using the final L from backtracking
            grad_y = jax.tree_util.tree_map(
                lambda ym, gy: ym - (1.0 / L_final_bt) * gy,
                y_mom,
                grad_y_val,
            )
            p_next = prox_g(
                grad_y,
                1.0 / L_final_bt,
                l1_rates,
                parent_ids,
            )

            # --- Adaptive Restart Check ---
            # Flatten for vdot comparison
            flat_p_prev, _ = ravel_pytree(p)
            flat_p_next, _ = ravel_pytree(p_next)
            flat_y_mom, _ = ravel_pytree(y_mom)

            # Check generalized gradient-momentum alignment (O'Donoghue & Candes 2015, Eq. 12):
            # <y_k - p_{k+1}, p_{k+1} - p_k> > 0 triggers restart when momentum overshoots.
            restart_condition = (
                jnp.vdot(flat_y_mom - flat_p_next, flat_p_next - flat_p_prev) > 0
            )

            # Update t based on restart
            t_next_raw = (1.0 + jnp.sqrt(1.0 + 4.0 * t**2)) / 2.0
            t_next = jnp.where(restart_condition, 1.0, t_next_raw)

            # Update y_mom (momentum point)
            # If restart, y_mom_next = p_next. Otherwise, standard FISTA momentum.
            y_mom_next = jax.tree_util.tree_map(
                lambda pn, pp: jnp.where(
                    restart_condition, pn, pn + ((t - 1.0) / t_next) * (pn - pp)
                ),
                p_next,
                p,
            )

            # Convergence check: max parameter change
            max_param_change = jnp.max(jnp.abs(flat_p_next - flat_p_prev))

            # JAX debug print for progress (streams to stdout asynchronously)
            def print_progress():
                # Use the full objective (NLL + L1 + L2) for logging
                full_loss = ppml_objective_compositional(
                    p_next,
                    feature_ids,
                    parent_ids,
                    X_county_cont,
                    X_patch_cont,
                    patch_exposure,
                    group_ids,
                    y_county,
                    num_groups,
                    l1_rates,
                    l2_rates,
                    group_mask=group_mask,
                )
                jax.debug.print(
                    "      Iter {iter}: Loss = {loss:.4f}, MaxParamChange = {mpc:.6f}, L = {L:.4f}, BT_iters={k_bt}",
                    iter=i + 1,
                    loss=full_loss,
                    mpc=max_param_change,
                    L=L_final_bt,
                    k_bt=final_k_bt,
                )

            jax.lax.cond(
                jnp.logical_or(i == 0, (i + 1) % 50 == 0), print_progress, lambda: None
            )

            return (
                i + 1,
                p_next,
                y_mom_next,
                t_next,
                L_new,
                max_param_change,
                best_p,
                best_loss,
            )  # Pass best_p/best_loss along, though not used in FISTA logic for now

        # Initial carry state for FISTA outer while_loop
        init_carry = (
            0,  # i (iteration index)
            p,  # p (current parameters)
            y_mom,  # y_mom (momentum point)
            t,  # t (Nesterov momentum scalar)
            L,  # L (Lipschitz constant)
            prev_max_param_change,  # prev_max_param_change (for convergence check)
            p,  # best_p (not directly used by FISTA, but useful to pass along)
            jnp.array(jnp.inf, dtype=param_dtype),  # best_loss (not directly used)
        )
        # Run the while loop
        final_i, final_params, _, _, _, final_mpc, _, _ = jax.lax.while_loop(
            cond_fn_outer, body_fn_outer, init_carry
        )
        jax.debug.print(
            "  ->[Inner FISTA] Completed at Iter {i}. Final Max Param Change = {mpc:.6f}",
            i=final_i,
            mpc=final_mpc,
        )
        return final_params

    return (train_model_inner,)


@app.cell
def _(
    heredity_multiplier,
    jax,
    jnp,
    lx,
    ppml_objective_compositional_smooth_only,
    ravel_pytree,
    train_model_inner,
):
    # These functions are forwards and backwards mode solvers that we join to our inner loop solver
    # This is the inner loop solver
    @jax.custom_vjp
    def train_model_cpu(
        init_params,
        feature_ids,
        parent_ids,
        X_county_cont,
        X_patch_cont,
        patch_exposure,
        group_ids,
        y_county,
        num_groups,
        feature_sizes_tup,
        l1_rates,
        l2_rates,
        inner_iters,
        inner_tol,
        group_mask,
    ):
        return train_model_inner(
            init_params,
            feature_ids,
            parent_ids,
            X_county_cont,
            X_patch_cont,
            patch_exposure,
            group_ids,
            y_county,
            num_groups,
            feature_sizes_tup,
            l1_rates,
            l2_rates,
            inner_iters,
            inner_tol,
            group_mask=group_mask,
        )

    # Forwards pass is just solving the inner loop
    def train_fwd(
        init_params,
        feature_ids,
        parent_ids,
        X_county_cont,
        X_patch_cont,
        patch_exposure,
        group_ids,
        y_county,
        num_groups,
        feature_sizes_tup,
        l1_rates,
        l2_rates,
        inner_iters,
        inner_tol,
        group_mask,
    ):
        opt_params = train_model_inner(
            init_params,
            feature_ids,
            parent_ids,
            X_county_cont,
            X_patch_cont,
            patch_exposure,
            group_ids,
            y_county,
            num_groups,
            feature_sizes_tup,
            l1_rates,
            l2_rates,
            inner_iters=inner_iters,
            inner_tol=inner_tol,
            group_mask=group_mask,
        )

        # Calculate active mask at the optimum
        active_mask = jax.tree_util.tree_map(lambda x: jnp.abs(x) > 1e-6, opt_params)
        active_mask["bias"] = jnp.array(True)  # Bias is always active

        residuals = (
            opt_params,
            active_mask,
            feature_ids,
            parent_ids,
            X_county_cont,
            X_patch_cont,
            patch_exposure,
            group_ids,
            y_county,
            num_groups,
            feature_sizes_tup,
            l1_rates,
            l2_rates,
            inner_iters,
            inner_tol,
            group_mask,
        )
        return opt_params, residuals

    # Backwards pass uses implicit differentiation on the active set KKT system
    def train_bwd(residuals, cotangents):
        (
            opt_params,
            active_mask,
            feature_ids,
            parent_ids,
            X_county_cont,
            X_patch_cont,
            patch_exposure,
            group_ids,
            y_county,
            num_groups,
            _feature_sizes_tup,
            _l1_rates,
            l2_rates,
            _inner_iters,
            _inner_tol,
            group_mask,
        ) = residuals

        v = cotangents  # This 'v' is a pytree matching opt_params
        out_dtype = opt_params["bias"].dtype

        # 1. Mask the RHS (cotangents 'v') for inactive components
        v_masked = jax.tree_util.tree_map(
            lambda val, mask: jnp.where(mask, val, 0.0), v, active_mask
        )

        # Promote linear solve locally to float64 so strict operator symmetry
        # and low damping (1e-4) converge cleanly under lx.GMRES.
        opt_params_f64 = jax.tree_util.tree_map(
            lambda x: jnp.asarray(x, dtype=jnp.float64), opt_params
        )
        v_masked_f64 = jax.tree_util.tree_map(
            lambda x: jnp.asarray(x, dtype=jnp.float64), v_masked
        )
        X_county_f64 = jnp.asarray(X_county_cont, dtype=jnp.float64)
        X_patch_f64 = jnp.asarray(X_patch_cont, dtype=jnp.float64)
        exposure_f64 = jnp.asarray(patch_exposure, dtype=jnp.float64)
        y_county_f64 = jnp.asarray(y_county, dtype=jnp.float64)
        group_mask_f64 = jnp.asarray(group_mask, dtype=jnp.float64)
        l2_rates_f64 = {
            k: jnp.asarray(val, dtype=jnp.float64) for k, val in l2_rates.items()
        }

        flat_opt_params_f64, unravel_fn_f64 = ravel_pytree(opt_params_f64)
        flat_v_masked_f64, _ = ravel_pytree(v_masked_f64)
        flat_active_mask, _ = ravel_pytree(active_mask)

        # 2. Define the flat smooth-only objective in float64 for exact HVP
        def flat_smooth_only_loss_f64(p_flat):
            return ppml_objective_compositional_smooth_only(
                unravel_fn_f64(p_flat),
                feature_ids,
                X_county_f64,
                X_patch_f64,
                exposure_f64,
                group_ids,
                y_county_f64,
                num_groups,
                l2_rates_f64,
                group_mask=group_mask_f64,
            )

        # 3. Symmetric Active-Set Operator: M = (I - D) + D H D + damping * D.
        # Masking the tangent vector BEFORE jax.jvp guarantees strict symmetry
        # (D H D == (D H D)^T). Because the compositional Poisson NLL
        # mu_c - y_c * log(sum_p e_cp exp(x_cp^T beta)) has exact Hessian
        # mu_c x_bar_c x_bar_c^T + (mu_c - y_c) Sigma_c, under-predicted counties
        # (mu_c < y_c) can introduce negative eigenvalues into H. Tagging the
        # operator symmetric (not PSD) and solving with GMRES in float64 handles
        # symmetric indefinite curvature cleanly without CG breakdown.
        def full_hvp_plus_ridge(tangent_vec_flat):
            v_active = jnp.where(flat_active_mask, tangent_vec_flat, 0.0)
            _, hvp_active_flat = jax.jvp(
                jax.grad(flat_smooth_only_loss_f64),
                (flat_opt_params_f64,),
                (v_active,),
            )

            damping_factor = 1e-4
            active_contrib_flat = jnp.where(
                flat_active_mask,
                hvp_active_flat + damping_factor * v_active,
                0.0,
            )
            inactive_contrib_flat = jnp.where(~flat_active_mask, tangent_vec_flat, 0.0)
            return active_contrib_flat + inactive_contrib_flat

        hessian_op = lx.FunctionLinearOperator(
            full_hvp_plus_ridge,
            jax.eval_shape(
                lambda: flat_opt_params_f64
            ),  # Pass ShapeDtypeStruct; flat_opt_params.shape is tuple, breaks FLO
            tags=lx.symmetric_tag,
        )

        jax.debug.print(
            "  ->[Implicit VJP] Solving symmetric float64 Hessian system with GMRES..."
        )

        # 4. Solve symmetric (possibly indefinite) active-set system in float64 with GMRES.
        # Lineax evaluates tolerances in RMS norm, so keep atol tiny (1e-8) so
        # stopping is governed by relative accuracy rtol=1e-4 independent of dimension.
        solver = lx.GMRES(rtol=1e-4, atol=1e-8, max_steps=200, restart=40)
        solution = lx.linear_solve(
            hessian_op, -flat_v_masked_f64, solver=solver, throw=False
        )

        # 5. Guard non-finite values safely and restore pytree structure
        safe_solution_value = jnp.where(
            jnp.isfinite(solution.value), solution.value, 0.0
        )
        w_pytree = unravel_fn_f64(safe_solution_value)

        jax.debug.print("  -> [Implicit VJP] Linear solve completed.")

        # 6. Algebraic KKT Output
        grad_l1 = {}
        grad_l2 = {}

        for k in feature_ids:
            w_matrix_k = w_pytree["weights"][k]
            opt_w_matrix_k = opt_params_f64["weights"][k]
            active_sub_mask_k = active_mask["weights"][k]

            # Recalculate heredity multiplier at the optimum for this order (from opt_params)
            multiplier_k = heredity_multiplier(opt_params_f64, k, parent_ids)

            # Partial derivative of outer loss w.r.t. L1_k (for active components):
            # sum_{j in S_k} w_j * multiplier_j * sign(beta_j)
            grad_l1_k = jnp.sum(
                jnp.where(
                    active_sub_mask_k,
                    w_matrix_k * multiplier_k * jnp.sign(opt_w_matrix_k),
                    0.0,
                )
            )
            grad_l1[k] = grad_l1_k.astype(out_dtype)

            # Partial derivative of outer loss w.r.t. L2_k (for active components):
            # sum_{j in S_k} w_j * 2 * beta_j
            grad_l2_k = jnp.sum(
                jnp.where(active_sub_mask_k, w_matrix_k * 2.0 * opt_w_matrix_k, 0.0)
            )
            grad_l2[k] = grad_l2_k.astype(out_dtype)

        return (
            None,  # init_params
            None,  # feature_ids
            None,  # parent_ids
            None,  # X_county_cont
            None,  # X_patch_cont
            None,  # patch_exposure
            None,  # group_ids
            None,  # y_county
            None,  # num_groups
            None,  # feature_sizes_tup
            grad_l1,  # l1_rates
            grad_l2,  # l2_rates
            None,  # inner_iters
            None,  # inner_tol
            None,  # group_mask
        )

    train_model_cpu.defvjp(train_fwd, train_bwd)
    return (train_model_cpu,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # ALO-CV using lineax to take advantage of JAX autodiff
    """)
    return


@app.cell
def _(compute_patch_log_worker, jax, jnp, lx, np, ravel_pytree):
    def compute_alo_compositional_active_only(
        params,
        feature_ids,
        X_county_cont,
        X_patch_cont,
        patch_exposure,
        group_ids,
        y_county,
        num_groups,
        l1_rates,
        l2_rates,
        alo_k=1,
        alo_cg_rtol=1e-4,
        alo_cg_atol=1e-8,
        alo_cg_max_steps=200,
        active_threshold=1e-6,
        alo_row_chunk_size=50_000,
    ):
        """
        Post-fit Leave-One-County-Out ALO diagnostic on the reduced active set,
        evaluated in float64 with 1e-4 damping via GMRES (compositional Poisson
        Hessians can be symmetric indefinite when under-predicted counties have
        within-county patch variance).
        """
        params_f64 = jax.tree_util.tree_map(
            lambda x: jnp.asarray(x, dtype=jnp.float64), params
        )
        X_county_f64 = jnp.asarray(X_county_cont, dtype=jnp.float64)
        X_patch_f64 = jnp.asarray(X_patch_cont, dtype=jnp.float64)
        exposure_f64 = jnp.asarray(patch_exposure, dtype=jnp.float64)
        y_county_f64 = jnp.asarray(y_county, dtype=jnp.float64)
        l2_rates_f64 = {
            k: jnp.asarray(val, dtype=jnp.float64) for k, val in l2_rates.items()
        }

        flat_p, unravel_fn = ravel_pytree(params_f64)
        n_obs = group_ids.shape[0]
        num_chunks = (n_obs + alo_row_chunk_size - 1) // alo_row_chunk_size
        padded_n = num_chunks * alo_row_chunk_size
        pad_n = padded_n - n_obs

        X_patch_pad = jnp.pad(X_patch_f64, ((0, pad_n), (0, 0)))
        exposure_pad = jnp.pad(exposure_f64, (0, pad_n))
        group_ids_pad = jnp.pad(group_ids, (0, pad_n))
        feature_ids_pad = {
            order: jnp.pad(ids, ((0, pad_n), (0, 0)))
            for order, ids in feature_ids.items()
        }
        row_mask_pad = jnp.arange(padded_n) < n_obs

        # Build active indices on the host so the reduced parameter vector has
        # the true active-set size. This function is intended for post-fit
        # diagnostics, not for the jitted bilevel loop.
        active_tree = jax.tree_util.tree_map(
            lambda x: jnp.abs(x) > active_threshold, params_f64
        )
        active_tree["bias"] = jnp.array(True)
        flat_active_mask, _ = ravel_pytree(active_tree)

        active_mask_host = np.asarray(jax.device_get(flat_active_mask), dtype=bool)
        active_idx_host = np.flatnonzero(active_mask_host).astype(np.int32)
        print(
            f"  -> [Active-set ALO] Active params: "
            f"{active_idx_host.size:,} / {flat_p.size:,}"
        )
        active_idx = jnp.array(active_idx_host, dtype=jnp.int32)
        theta0 = flat_p[active_idx]

        def expand_active(theta):
            flat_full = flat_p.at[active_idx].set(theta)
            return unravel_fn(flat_full)

        def chunked_mu(p):
            def scan_chunk(mu_acc, chunk_idx):
                start = chunk_idx * alo_row_chunk_size
                X_patch_chunk = jax.lax.dynamic_slice_in_dim(
                    X_patch_pad,
                    start,
                    alo_row_chunk_size,
                    axis=0,
                )
                exposure_chunk = jax.lax.dynamic_slice_in_dim(
                    exposure_pad,
                    start,
                    alo_row_chunk_size,
                    axis=0,
                )
                group_chunk = jax.lax.dynamic_slice_in_dim(
                    group_ids_pad,
                    start,
                    alo_row_chunk_size,
                    axis=0,
                )
                mask_chunk = jax.lax.dynamic_slice_in_dim(
                    row_mask_pad,
                    start,
                    alo_row_chunk_size,
                    axis=0,
                )
                feature_ids_chunk = {
                    order: jax.lax.dynamic_slice_in_dim(
                        ids,
                        start,
                        alo_row_chunk_size,
                        axis=0,
                    )
                    for order, ids in feature_ids_pad.items()
                }

                log_w = compute_patch_log_worker(
                    p,
                    feature_ids_chunk,
                    X_county_f64,
                    X_patch_chunk,
                    group_chunk,
                )
                workers = jnp.where(
                    mask_chunk,
                    exposure_chunk * jnp.exp(log_w),
                    0.0,
                )
                mu_acc += jax.ops.segment_sum(workers, group_chunk, num_groups)
                return mu_acc, None

            mu0 = jnp.zeros((num_groups,), dtype=jnp.float64)
            mu, _ = jax.lax.scan(scan_chunk, mu0, jnp.arange(num_chunks))
            return mu

        def group_nlls_from_mu(mu_c):
            return mu_c - y_county_f64 * jnp.log(mu_c + 1e-7)

        def group_nlls_active(theta):
            return group_nlls_from_mu(chunked_mu(expand_active(theta)))

        def smooth_loss_active(theta):
            p = expand_active(theta)
            group_nlls = group_nlls_from_mu(chunked_mu(p))
            total_l2_penalty = 0.0
            for k in feature_ids:
                total_l2_penalty += l2_rates_f64[k] * jnp.sum(p["weights"][k] ** 2)
            return jnp.mean(group_nlls) + total_l2_penalty

        group_nlls = group_nlls_active(theta0)

        if alo_k == 0:
            return jnp.mean(group_nlls)

        def hvp_active(v):
            _, hvp = jax.jvp(
                jax.grad(smooth_loss_active),
                (theta0,),
                (v,),
            )
            return hvp + 1e-4 * v

        hessian_op = lx.FunctionLinearOperator(
            hvp_active,
            jax.eval_shape(lambda: theta0),
            tags=lx.symmetric_tag,
        )
        solver = lx.GMRES(
            rtol=alo_cg_rtol,
            atol=alo_cg_atol,
            max_steps=alo_cg_max_steps,
            restart=40,
        )

        key = jax.random.PRNGKey(42)
        Z = jax.random.rademacher(key, (alo_k, num_groups), dtype=jnp.float64)

        def compute_trace_sample(z):
            def z_weighted_nll(theta):
                return jnp.sum(z * group_nlls_active(theta))

            v = jax.grad(z_weighted_nll)(theta0)
            sol = lx.linear_solve(hessian_op, v, solver=solver, throw=False)
            sol_value = jnp.where(jnp.isfinite(sol.value), sol.value, 0.0)
            return jnp.dot(v, sol_value)

        def scan_trace(total, z):
            return total + compute_trace_sample(z), None

        trace_total, _ = jax.lax.scan(scan_trace, jnp.array(0.0, dtype=jnp.float64), Z)
        trace_est = trace_total / alo_k
        alo_score = jnp.mean(group_nlls) + trace_est / (num_groups**2)

        return alo_score

    return (compute_alo_compositional_active_only,)


@app.cell
def _(
    compute_patch_log_worker,
    jax,
    jnp,
    lx,
    ppml_objective_compositional_smooth_only,
    ravel_pytree,
):
    def compute_alo_compositional(
        params,
        feature_ids,
        X_county_cont,
        X_patch_cont,
        patch_exposure,
        group_ids,
        y_county,
        num_groups,
        l1_rates,
        l2_rates,
        alo_k=2,
        alo_cg_rtol=1e-4,
        alo_cg_atol=1e-8,
        alo_cg_max_steps=200,
    ):
        """
        Post-fit Leave-One-County-Out ALO diagnostic on the full parameter
        vector using the symmetric active-set operator (I - D) + D H D + 1e-4 D
        solved via GMRES in float64. Intended as a post-fit diagnostic (not as
        a stop_gradient bilevel training objective).
        """
        params_f64 = jax.tree_util.tree_map(
            lambda x: jnp.asarray(x, dtype=jnp.float64), params
        )
        X_county_f64 = jnp.asarray(X_county_cont, dtype=jnp.float64)
        X_patch_f64 = jnp.asarray(X_patch_cont, dtype=jnp.float64)
        exposure_f64 = jnp.asarray(patch_exposure, dtype=jnp.float64)
        y_county_f64 = jnp.asarray(y_county, dtype=jnp.float64)
        l2_rates_f64 = {
            k: jnp.asarray(val, dtype=jnp.float64) for k, val in l2_rates.items()
        }

        flat_p, unravel_fn = ravel_pytree(params_f64)

        # 1. Active mask on the fitted optimum
        active_mask = jax.tree_util.tree_map(lambda x: jnp.abs(x) > 1e-6, params_f64)
        active_mask["bias"] = jnp.array(True)
        flat_active_mask, _ = ravel_pytree(active_mask)

        # 2. Smooth-Only Loss in float64 (do not take Hessian of L1 penalty)
        def flat_smooth_only_loss(p_flat):
            return ppml_objective_compositional_smooth_only(
                unravel_fn(p_flat),
                feature_ids,
                X_county_f64,
                X_patch_f64,
                exposure_f64,
                group_ids,
                y_county_f64,
                num_groups,
                l2_rates_f64,
            )

        def all_groups_nll(p_flat):
            p = unravel_fn(p_flat)
            log_w = compute_patch_log_worker(
                p,
                feature_ids,
                X_county_f64,
                X_patch_f64,
                group_ids,
            )
            workers_in_patch = exposure_f64 * jnp.exp(log_w)
            mu_c = jax.ops.segment_sum(workers_in_patch, group_ids, num_groups)
            return mu_c - y_county_f64 * jnp.log(mu_c + 1e-7)

        # 3. Matrix-free Hutchinson trace estimator with symmetric operator
        def compute_leverages(p_flat):
            def full_hvp_plus_ridge(tangent_vec_flat):
                v_active = jnp.where(flat_active_mask, tangent_vec_flat, 0.0)
                _, hvp_active_flat = jax.jvp(
                    jax.grad(flat_smooth_only_loss), (p_flat,), (v_active,)
                )

                damping_factor = 1e-4
                active_contrib = jnp.where(
                    flat_active_mask,
                    hvp_active_flat + damping_factor * v_active,
                    0.0,
                )
                inactive_contrib = jnp.where(~flat_active_mask, tangent_vec_flat, 0.0)
                return active_contrib + inactive_contrib

            hessian_op = lx.FunctionLinearOperator(
                full_hvp_plus_ridge,
                jax.eval_shape(lambda: p_flat),
                tags=lx.symmetric_tag,
            )

            solver = lx.GMRES(
                rtol=alo_cg_rtol,
                atol=alo_cg_atol,
                max_steps=alo_cg_max_steps,
                restart=40,
            )

            K = alo_k
            key = jax.random.PRNGKey(42)
            Z = jax.random.rademacher(key, (K, num_groups), dtype=jnp.float64)

            def compute_trace_sample(z):
                def z_weighted_nll(p):
                    return jnp.sum(z * all_groups_nll(p))

                v = jax.grad(z_weighted_nll)(p_flat)
                v_masked = jnp.where(flat_active_mask, v, 0.0)

                solution = lx.linear_solve(
                    hessian_op, v_masked, solver=solver, throw=False
                )
                w_safe = jnp.where(jnp.isfinite(solution.value), solution.value, 0.0)
                return jnp.dot(v_masked, w_safe)

            def scan_trace(total, z):
                return total + compute_trace_sample(z), None

            trace_total, _ = jax.lax.scan(
                scan_trace, jnp.array(0.0, dtype=jnp.float64), Z
            )
            return trace_total / K

        if alo_k == 0:
            sum_leverages = jnp.array(0.0, dtype=jnp.float64)
        else:
            sum_leverages = compute_leverages(flat_p)

        # 4. Leave-one-county-out ALO score
        group_nlls = all_groups_nll(flat_p)
        alo_score = jnp.mean(group_nlls) + (sum_leverages / (num_groups**2))

        jax.debug.print(
            "  -> [ALO-CV Diagnostic] Stochastic LOCO ALO: {alo:.4f} | Active Params: {k}",
            alo=alo_score,
            k=jnp.sum(flat_active_mask),
        )

        return alo_score

    return (compute_alo_compositional,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Bilevel meta-optimization to select optimal hyperparameters via county-blocked K-fold CV
    """)
    return


@app.cell
def _(jnp):
    def jax_inv_softplus(x):
        """
        Stable inverse softplus.
        """
        return jnp.log(jnp.expm1(x) + 1e-8)

    return (jax_inv_softplus,)


@app.cell
def _(compute_patch_log_worker, jax, jnp, parent_ids, train_model_cpu):
    def meta_loss_fn(
        raw_l1,
        raw_l2,
        init_fold_params,
        feature_ids,
        X_county_cont,
        X_patch_cont,
        acreage,
        group_ids,
        y_county,
        fold_ids,
        num_groups,
        n_folds,
        feature_sizes_tup,
        inner_iters,
        inner_tol,
    ):
        """
        Compute out-of-sample county-blocked K-fold validation Poisson NLL
        given L1 and L2 penalty rates. Differentiates cleanly through each
        fold's inner FISTA solution via the symmetric float64 implicit VJP
        without stop_gradient bias or county leakage.
        """
        # Enforce strict positivity constraints
        l1_rates = {k: jax.nn.softplus(v) for k, v in raw_l1.items()}
        l2_rates = {k: jax.nn.softplus(v) + 1e-4 for k, v in raw_l2.items()}

        total_val_nll = jnp.array(0.0, dtype=acreage.dtype)
        next_fold_params = []

        for fold_idx in range(n_folds):
            val_mask = (fold_ids == fold_idx).astype(acreage.dtype)
            train_mask = 1.0 - val_mask

            opt_fold_params = train_model_cpu(
                init_fold_params[fold_idx],
                feature_ids,
                parent_ids,
                X_county_cont,
                X_patch_cont,
                acreage,
                group_ids,
                y_county,
                num_groups,
                feature_sizes_tup,
                l1_rates,
                l2_rates,
                inner_iters,
                inner_tol,
                train_mask,
            )

            log_w = compute_patch_log_worker(
                opt_fold_params,
                feature_ids,
                X_county_cont,
                X_patch_cont,
                group_ids,
            )
            workers_in_patch = acreage * jnp.exp(log_w)
            mu_c = jax.ops.segment_sum(workers_in_patch, group_ids, num_groups)
            group_nlls = mu_c - y_county * jnp.log(mu_c + 1e-7)

            total_val_nll = total_val_nll + jnp.sum(val_mask * group_nlls)
            next_fold_params.append(opt_fold_params)

        cv_val_nll = total_val_nll / num_groups
        return cv_val_nll, tuple(next_fold_params)

    # JIT the meta-gradient calculator
    meta_val_and_grad = jax.jit(
        jax.value_and_grad(meta_loss_fn, argnums=(0, 1), has_aux=True),
        static_argnames=[
            "num_groups",
            "n_folds",
            "feature_sizes_tup",
            "inner_iters",
            "inner_tol",
        ],
    )
    return (meta_val_and_grad,)


@app.cell
def _(jax, jnp, meta_val_and_grad, optax, partial):
    @partial(
        jax.jit,
        static_argnames=[
            "num_groups",
            "n_folds",
            "feature_sizes_tup",
            "target_iters",
            "patience",
            "outer_tol",
            "meta_optimizer",
            "inner_iters",
            "inner_tol",
        ],
    )
    def compiled_meta_loop(
        carry_init,
        feature_ids,
        X_county_cont,
        X_patch_cont,
        acreage,
        group_ids,
        y_county,
        fold_ids,
        num_groups,
        n_folds,
        feature_sizes_tup,
        target_iters,
        patience,
        outer_tol,
        meta_optimizer,
        inner_iters,
        inner_tol,
    ):
        """
        Natively compiled XLA outer While Loop. Runs entirely on GPU.
        """

        def cond_fn(carry):
            # 1. Unpack the exact state we need to check
            i, _chunk_i, _, _, _, _, wait, _, _ = carry

            # 2. Loop continues ONLY if both conditions are True
            not_max_iter = i < target_iters
            not_out_of_patience = wait < patience

            return jnp.logical_and(not_max_iter, not_out_of_patience)

        def body_fn(carry):
            # 1. Unpack the carry
            (
                i,
                chunk_i,
                hparams,
                opt_state,
                best_hparams,
                best_val_nll,
                wait,
                history_buffer,
                fold_inner_params,
            ) = carry
            raw_l1, raw_l2 = hparams

            # 2. Execute the Inner Bilevel Step (Computes Held-Out CV NLL & Gradients)
            (val_nll, new_fold_inner_params), (gl1, gl2) = meta_val_and_grad(
                raw_l1,
                raw_l2,
                fold_inner_params,
                feature_ids,
                X_county_cont,
                X_patch_cont,
                acreage,
                group_ids,
                y_county,
                fold_ids,
                num_groups,
                n_folds,
                feature_sizes_tup,
                inner_iters,
                inner_tol,
            )

            # 3. Early Stopping Math
            improved = val_nll < (best_val_nll - outer_tol)
            new_best_val_nll = jnp.where(improved, val_nll, best_val_nll)
            new_wait = jnp.where(improved, 0, wait + 1)

            # 4. Conditionally update PyTrees (Dictionaries)
            new_best_hparams = jax.tree_util.tree_map(
                lambda current_val, best_val: jnp.where(
                    improved, current_val, best_val
                ),
                hparams,
                best_hparams,
            )

            # 5. Apply Meta-Optimizer Updates
            updates, new_opt_state = meta_optimizer.update(
                (gl1, gl2), opt_state, hparams
            )
            new_hparams = optax.apply_updates(hparams, updates)

            # 6. Calculate and store telemetry in VRAM; telemetry extracted asynchronously
            act_l1_vals = jax.tree_util.tree_leaves(
                jax.tree_util.tree_map(jax.nn.softplus, raw_l1)
            )
            mean_l1 = jnp.mean(jnp.array(act_l1_vals))

            new_metric_row = jnp.array([i, val_nll, mean_l1, new_wait], dtype=jnp.float32)
            new_history_buffer = history_buffer.at[chunk_i].set(new_metric_row)

            jax.debug.print(
                "Step {i} | County-Blocked CV NLL: {val_nll} | Mean L1: {l1} | Wait: {w}/{p}",
                i=i,
                val_nll=val_nll,
                l1=mean_l1,
                w=new_wait,
                p=patience,
            )

            # 7. Repack carry, incrementing both the global step (i) and local step (chunk_i)
            return (
                i + 1,
                chunk_i + 1,
                new_hparams,
                new_opt_state,
                new_best_hparams,
                new_best_val_nll,
                new_wait,
                new_history_buffer,
                new_fold_inner_params,
            )

        # Execute the loop
        final_carry = jax.lax.while_loop(cond_fn, body_fn, carry_init)
        return final_carry

    return (compiled_meta_loop,)


@app.cell
def _(optax):
    # We want to use ADAM as our hyperparameter optimizer
    def make_meta_optimizer(meta_lr=0.01, clip_norm=1.0):
        return optax.chain(
            optax.clip_by_global_norm(clip_norm),
            optax.adam(learning_rate=meta_lr),
        )

    return (make_meta_optimizer,)


@app.cell
def _(jnp):
    def restore_leaves(loaded_leaves, template_leaves):
        restored = []
        for loaded, template in zip(loaded_leaves, template_leaves):
            if hasattr(template, "dtype"):
                restored.append(jnp.array(loaded, dtype=template.dtype))
            else:
                restored.append(loaded)
        return restored

    return (restore_leaves,)


@app.function
def to_serializable(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    if hasattr(x, "item"):
        return x.item()
    return x


@app.cell
def _(
    compiled_meta_loop,
    get_hparam_templates,
    initialize_params,
    jax,
    jax_inv_softplus,
    jnp,
    load_meta_checkpoint,
    make_meta_optimizer,
    save_meta_checkpoint,
    time,
):
    def run_meta_optimization_chunked(
        feature_ids,
        X_county_cont,
        X_patch_cont,
        acreage,
        group_ids,
        y_county,
        fold_ids,
        num_groups,
        feature_sizes_tup,
        model_spec,
        meta_objective,
        n_folds=5,
        outer_iters=400,
        outer_tol=1e-3,
        patience=30,
        chunk_size=20,
        inner_iters=250,
        inner_tol=1e-4,
        checkpoint_path=None,
        log_path=None,
        meta_lr=0.01,  # ADAM params
        clip_norm=1.0,
        reset=False,
    ):
        if checkpoint_path is None or log_path is None:
            raise ValueError(
                "Cutoff-specific checkpoint_path and log_path are required."
            )

        meta_optimizer = make_meta_optimizer(meta_lr=meta_lr, clip_norm=clip_norm)

        # ---------------------------------------------------------
        # STATE INITIALIZATION & ROBUST DESERIALIZATION
        # ---------------------------------------------------------
        if checkpoint_path.exists() and not reset:
            hparams_template, state_template = get_hparam_templates(
                meta_optimizer, jax_inv_softplus
            )
            num_continuous = X_county_cont.shape[1] + X_patch_cont.shape[1]
            inner_params_template = initialize_params(feature_sizes_tup, num_continuous)
            checkpoint = load_meta_checkpoint(
                checkpoint_path,
                expected_model_spec=model_spec,
                expected_meta_objective=meta_objective,
                hparams_template=hparams_template,
                state_template=state_template,
                inner_params_template=inner_params_template,
            )
            hparams = checkpoint["hparams"]
            state = checkpoint["opt_state"]
            best_hparams = checkpoint["best_hparams"]
            best_val_nll = checkpoint["best_val_nll"]
            wait = checkpoint["wait"]
            inner_params = checkpoint["inner_params"]
            start_iter = checkpoint["iter"]

            print(
                f"\n--- Resuming Bilevel Hyperparameter Tuning from {checkpoint_path.name} ---"
            )
            print(
                f"Resuming at Iteration {start_iter} (Best CV NLL so far: {float(best_val_nll):.4f} | Patience: {int(wait)}/{patience})"
            )

        else:
            print("\n--- Starting Bilevel Hyperparameter Tuning from Scratch ---")
            hparams, state = get_hparam_templates(meta_optimizer, jax_inv_softplus)
            best_hparams = hparams
            best_val_nll = jnp.array(jnp.inf, dtype=jnp.float32)
            wait = jnp.array(0, dtype=jnp.int32)
            start_iter = 0
            # Generate initial weights from scratch if not previously logged
            num_continuous = X_county_cont.shape[1] + X_patch_cont.shape[1]
            inner_params = initialize_params(feature_sizes_tup, num_continuous)

            with open(log_path, "w") as f:
                f.write("Step,County_Blocked_CV_NLL,Mean_L1_Penalty,Wait\n")

        # Maintain per-fold warm-start parameters in device carry; serialize the
        # mean parameter pytree to keep checkpoints compact and compatible.
        fold_inner_params = tuple(inner_params for _ in range(n_folds))

        print(
            f"--- Chunked XLA Meta-Optimization ({n_folds}-Fold County-Blocked CV, "
            f"Chunk Size: {chunk_size}, Total Target: {outer_iters}) ---"
        )

        # CHUNKING loop starts here
        current_iter = start_iter

        # wait defensively wrapped with int()
        while current_iter < outer_iters and int(wait) < patience:
            iters_this_chunk = min(chunk_size, outer_iters - current_iter)
            target_iter = current_iter + iters_this_chunk

            # Pre-allocate telemetry buffer
            history_buffer = jnp.zeros((chunk_size, 4), dtype=jnp.float32)
            chunk_idx_start = jnp.array(0, dtype=jnp.int32)

            carry_init = (
                jnp.array(current_iter, dtype=jnp.int32),
                chunk_idx_start,
                hparams,
                state,
                best_hparams,
                best_val_nll,
                wait,
                history_buffer,
                fold_inner_params,
            )

            # Dispatch chunk to XLA
            t0 = time.time()
            final_carry = compiled_meta_loop(
                carry_init,
                feature_ids,
                X_county_cont,
                X_patch_cont,
                acreage,
                group_ids,
                y_county,
                fold_ids,
                num_groups,
                n_folds,
                feature_sizes_tup,
                target_iters=target_iter,
                patience=patience,
                outer_tol=outer_tol,
                meta_optimizer=meta_optimizer,
                inner_iters=inner_iters,
                inner_tol=inner_tol,
            )
            final_carry = jax.block_until_ready(final_carry)
            t1 = time.time()

            # Unpack carry
            (
                current_iter_jax,
                chunk_steps_completed,
                hparams,
                state,
                best_hparams,
                best_val_nll,
                wait,
                finished_history,
                fold_inner_params,
            ) = final_carry
            current_iter = int(current_iter_jax)
            inner_params = jax.tree_util.tree_map(
                lambda *xs: sum(xs) / float(n_folds),
                *fold_inner_params,
            )

            print(
                f"  [Host Sync] Chunk completed in {t1 - t0:.2f}s. Global Iter: {current_iter}. Best CV NLL: {float(best_val_nll):.4f}"
            )

            # Write telemetry to CSV, async after each GPU chunk
            with open(log_path, "a") as f:
                for row in range(int(chunk_steps_completed)):
                    step_val, val_nll_val, l1_val, wait_val = finished_history[row]
                    f.write(
                        f"{int(step_val)},{float(val_nll_val):.4f},{float(l1_val):.6f},{int(wait_val)}\n"
                    )

            save_meta_checkpoint(
                checkpoint_path,
                model_spec=model_spec,
                meta_objective=meta_objective,
                iteration=current_iter,
                hparams=hparams,
                opt_state=state,
                best_hparams=best_hparams,
                best_val_nll=best_val_nll,
                wait=wait,
                inner_params=inner_params,
            )

        # Final extraction (defensively wrapped with int())
        if int(wait) >= patience:
            print(
                f"\n[!] Convergence Reached: County-Blocked CV NLL has not improved by {outer_tol} in {patience} steps."
            )
        elif current_iter >= outer_iters:
            print(f"\n[!] Maximum target iterations ({outer_iters}) reached.")

        best_raw_l1, best_raw_l2 = best_hparams
        final_l1 = {k: jax.nn.softplus(v) for k, v in best_raw_l1.items()}
        final_l2 = {k: jax.nn.softplus(v) + 1e-4 for k, v in best_raw_l2.items()}

        return final_l1, final_l2, inner_params

    return (run_meta_optimization_chunked,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Create functions for robust restarting and refinement
    """)
    return


@app.cell
def _(jax, json):
    def save_meta_checkpoint(
        path,
        *,
        model_spec,
        meta_objective,
        iteration,
        hparams,
        opt_state,
        best_hparams,
        best_val_nll,
        wait,
        inner_params,
    ):
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        data = {
            "model_spec": model_spec,
            "meta_objective": meta_objective,
            "iter": int(iteration),
            "hparams_leaves": [
                to_serializable(x) for x in jax.tree_util.tree_leaves(hparams)
            ],
            "state_leaves": [
                to_serializable(x) for x in jax.tree_util.tree_leaves(opt_state)
            ],
            "best_hparams_leaves": [
                to_serializable(x) for x in jax.tree_util.tree_leaves(best_hparams)
            ],
            "best_val_nll": float(best_val_nll),
            "wait": int(wait),
            "inner_params_leaves": [
                to_serializable(x) for x in jax.tree_util.tree_leaves(inner_params)
            ],
        }
        with open(tmp_path, "w") as f:
            json.dump(data, f, indent=4)
        tmp_path.replace(path)

    return (save_meta_checkpoint,)


@app.cell
def _(jax, jnp, json, restore_leaves):
    def load_meta_checkpoint(
        path,
        *,
        expected_model_spec,
        expected_meta_objective,
        hparams_template,
        state_template,
        inner_params_template,
    ):
        with open(path, "r") as f:
            chkpt = json.load(f)
        if chkpt.get("model_spec") != expected_model_spec:
            raise ValueError(
                f"Stale or incompatible checkpoint {path.name}: expected "
                f"model_spec={expected_model_spec!r}, observed "
                f"{chkpt.get('model_spec')!r}. Delete it or use a checkpoint "
                "created by the current specification."
            )
        if chkpt.get("meta_objective") != expected_meta_objective:
            raise ValueError(
                f"Stale or incompatible checkpoint {path.name}: expected "
                f"meta_objective={expected_meta_objective!r}, observed "
                f"{chkpt.get('meta_objective')!r}. Archive/remove the pre-fix "
                "checkpoint or run with reset=True."
            )

        hparams_template_leaves, hparams_treedef = jax.tree_util.tree_flatten(
            hparams_template
        )
        state_template_leaves, state_treedef = jax.tree_util.tree_flatten(
            state_template
        )
        inner_template_leaves, inner_treedef = jax.tree_util.tree_flatten(
            inner_params_template
        )

        hparams = jax.tree_util.tree_unflatten(
            hparams_treedef,
            restore_leaves(chkpt["hparams_leaves"], hparams_template_leaves),
        )
        opt_state = jax.tree_util.tree_unflatten(
            state_treedef,
            restore_leaves(chkpt["state_leaves"], state_template_leaves),
        )
        best_hparams = jax.tree_util.tree_unflatten(
            hparams_treedef,
            restore_leaves(chkpt["best_hparams_leaves"], hparams_template_leaves),
        )
        inner_params = jax.tree_util.tree_unflatten(
            inner_treedef,
            restore_leaves(chkpt["inner_params_leaves"], inner_template_leaves),
        )

        return {
            "iter": int(chkpt["iter"]),
            "hparams": hparams,
            "opt_state": opt_state,
            "best_hparams": best_hparams,
            "best_val_nll": jnp.array(chkpt["best_val_nll"], dtype=jnp.float32),
            "wait": jnp.array(chkpt["wait"], dtype=jnp.int32),
            "inner_params": inner_params,
        }

    return (load_meta_checkpoint,)


@app.cell
def _(jnp):
    def get_hparam_templates(meta_optimizer, jax_inv_softplus):
        raw_l1 = {
            k: jnp.array(jax_inv_softplus(0.01 * (2.0 ** (k - 1))), dtype=jnp.float32)
            for k in range(1, 4)
        }
        raw_l2 = {
            k: jnp.array(jax_inv_softplus(0.005 * (2.0 ** (k - 1))), dtype=jnp.float32)
            for k in range(1, 4)
        }
        hparams = (raw_l1, raw_l2)
        state = meta_optimizer.init(hparams)
        return hparams, state

    return (get_hparam_templates,)


@app.cell
def _(get_hparam_templates, jax, load_meta_checkpoint, save_meta_checkpoint):
    def create_restart_from_best_checkpoint(
        source_checkpoint_path,
        restart_checkpoint_path,
        *,
        model_spec,
        meta_objective,
        meta_optimizer,
        initialize_params,
        train_model_inner,
        feature_ids,
        parent_ids,
        X_county_cont,
        X_patch_cont,
        patch_exposure,
        group_ids,
        y_target_count,
        num_groups,
        feature_sizes_tup,
        jax_inv_softplus,
        refit_inner_iters=1000,
        refit_inner_tol=1e-6,
        restart_iter=0,
    ):
        hparams_template, state_template = get_hparam_templates(
            meta_optimizer,
            jax_inv_softplus,
        )

        num_continuous = X_county_cont.shape[1] + X_patch_cont.shape[1]
        inner_template = initialize_params(feature_sizes_tup, num_continuous)

        loaded = load_meta_checkpoint(
            source_checkpoint_path,
            expected_model_spec=model_spec,
            expected_meta_objective=meta_objective,
            hparams_template=hparams_template,
            state_template=state_template,
            inner_params_template=inner_template,
        )

        best_hparams = loaded["best_hparams"]
        best_raw_l1, best_raw_l2 = best_hparams

        best_l1 = {k: jax.nn.softplus(v) for k, v in best_raw_l1.items()}
        best_l2 = {k: jax.nn.softplus(v) + 1e-4 for k, v in best_raw_l2.items()}

        # Use loaded inner params as warm start, refit on 100% of counties under best hparams.
        best_inner_params = train_model_inner(
            loaded["inner_params"],
            feature_ids,
            parent_ids,
            X_county_cont,
            X_patch_cont,
            patch_exposure,
            group_ids,
            y_target_count,
            num_groups,
            feature_sizes_tup,
            best_l1,
            best_l2,
            inner_iters=refit_inner_iters,
            inner_tol=refit_inner_tol,
        )

        fresh_state = meta_optimizer.init(best_hparams)

        save_meta_checkpoint(
            restart_checkpoint_path,
            model_spec=model_spec,
            meta_objective=meta_objective,
            iteration=restart_iter,
            hparams=best_hparams,
            opt_state=fresh_state,
            best_hparams=best_hparams,
            best_val_nll=loaded["best_val_nll"],
            wait=0,
            inner_params=best_inner_params,
        )

        return restart_checkpoint_path

    return


@app.cell
def _(
    compute_alo_compositional_active_only,
    get_hparam_templates,
    jax,
    load_meta_checkpoint,
):
    def evaluate_checkpoint_best_hparams(
        checkpoint_path,
        *,
        model_spec,
        meta_objective,
        meta_optimizer,
        initialize_params,
        train_model_inner,
        compute_alo_compositional,
        feature_ids,
        parent_ids,
        X_county_cont,
        X_patch_cont,
        patch_exposure,
        group_ids,
        y_target_count,
        num_groups,
        feature_sizes_tup,
        jax_inv_softplus,
        inner_iters=1000,
        inner_tol=1e-6,
        alo_k=2,
        alo_cg_rtol=1e-4,
        alo_cg_atol=1e-8,
        alo_cg_max_steps=200,
        use_active_alo=True,
        active_threshold=1e-6,
        alo_row_chunk_size=50_000,
    ):
        hparams_template, state_template = get_hparam_templates(
            meta_optimizer,
            jax_inv_softplus,
        )

        num_continuous = X_county_cont.shape[1] + X_patch_cont.shape[1]
        inner_template = initialize_params(feature_sizes_tup, num_continuous)

        loaded = load_meta_checkpoint(
            checkpoint_path,
            expected_model_spec=model_spec,
            expected_meta_objective=meta_objective,
            hparams_template=hparams_template,
            state_template=state_template,
            inner_params_template=inner_template,
        )

        best_raw_l1, best_raw_l2 = loaded["best_hparams"]
        best_l1 = {k: jax.nn.softplus(v) for k, v in best_raw_l1.items()}
        best_l2 = {k: jax.nn.softplus(v) + 1e-4 for k, v in best_raw_l2.items()}

        # Final refit on 100% of counties (group_mask=None -> uniform over all counties)
        params = train_model_inner(
            loaded["inner_params"],
            feature_ids,
            parent_ids,
            X_county_cont,
            X_patch_cont,
            patch_exposure,
            group_ids,
            y_target_count,
            num_groups,
            feature_sizes_tup,
            best_l1,
            best_l2,
            inner_iters=inner_iters,
            inner_tol=inner_tol,
        )

        # Post-fit Leave-One-County-Out ALO diagnostic in float64
        if use_active_alo:
            alo = compute_alo_compositional_active_only(
                params,
                feature_ids,
                X_county_cont,
                X_patch_cont,
                patch_exposure,
                group_ids,
                y_target_count,
                num_groups,
                best_l1,
                best_l2,
                alo_k,
                alo_cg_rtol,
                alo_cg_atol,
                alo_cg_max_steps,
                active_threshold=active_threshold,
                alo_row_chunk_size=alo_row_chunk_size,
            )
        else:
            alo = compute_alo_compositional(
                params,
                feature_ids,
                X_county_cont,
                X_patch_cont,
                patch_exposure,
                group_ids,
                y_target_count,
                num_groups,
                best_l1,
                best_l2,
                alo_k,
                alo_cg_rtol,
                alo_cg_atol,
                alo_cg_max_steps,
            )

        return alo, params, best_l1, best_l2

    return (evaluate_checkpoint_best_hparams,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Perform bilevel optimization to find optimal L1 and L2 rates
    """)
    return


@app.cell
def _(
    bea,
    cat_cols,
    climate,
    county_cont_cols,
    cutoff_year,
    h2a,
    np,
    patch_cont_cols,
    prep_jax_composition_arrays,
    soil,
):
    # Prep input data (collapsed to 1 row per unique county using exact Poisson sufficient statistics)
    n_cv_folds = 5
    (
        feature_ids,
        feature_sizes,
        _feature_names,
        categorical_feature_metadata,
        parent_ids,
        X_county_cont,
        X_patch_cont,
        patch_exposure,
        group_ids,
        y_target_count,
        num_groups,
        merged_df,
        continuous_transforms,
        fold_ids,
        _training_year_bounds,
    ) = prep_jax_composition_arrays(
        h2a,
        bea,
        soil,
        climate,
        county_cont_cols,
        patch_cont_cols,
        cat_cols,
        max_order=3,
        n_folds=n_cv_folds,
    )
    feature_sizes_tup = tuple(sorted(feature_sizes.items()))

    _training_year_min, _training_year_max = _training_year_bounds
    if _training_year_min != 2008 or _training_year_max != cutoff_year:
        raise ValueError(
            "Unexpected fitted-model training window: "
            f"expected 2008-{cutoff_year}, observed "
            f"{_training_year_min}-{_training_year_max}."
        )
    print(
        f"Fitted-model training sample spans "
        f"{_training_year_min}-{_training_year_max} (inclusive), collapsed to "
        f"{num_groups:,} unique counties ({merged_df.height:,} soil patches, "
        f"{n_cv_folds} county-blocked CV folds)."
    )

    # Check for any remaining NaNs or Infs
    assert not np.isnan(y_target_count).any(), "NaNs detected in target count!"
    assert not np.isinf(y_target_count).any(), "Infs detected in target count!"
    print(f"Target Max Count: {np.max(y_target_count):.4f}")
    print(f"Target Min Count: {np.min(y_target_count):.4f}")

    # Check inheritance parent lookup
    for order in sorted(k for k in feature_sizes if k > 1):
        assert order in parent_ids, f"Missing parent_ids[{order}]"
        assert int(parent_ids[order].min()) >= 0
        assert int(parent_ids[order].max()) < feature_sizes[order - 1]
        print(
            f"Order {order}: parent_ids shape={parent_ids[order].shape}, "
            f"max parent id={int(parent_ids[order].max())}, "
            f"parent feature size={feature_sizes[order - 1]}"
        )
    return (
        X_county_cont,
        X_patch_cont,
        categorical_feature_metadata,
        continuous_transforms,
        feature_ids,
        feature_sizes_tup,
        fold_ids,
        group_ids,
        merged_df,
        n_cv_folds,
        num_groups,
        parent_ids,
        patch_exposure,
        y_target_count,
    )


@app.cell
def _(
    X_county_cont,
    X_patch_cont,
    code_path,
    cutoff_year,
    feature_ids,
    feature_sizes_tup,
    fold_ids,
    group_ids,
    meta_objective,
    model_spec,
    n_cv_folds,
    num_groups,
    patch_exposure,
    run_meta_optimization_chunked,
    time,
    y_target_count,
):
    start_time = time.perf_counter()
    # Tune L1 and L2 via county-blocked K-fold CV (full XLA dispatch)
    checkpoint_path = (
        code_path / "json" / f"meta_ppml_opt_checkpoint_cutoff_{cutoff_year}.json"
    )
    log_path = code_path / "json" / f"meta_ppml_opt_log_cutoff_{cutoff_year}.csv"
    _best_l1, _best_l2, _final_inner_param = run_meta_optimization_chunked(
        feature_ids,
        X_county_cont,
        X_patch_cont,
        patch_exposure,
        group_ids,
        y_target_count,
        fold_ids,
        num_groups,
        feature_sizes_tup,
        model_spec=model_spec,
        meta_objective=meta_objective,
        n_folds=n_cv_folds,
        outer_iters=1000,
        patience=50,
        chunk_size=10,
        inner_iters=500,
        inner_tol=1e-4,
        checkpoint_path=checkpoint_path,
        log_path=log_path,
        meta_lr=0.01,
        clip_norm=1.0,
        reset=False,
    )
    return checkpoint_path, start_time


@app.cell
def _(start_time, time):
    end_time = time.perf_counter()
    print(f"Execution time: {end_time - start_time:.6f} seconds")
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Check best iter with stricter parameters
    """)
    return


@app.cell
def _(
    X_county_cont,
    X_patch_cont,
    checkpoint_path,
    compute_alo_compositional,
    evaluate_checkpoint_best_hparams,
    feature_ids,
    feature_sizes_tup,
    group_ids,
    initialize_params,
    jax_inv_softplus,
    make_meta_optimizer,
    meta_objective,
    model_spec,
    num_groups,
    parent_ids,
    patch_exposure,
    train_model_inner,
    y_target_count,
):
    meta_optimizer = make_meta_optimizer(meta_lr=0.01, clip_norm=1.0)
    alo_check, trained_params, _best_l1, _best_l2 = evaluate_checkpoint_best_hparams(
        checkpoint_path,
        model_spec=model_spec,
        meta_objective=meta_objective,
        meta_optimizer=meta_optimizer,
        initialize_params=initialize_params,
        train_model_inner=train_model_inner,
        compute_alo_compositional=compute_alo_compositional,
        feature_ids=feature_ids,
        parent_ids=parent_ids,
        X_county_cont=X_county_cont,
        X_patch_cont=X_patch_cont,
        patch_exposure=patch_exposure,
        group_ids=group_ids,
        y_target_count=y_target_count,
        num_groups=num_groups,
        feature_sizes_tup=feature_sizes_tup,
        jax_inv_softplus=jax_inv_softplus,
        inner_iters=1000,
        inner_tol=1e-6,
        alo_k=2,
        alo_cg_rtol=1e-4,
        alo_cg_atol=1e-8,
        alo_cg_max_steps=200,
    )
    print("\n--- Model Estimation with Optimized Penalty Parameters ---")
    print(f"Post-fit LOCO ALO-CV Diagnostic: {float(alo_check):.4f}")
    print(f"Final Global Base Rate (Bias): {trained_params['bias']:.4f}")
    return (trained_params,)


@app.cell
def _(np, pl):
    def flatten_fitted_model(
        params,
        categorical_feature_metadata,
        continuous_transforms,
        county_cont_cols,
        patch_cont_cols,
        cutoff_year,
        model_spec,
    ):
        covariates = [("county", covariate) for covariate in county_cont_cols] + [
            ("patch", covariate) for covariate in patch_cont_cols
        ]

        rows = [
            {
                "cutoff_year": cutoff_year,
                "model_spec": model_spec,
                "record_type": "global_bias",
                "interaction_order": None,
                "feature_id": None,
                "feature_name": None,
                "categorical_columns": None,
                "categorical_values": None,
                "covariate_scope": None,
                "covariate": None,
                "coefficient": float(np.float32(params["bias"])),
                "imputation_value": None,
                "center": None,
                "scale": None,
            }
        ]

        expected_width = 1 + len(covariates)
        for order in sorted(params["weights"]):
            weights = np.asarray(params["weights"][order], dtype=np.float32)
            metadata = sorted(
                categorical_feature_metadata[order], key=lambda item: item[0]
            )
            if weights.shape != (len(metadata), expected_width):
                raise ValueError(
                    f"Order-{order} coefficient shape {weights.shape} does not match "
                    f"{len(metadata)} categorical features and {len(covariates)} "
                    "continuous covariates."
                )

            for feature_id, feature_name, columns, values in metadata:
                for coefficient_index in range(expected_width):
                    if coefficient_index == 0:
                        covariate_scope = None
                        covariate = None
                    else:
                        covariate_scope, covariate = covariates[coefficient_index - 1]

                    coefficient = weights[feature_id, coefficient_index]
                    if not np.isfinite(coefficient):
                        raise ValueError(
                            f"Non-finite coefficient for order {order}, "
                            f"feature {feature_id}, index {coefficient_index}."
                        )
                    rows.append(
                        {
                            "cutoff_year": cutoff_year,
                            "model_spec": model_spec,
                            "record_type": "weight",
                            "interaction_order": order,
                            "feature_id": feature_id,
                            "feature_name": feature_name,
                            "categorical_columns": list(columns),
                            "categorical_values": list(values),
                            "covariate_scope": covariate_scope,
                            "covariate": covariate,
                            "coefficient": float(coefficient),
                            "imputation_value": None,
                            "center": None,
                            "scale": None,
                        }
                    )

        transform_keys = {
            (transform["covariate_scope"], transform["covariate"])
            for transform in continuous_transforms
        }
        if len(continuous_transforms) != len(covariates) or transform_keys != set(
            covariates
        ):
            raise ValueError(
                "Saved continuous transforms do not match the model covariates."
            )
        for transform in continuous_transforms:
            for field in ("imputation_value", "center", "scale"):
                if not np.isfinite(transform[field]):
                    raise ValueError(
                        f"Non-finite {field} for continuous covariate "
                        f"{transform['covariate']!r}."
                    )
            rows.append(
                {
                    "cutoff_year": cutoff_year,
                    "model_spec": model_spec,
                    "record_type": "continuous_transform",
                    "interaction_order": None,
                    "feature_id": None,
                    "feature_name": None,
                    "categorical_columns": None,
                    "categorical_values": None,
                    "covariate_scope": transform["covariate_scope"],
                    "covariate": transform["covariate"],
                    "coefficient": None,
                    "imputation_value": transform["imputation_value"],
                    "center": transform["center"],
                    "scale": transform["scale"],
                }
            )

        schema = {
            "cutoff_year": pl.Int32,
            "model_spec": pl.String,
            "record_type": pl.String,
            "interaction_order": pl.Int32,
            "feature_id": pl.Int32,
            "feature_name": pl.String,
            "categorical_columns": pl.List(pl.String),
            "categorical_values": pl.List(pl.String),
            "covariate_scope": pl.String,
            "covariate": pl.String,
            "coefficient": pl.Float32,
            "imputation_value": pl.Float32,
            "center": pl.Float32,
            "scale": pl.Float32,
        }
        return pl.DataFrame(rows, schema=schema, orient="row")

    return (flatten_fitted_model,)


@app.cell
def _(
    binary_path,
    categorical_feature_metadata,
    continuous_transforms,
    county_cont_cols,
    cutoff_year,
    flatten_fitted_model,
    model_spec,
    patch_cont_cols,
    pl,
    trained_params,
):
    model_parameters_df = flatten_fitted_model(
        trained_params,
        categorical_feature_metadata,
        continuous_transforms,
        county_cont_cols,
        patch_cont_cols,
        cutoff_year,
        model_spec,
    )
    model_parameters_path = (
        binary_path / f"h2a_prediction_elastic_net_model_cutoff_{cutoff_year}.parquet"
    )
    model_parameters_df.write_parquet(model_parameters_path)
    _coefficient_count = model_parameters_df.filter(
        pl.col("record_type").is_in(["global_bias", "weight"])
    ).height
    print(
        f"Saved {_coefficient_count:,} fitted coefficients for {model_spec} "
        f"to {model_parameters_path}"
    )
    return (model_parameters_path,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Obtain predictions
    """)
    return


@app.cell
def _(jnp, trained_params):
    print("\nSparsity Report (Threshold 1e-3):")
    for _order, _w in sorted(trained_params["weights"].items()):
        _active_weights = jnp.sum(jnp.abs(_w) > 1e-3)
        print(f"  Order {_order} total weights active: {_active_weights} / {_w.size}")
    return


@app.cell
def _(compute_patch_log_worker, jax, jnp):
    def predicted_h2a_county_year(
        params,
        feature_ids,
        X_county_cont,
        X_patch_cont,
        patch_exposure,
        group_ids,
        num_groups,
    ):
        log_worker_per_patch = compute_patch_log_worker(
            params,
            feature_ids,
            X_county_cont,
            X_patch_cont,
            group_ids,
        )
        workers_in_patch = patch_exposure * jnp.exp(log_worker_per_patch)
        return jax.ops.segment_sum(workers_in_patch, group_ids, num_groups)

    return (predicted_h2a_county_year,)


@app.cell
def _(
    X_county_cont,
    X_patch_cont,
    county_cont_cols,
    feature_ids,
    group_ids,
    jnp,
    merged_df,
    model_parameters_path,
    model_spec,
    np,
    num_groups,
    patch_cont_cols,
    patch_exposure,
    pl,
    predicted_h2a_county_year,
    trained_params,
):
    # Read the artifact back and reconstruct the full fitted design/parameters.
    # This makes the saved model self-checking and guards against schema changes
    # that would silently make later scoring disagree with training.
    _saved_model = pl.read_parquet(model_parameters_path)
    _expected_columns = [
        "cutoff_year",
        "model_spec",
        "record_type",
        "interaction_order",
        "feature_id",
        "feature_name",
        "categorical_columns",
        "categorical_values",
        "covariate_scope",
        "covariate",
        "coefficient",
        "imputation_value",
        "center",
        "scale",
    ]
    if _saved_model.columns != _expected_columns:
        raise ValueError(f"Unexpected saved-model schema: {_saved_model.columns!r}.")
    if _saved_model["model_spec"].unique().to_list() != [model_spec]:
        raise ValueError("Saved model has an unexpected model_spec marker.")

    _bias_rows = _saved_model.filter(pl.col("record_type") == "global_bias")
    if _bias_rows.height != 1:
        raise ValueError("Saved model must contain exactly one global bias row.")

    _covariates = [("county", covariate) for covariate in county_cont_cols] + [
        ("patch", covariate) for covariate in patch_cont_cols
    ]
    _coefficient_index = {
        covariate_key: index + 1 for index, covariate_key in enumerate(_covariates)
    }

    _transform_rows = _saved_model.filter(
        pl.col("record_type") == "continuous_transform"
    )
    _transform_by_key = {
        (row["covariate_scope"], row["covariate"]): row
        for row in _transform_rows.iter_rows(named=True)
    }
    if _transform_rows.height != len(_covariates) or set(_transform_by_key) != set(
        _covariates
    ):
        raise ValueError(
            "Saved model must contain exactly one transform for every "
            "continuous covariate."
        )

    _county_raw = (
        merged_df.select(["group_id"] + county_cont_cols)
        .unique()
        .sort("group_id")
        .select(county_cont_cols)
        .to_numpy()
        .astype(np.float32)
    )
    _patch_raw = merged_df.select(patch_cont_cols).to_numpy().astype(np.float32)

    def _apply_saved_transforms(raw, scope, columns):
        transformed = np.empty_like(raw, dtype=np.float32)
        for column_index, column in enumerate(columns):
            transform = _transform_by_key[(scope, column)]
            transformed[:, column_index] = (
                raw[:, column_index] - np.float32(transform["center"])
            ) / np.float32(transform["scale"])
        return transformed

    _saved_X_county = _apply_saved_transforms(_county_raw, "county", county_cont_cols)
    _saved_X_patch = _apply_saved_transforms(_patch_raw, "patch", patch_cont_cols)
    np.testing.assert_allclose(
        _saved_X_county,
        np.asarray(X_county_cont),
        rtol=0.0,
        atol=2e-6,
    )
    np.testing.assert_allclose(
        _saved_X_patch,
        np.asarray(X_patch_cont),
        rtol=0.0,
        atol=2e-6,
    )

    _weight_rows = _saved_model.filter(pl.col("record_type") == "weight")
    _orders = sorted(int(order) for order in _weight_rows["interaction_order"].unique())
    _saved_params = {
        "bias": jnp.array(_bias_rows["coefficient"][0], dtype=jnp.float32),
        "weights": {},
    }
    _saved_feature_ids = {}
    for _order in _orders:
        _order_rows = _weight_rows.filter(pl.col("interaction_order") == _order)
        _feature_count = int(_order_rows["feature_id"].max()) + 1
        _weight_matrix = np.full(
            (_feature_count, 1 + len(_covariates)), np.nan, dtype=np.float32
        )
        _seen_coefficients = set()
        _feature_records = {}

        for _row in _order_rows.iter_rows(named=True):
            _feature_id = int(_row["feature_id"])
            if _row["covariate"] is None:
                _column_index = 0
            else:
                _column_index = _coefficient_index[
                    (_row["covariate_scope"], _row["covariate"])
                ]
            _coefficient_key = (_feature_id, _column_index)
            if _coefficient_key in _seen_coefficients:
                raise ValueError(
                    f"Duplicate saved coefficient for order {_order}, "
                    f"feature {_feature_id}, column {_column_index}."
                )
            _seen_coefficients.add(_coefficient_key)
            _weight_matrix[_feature_id, _column_index] = _row["coefficient"]

            _metadata = (
                _row["feature_name"],
                tuple(_row["categorical_columns"]),
                tuple(_row["categorical_values"]),
            )
            if _feature_id in _feature_records:
                if _feature_records[_feature_id] != _metadata:
                    raise ValueError(
                        f"Inconsistent categorical metadata for order {_order}, "
                        f"feature {_feature_id}."
                    )
            else:
                _feature_records[_feature_id] = _metadata

        if not np.isfinite(_weight_matrix).all():
            raise ValueError(
                f"Saved order-{_order} weight matrix is incomplete or non-finite."
            )
        _saved_params["weights"][_order] = jnp.array(_weight_matrix, dtype=jnp.float32)

        _combo_maps = {}
        for _feature_id, (_, _columns, _values) in _feature_records.items():
            _combo_maps.setdefault(_columns, {})[_values] = _feature_id
        _order_id_columns = []
        for _columns, _value_map in sorted(
            _combo_maps.items(), key=lambda item: min(item[1].values())
        ):
            _integer_ids = np.array(
                [
                    _value_map[tuple(str(value) for value in row)]
                    for row in merged_df.select(list(_columns)).iter_rows()
                ],
                dtype=np.int32,
            )
            _order_id_columns.append(_integer_ids)
        _saved_feature_ids[_order] = jnp.array(
            np.column_stack(_order_id_columns), dtype=jnp.int32
        )

    _in_memory_prediction = np.asarray(
        predicted_h2a_county_year(
            trained_params,
            feature_ids,
            X_county_cont,
            X_patch_cont,
            patch_exposure,
            group_ids,
            num_groups,
        )
    )
    _saved_model_prediction = np.asarray(
        predicted_h2a_county_year(
            _saved_params,
            _saved_feature_ids,
            jnp.array(_saved_X_county, dtype=jnp.float32),
            jnp.array(_saved_X_patch, dtype=jnp.float32),
            patch_exposure,
            group_ids,
            num_groups,
        )
    )
    np.testing.assert_allclose(
        _saved_model_prediction,
        _in_memory_prediction,
        rtol=2e-6,
        atol=2e-5,
    )
    print(
        "Validated saved preprocessing, categorical mappings, and coefficients; "
        "maximum prediction difference: "
        f"{np.max(np.abs(_saved_model_prediction - _in_memory_prediction)):.3g}"
    )
    return


if __name__ == "__main__":
    app.run()
