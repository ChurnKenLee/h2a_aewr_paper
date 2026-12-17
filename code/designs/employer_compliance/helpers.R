# Shared helpers for code/designs/employer_compliance
# Preserves canonical string geography, exact CV3J jackknife inference,
# and fail-closed validation/publication conventions.

here::i_am("code/paths.R")
source(here::here("code", "paths.R"))
source(path_code("c00_shared", "geography.R"))

suppressPackageStartupMessages({
  library(arrow)
  library(data.table)
  library(dplyr)
  library(fixest)
  library(readr)
  library(tibble)
})

setDTthreads(2L)
setFixest_nthreads(1L)
setFixest_notes(FALSE)
setFixest_ssc(ssc(K.adj = TRUE, K.fixef = "nonnested", G.adj = TRUE))

EC_DIR <- path_code("designs", "employer_compliance")
EC_BIG_SIX <- c("45-2041", "45-2091", "45-2092", "45-2093", "45-2099", "53-7064")
EC_NO_FLS <- c("02", "11", "15", "66", "72", "78")

ec_work_dir <- function() {
  out <- Sys.getenv("EMPLOYER_COMPLIANCE_WORK")
  if (!nzchar(out)) stop("Run scripts/run_employer_compliance.sh or set EMPLOYER_COMPLIANCE_WORK to external scratch")
  dir.create(out, recursive = TRUE, showWarnings = FALSE)
  out <- normalizePath(out)
  if (startsWith(paste0(out, "/"), paste0(normalizePath(path_root()), "/"))) {
    stop("EMPLOYER_COMPLIANCE_WORK must be outside the repository")
  }
  out
}

ec_keys <- function(d, keys) {
  tb <- as_tibble(d)
  stopifnot(nrow(tb) > 0L, !anyDuplicated(tb[keys]), !anyNA(tb[keys]))
}

ec_write <- function(x, out, name) {
  readr::write_csv(as_tibble(x), file.path(out, name))
}

ec_sha256 <- function(path) {
  digest::digest(file = path, algo = "sha256")
}

# Exact delete-one-cluster jackknife (CV3J) with t(G-1) critical values
ec_jk_fit <- function(df, formula_str, term, spec_id, weight_col = NULL, cluster_col = "state_fips") {
  f <- as.formula(formula_str)
  vars <- unique(c(all.vars(f), weight_col, cluster_col))
  d <- as.data.frame(df)
  for (v in vars) {
    d <- d[!is.na(d[[v]]) & if (is.numeric(d[[v]])) is.finite(d[[v]]) else nzchar(as.character(d[[v]])), , drop = FALSE]
  }
  if (!is.null(weight_col)) d <- d[d[[weight_col]] > 0, , drop = FALSE]
  wt_lbl <- if (is.null(weight_col)) "equal" else weight_col
  fail_row <- function(reason) {
    tibble(
      spec_id = spec_id, weights = wt_lbl, formula = formula_str, term = term,
      status = reason, n = as.integer(nrow(d)), states = as.integer(length(unique(d[[cluster_col]]))),
      estimate = NA_real_, se_cv3j = NA_real_, ci_low = NA_real_, ci_high = NA_real_,
      p_cv3j = NA_real_, se_crv1 = NA_real_, p_crv1 = NA_real_,
      loo_min = NA_real_, loo_max = NA_real_
    )
  }
  if (nrow(d) < 5L || length(unique(d[[cluster_col]])) < 4L) return(fail_row("insufficient_support"))
  wf <- if (is.null(weight_col)) NULL else as.formula(paste0("~", weight_col))
  vc <- as.formula(paste0("~", cluster_col))
  fit_once <- function(dd) tryCatch(feols(f, dd, weights = wf, vcov = vc), error = function(e) NULL)
  m <- fit_once(d)
  if (is.null(m) || !term %in% names(coef(m)) || !is.finite(coef(m)[term])) return(fail_row("fit_failed"))
  used <- d[obs(m), , drop = FALSE]
  cl <- sort(unique(used[[cluster_col]]))
  G <- length(cl)
  if (G < 4L) return(fail_row("few_clusters"))
  bs <- vapply(cl, function(g) {
    mm <- fit_once(used[used[[cluster_col]] != g, , drop = FALSE])
    if (is.null(mm) || !term %in% names(coef(mm))) NA_real_ else unname(coef(mm)[term])
  }, numeric(1))
  b <- unname(coef(m)[term])
  se_c <- unname(se(m)[term])
  p_c <- if (is.finite(se_c) && se_c > 0) 2 * pt(-abs(b / se_c), df = G - 1L) else NA_real_
  ok <- all(is.finite(bs))
  se_jk <- if (ok) sqrt((G - 1) / G * sum((bs - mean(bs))^2)) else NA_real_
  lo_jk <- if (ok) b - qt(0.975, df = G - 1L) * se_jk else NA_real_
  hi_jk <- if (ok) b + qt(0.975, df = G - 1L) * se_jk else NA_real_
  p_jk <- if (ok && se_jk > 0) 2 * pt(-abs(b / se_jk), df = G - 1L) else NA_real_
  tibble(
    spec_id = spec_id, weights = wt_lbl, formula = formula_str, term = term,
    status = if (ok) "estimated" else "jackknife_partial_failure",
    n = as.integer(nobs(m)), states = as.integer(G),
    estimate = b, se_cv3j = se_jk, ci_low = lo_jk, ci_high = hi_jk,
    p_cv3j = p_jk, se_crv1 = se_c, p_crv1 = p_c,
    loo_min = if (any(is.finite(bs))) min(bs, na.rm = TRUE) else NA_real_,
    loo_max = if (any(is.finite(bs))) max(bs, na.rm = TRUE) else NA_real_
  )
}

fmt_n <- function(x, d = 3L) if (is.finite(x)) sprintf(paste0("%.", d, "f"), x) else "---"
fmt_p <- function(x, d = 1L) if (is.finite(x)) sprintf(paste0("%.", d, "f\\%%"), 100 * x) else "---"
fmt_i <- function(x) if (is.finite(x)) formatC(as.integer(round(x)), format = "d", big.mark = ",") else "---"
stars <- function(p) if (!is.finite(p)) "" else if (p < 0.01) "***" else if (p < 0.05) "**" else if (p < 0.10) "*" else ""

md_table <- function(d) {
  d <- as.data.frame(d)
  if (!nrow(d)) return("None.")
  for (name in names(d)) {
    if (is.numeric(d[[name]])) d[[name]] <- ifelse(is.na(d[[name]]), "---", formatC(d[[name]], digits = 5, format = "fg"))
    d[[name]] <- gsub("|", "\\|", ifelse(is.na(d[[name]]), "---", as.character(d[[name]])), fixed = TRUE)
  }
  paste(
    c(
      paste0("| ", paste(names(d), collapse = " | "), " |"),
      paste0("| ", paste(rep("---", ncol(d)), collapse = " | "), " |"),
      apply(d, 1, function(x) paste0("| ", paste(x, collapse = " | "), " |"))
    ),
    collapse = "\n"
  )
}
