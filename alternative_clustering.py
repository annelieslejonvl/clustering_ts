"""Alternative clustering algorithms for short municipal time series.

Implements four dependency-light alternatives to the original DTW/grid-search stack:

1. model-based clustering on behavioural descriptors;
2. growth/trajectory-coefficient clustering using crisis-aware basis functions;
3. sparse PCA/factor-score clustering to reduce correlated variables before clustering;
4. fuzzy c-means for soft municipal profiles.

The script writes:
  data/cluster_labels/alternative_cluster_profiles.csv
  data/cluster_labels/alternative_cluster_summary.csv
  data/cluster_labels/alternative_factor_loadings.csv

It intentionally depends only on numpy/pandas plus the existing self-contained baseline
modules, because sklearn is not required by the newer baseline path in this project.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

_DIR = os.path.dirname(os.path.abspath(__file__))


def _load(mod: str, fname: str):
    spec = importlib.util.spec_from_file_location(mod, os.path.join(_DIR, fname))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


b = _load("b", "baseline_traditional.py")
bh = _load("bh", "behavioral_clustering.py")


def _logsumexp(A: np.ndarray, axis: int = 1) -> np.ndarray:
    m = A.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(A - m).sum(axis=axis, keepdims=True)))[:, 0]


def _clean_scale(M: np.ndarray) -> np.ndarray:
    M = np.asarray(M, float)
    M[~np.isfinite(M)] = np.nan
    if np.isnan(M).any():
        med = np.nanmedian(M, axis=0)
        inds = np.where(np.isnan(M))
        M[inds] = np.take(med, inds[1])
    return b._robust_scale(b._winsorize(M))


def _sizes(labels: np.ndarray, k: int) -> list[int]:
    return np.bincount(labels.astype(int), minlength=k).astype(int).tolist()


def _entropy(resp: np.ndarray) -> float:
    return float(-(resp * np.log(resp + 1e-12)).sum())


def _stability(M: np.ndarray, fit_fn, n_boot: int, frac: float, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    ref = fit_fn(M, seed)
    n = M.shape[0]
    vals = []
    for it in range(n_boot):
        idx = rng.choice(n, size=int(frac * n), replace=False)
        lab = fit_fn(M[idx], seed + it + 1)
        vals.append(b.adjusted_rand_index(ref[idx], lab))
    return float(np.mean(vals)), float(np.std(vals))


def _feature_family_matrix(X: np.ndarray) -> tuple[np.ndarray, list[str]]:
    fam = bh.feature_families(X)
    blocks, names = [], []
    for fam_name, M in fam.items():
        blocks.append(bh.scaled(M))
        names.extend(f"{fam_name}_c{j}" for j in range(M.shape[1]))
    return np.column_stack(blocks), names


def _trajectory_coefficients(X: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """OLS coefficients on a compact crisis-aware trajectory basis per channel."""
    _, T, F = X.shape
    years = np.arange(b.BASE_YEAR, b.BASE_YEAR + T)
    trend = (years - years.mean()) / max(1, years.ptp())
    basis = np.column_stack([
        np.ones(T),
        trend,
        (years == 2015).astype(float),
        ((years >= 2020) & (years <= 2021)).astype(float),
        (years > 2021).astype(float),
    ])
    basis_names = ["intercept", "trend", "shock2015", "shock2020_21", "post2021"]
    pinv = np.linalg.pinv(basis)
    coefs = np.zeros((X.shape[0], F, basis.shape[1]))
    for i in range(X.shape[0]):
        coefs[i] = (pinv @ X[i]).T
    names = [f"{bn}_c{j}" for j in range(F) for bn in basis_names]
    return _clean_scale(coefs.reshape(X.shape[0], -1)), names


@dataclass
class GMMResult:
    labels: np.ndarray
    resp: np.ndarray
    bic: float
    icl: float
    loglik: float
    k: int
    covariance: str


def _initial_labels(M: np.ndarray, k: int, seed: int) -> np.ndarray:
    return b.kmeans(M, k, n_init=5, seed=seed)


def _log_gaussian_diag(M: np.ndarray, means: np.ndarray, vars_: np.ndarray) -> np.ndarray:
    vars_ = np.maximum(vars_, 1e-8)
    out = []
    for j in range(means.shape[0]):
        diff = M - means[j]
        out.append(-0.5 * (np.log(2 * np.pi * vars_[j]).sum() + (diff * diff / vars_[j]).sum(axis=1)))
    return np.column_stack(out)


def _log_gaussian_full(M: np.ndarray, means: np.ndarray, covs: np.ndarray) -> np.ndarray:
    out = []
    for j in range(means.shape[0]):
        cov = covs[j]
        try:
            L = np.linalg.cholesky(cov)
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(cov + 1e-4 * np.eye(M.shape[1]))
        diff = M - means[j]
        sol = np.linalg.solve(L, diff.T).T
        out.append(-0.5 * (M.shape[1] * np.log(2 * np.pi) + 2 * np.log(np.diag(L)).sum() + (sol * sol).sum(1)))
    return np.column_stack(out)


def _fit_gmm(M: np.ndarray, k: int, covariance: str, seed: int, n_init: int = 5,
             max_iter: int = 200, reg: float = 1e-5) -> GMMResult:
    n, d = M.shape
    best = None
    for restart in range(n_init):
        labels = _initial_labels(M, k, seed * 100 + restart)
        means = np.array([M[labels == j].mean(0) if np.any(labels == j) else M.mean(0) for j in range(k)])
        weights = np.bincount(labels, minlength=k).astype(float) + 1e-3
        weights /= weights.sum()
        if covariance == "diag":
            covs = np.array([
                M[labels == j].var(0) + reg if np.any(labels == j) else M.var(0) + reg
                for j in range(k)
            ])
        else:
            base = np.cov(M.T) + reg * np.eye(d)
            if covariance == "tied":
                covs = np.array([base])
            else:
                covs = np.array([
                    np.cov(M[labels == j].T) + reg * np.eye(d) if (labels == j).sum() > d else base.copy()
                    for j in range(k)
                ])

        prev_ll = -np.inf
        for _ in range(max_iter):
            if covariance == "diag":
                logp = _log_gaussian_diag(M, means, covs)
            elif covariance == "tied":
                logp = _log_gaussian_full(M, means, np.repeat(covs, k, axis=0))
            else:
                logp = _log_gaussian_full(M, means, covs)
            logp = logp + np.log(weights + 1e-12)
            log_norm = _logsumexp(logp)
            ll = float(log_norm.sum())
            resp = np.exp(logp - log_norm[:, None])
            Nk = resp.sum(0) + 1e-9
            weights = Nk / n
            means = (resp.T @ M) / Nk[:, None]

            if covariance == "diag":
                covs = np.zeros((k, d))
                for j in range(k):
                    diff = M - means[j]
                    covs[j] = (resp[:, j, None] * diff * diff).sum(0) / Nk[j] + reg
            elif covariance == "tied":
                tied = np.zeros((d, d))
                for j in range(k):
                    diff = M - means[j]
                    tied += (resp[:, j, None] * diff).T @ diff
                covs = np.array([tied / n + reg * np.eye(d)])
            else:
                covs = np.zeros((k, d, d))
                for j in range(k):
                    diff = M - means[j]
                    covs[j] = (resp[:, j, None] * diff).T @ diff / Nk[j] + reg * np.eye(d)
            if abs(ll - prev_ll) < 1e-6 * (abs(prev_ll) + 1.0):
                break
            prev_ll = ll

        labels = resp.argmax(1)
        cov_params = {
            "diag": k * d,
            "tied": d * (d + 1) / 2,
            "full": k * d * (d + 1) / 2,
        }[covariance]
        n_params = int((k - 1) + k * d + cov_params)
        bic = n_params * np.log(n) - 2 * ll
        icl = bic + 2 * _entropy(resp)
        cand = GMMResult(labels=labels, resp=resp, bic=float(bic), icl=float(icl),
                         loglik=float(ll), k=k, covariance=covariance)
        if best is None or cand.icl < best.icl:
            best = cand
    return best


def choose_gmm(M: np.ndarray, k_min: int, k_max: int, seed: int,
               covariance_types: tuple[str, ...]) -> GMMResult:
    n = M.shape[0]
    min_size = max(3, int(0.03 * n))
    candidates = []
    for cov in covariance_types:
        if cov == "full" and M.shape[1] > 20:
            continue
        for k in range(k_min, k_max + 1):
            fit = _fit_gmm(M, k, cov, seed)
            if min(_sizes(fit.labels, k)) >= min_size:
                candidates.append(fit)
    if not candidates:
        for k in range(k_min, k_max + 1):
            candidates.append(_fit_gmm(M, k, "diag", seed))
    return min(candidates, key=lambda r: r.icl)


def fuzzy_c_means(M: np.ndarray, k: int, seed: int, m: float = 1.8,
                  max_iter: int = 300, tol: float = 1e-5) -> tuple[np.ndarray, np.ndarray, float]:
    rng = np.random.default_rng(seed)
    n = M.shape[0]
    U = rng.random((n, k))
    U /= U.sum(axis=1, keepdims=True)
    prev_obj = np.inf
    for _ in range(max_iter):
        Um = U ** m
        centers = (Um.T @ M) / (Um.sum(axis=0)[:, None] + 1e-12)
        dist = np.sqrt(((M[:, None, :] - centers[None, :, :]) ** 2).sum(2)) + 1e-12
        power = 2.0 / (m - 1.0)
        U = 1.0 / ((dist[:, :, None] / dist[:, None, :]) ** power).sum(axis=2)
        obj = float((U ** m * dist ** 2).sum())
        if abs(prev_obj - obj) < tol * (abs(prev_obj) + 1.0):
            break
        prev_obj = obj
    return U.argmax(1), U, obj


def choose_fuzzy(M: np.ndarray, k_min: int, k_max: int, seed: int, n_boot: int) -> tuple[int, np.ndarray, np.ndarray, float, float]:
    n = M.shape[0]
    min_size = max(3, int(0.03 * n))
    best = None
    for k in range(k_min, k_max + 1):
        labels, U, obj = fuzzy_c_means(M, k, seed)
        if min(_sizes(labels, k)) < min_size:
            continue
        sil = b.silhouette(M, labels)
        stab, _ = _stability(M, lambda X, s, kk=k: fuzzy_c_means(X, kk, s)[0], n_boot, 0.9, seed)
        score = stab + 0.25 * sil
        cand = (score, k, labels, U, sil, stab, obj)
        if best is None or cand[0] > best[0]:
            best = cand
    if best is None:
        k = k_min
        labels, U, obj = fuzzy_c_means(M, k, seed)
        best = (0.0, k, labels, U, b.silhouette(M, labels), 0.0, obj)
    _, k, labels, U, sil, stab, _ = best
    return k, labels, U, sil, stab


def sparse_factor_scores(M: np.ndarray, names: list[str], max_components: int = 6,
                         var_threshold: float = 0.85, top_frac: float = 0.18) -> tuple[np.ndarray, pd.DataFrame]:
    M = _clean_scale(M)
    _, S, Vt = np.linalg.svd(M, full_matrices=False)
    explained = (S ** 2) / np.maximum(1, M.shape[0] - 1)
    explained_ratio = explained / explained.sum()
    ncomp = int(np.searchsorted(np.cumsum(explained_ratio), var_threshold) + 1)
    ncomp = max(2, min(max_components, ncomp, Vt.shape[0]))
    sparse_loadings = np.zeros((ncomp, M.shape[1]))
    keep = max(3, min(12, int(np.ceil(top_frac * M.shape[1]))))
    rows = []
    for c in range(ncomp):
        idx = np.argsort(np.abs(Vt[c]))[::-1][:keep]
        sparse_loadings[c, idx] = Vt[c, idx]
        norm = np.linalg.norm(sparse_loadings[c])
        if norm > 0:
            sparse_loadings[c] /= norm
        for j in idx:
            rows.append({
                "component": c + 1,
                "feature": names[j],
                "loading": float(sparse_loadings[c, j]),
                "explained_ratio_original_pc": float(explained_ratio[c]),
            })
    return M @ sparse_loadings.T, pd.DataFrame(rows)


def _summary_row(feature_set: str, option: str, representation: str, model: str,
                 M: np.ndarray, labels: np.ndarray, k: int, extra: dict, seed: int,
                 n_boot: int, fit_fn=None) -> dict:
    if fit_fn is None:
        stab, stab_sd = np.nan, np.nan
    else:
        stab, stab_sd = _stability(M, fit_fn, n_boot, 0.9, seed)
    sizes = _sizes(labels, k)
    return {
        "feature_set": feature_set,
        "option": option,
        "representation": representation,
        "model": model,
        "k": k,
        "n_features": M.shape[1],
        "silhouette": b.silhouette(M, labels),
        "stability_ari": stab,
        "stability_sd": stab_sd,
        "min_cluster_size": min(sizes),
        "sizes": json.dumps(sizes),
        **extra,
    }


def run(k_min: int, k_max: int, seed: int, n_boot: int, out_dir: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    os.makedirs(out_dir, exist_ok=True)
    profiles = None
    summary_rows = []
    loading_frames = []

    for fs_name, filename in b.FEATURE_SETS.items():
        X = b.load_series(filename)
        n = X.shape[0]
        cols = {}

        # Option 1: model-based clustering on behavioural descriptors.
        desc, desc_names = _feature_family_matrix(X)
        gmm_desc = choose_gmm(desc, k_min, k_max, seed, ("diag", "tied"))
        cols[f"{fs_name}__opt1_descriptor_gmm"] = gmm_desc.labels
        cols[f"{fs_name}__opt1_descriptor_gmm_uncertainty"] = 1.0 - gmm_desc.resp.max(axis=1)
        summary_rows.append(_summary_row(
            fs_name, "1", "behavioural_descriptors", f"GMM-{gmm_desc.covariance}",
            desc, gmm_desc.labels, gmm_desc.k,
            {"bic": gmm_desc.bic, "icl": gmm_desc.icl, "mean_uncertainty": float((1.0 - gmm_desc.resp.max(1)).mean())},
            seed, n_boot,
            fit_fn=lambda M, s, cov=gmm_desc.covariance, kk=gmm_desc.k: _fit_gmm(M, kk, cov, s).labels,
        ))

        # Option 2: model-based clustering on crisis-aware trajectory coefficients.
        traj, _ = _trajectory_coefficients(X)
        gmm_traj = choose_gmm(traj, k_min, k_max, seed, ("diag", "tied"))
        cols[f"{fs_name}__opt2_trajectory_gmm"] = gmm_traj.labels
        cols[f"{fs_name}__opt2_trajectory_gmm_uncertainty"] = 1.0 - gmm_traj.resp.max(axis=1)
        summary_rows.append(_summary_row(
            fs_name, "2", "trajectory_coefficients", f"GMM-{gmm_traj.covariance}",
            traj, gmm_traj.labels, gmm_traj.k,
            {"bic": gmm_traj.bic, "icl": gmm_traj.icl, "mean_uncertainty": float((1.0 - gmm_traj.resp.max(1)).mean())},
            seed, n_boot,
            fit_fn=lambda M, s, cov=gmm_traj.covariance, kk=gmm_traj.k: _fit_gmm(M, kk, cov, s).labels,
        ))

        # Option 3: sparse factor scores, then model-based clustering.
        factors, loadings = sparse_factor_scores(desc, desc_names)
        loadings.insert(0, "feature_set", fs_name)
        loading_frames.append(loadings)
        gmm_fac = choose_gmm(factors, k_min, k_max, seed, ("diag", "tied", "full"))
        cols[f"{fs_name}__opt3_sparse_factor_gmm"] = gmm_fac.labels
        cols[f"{fs_name}__opt3_sparse_factor_gmm_uncertainty"] = 1.0 - gmm_fac.resp.max(axis=1)
        summary_rows.append(_summary_row(
            fs_name, "3", "sparse_factor_scores", f"GMM-{gmm_fac.covariance}",
            factors, gmm_fac.labels, gmm_fac.k,
            {"bic": gmm_fac.bic, "icl": gmm_fac.icl, "mean_uncertainty": float((1.0 - gmm_fac.resp.max(1)).mean())},
            seed, n_boot,
            fit_fn=lambda M, s, cov=gmm_fac.covariance, kk=gmm_fac.k: _fit_gmm(M, kk, cov, s).labels,
        ))

        # Option 4: fuzzy c-means on behavioural descriptors.
        fk, flabels, membership, fsil, fstab = choose_fuzzy(desc, k_min, k_max, seed, n_boot)
        cols[f"{fs_name}__opt4_fuzzy_cmeans"] = flabels
        cols[f"{fs_name}__opt4_fuzzy_cmeans_uncertainty"] = 1.0 - membership.max(axis=1)
        summary_rows.append(_summary_row(
            fs_name, "4", "behavioural_descriptors", "fuzzy_cmeans",
            desc, flabels, fk,
            {"bic": np.nan, "icl": np.nan, "mean_uncertainty": float((1.0 - membership.max(1)).mean())},
            seed, n_boot,
            fit_fn=lambda M, s, kk=fk: fuzzy_c_means(M, kk, s)[0],
        ))

        df = pd.DataFrame(cols)
        profiles = df if profiles is None else pd.concat([profiles, df], axis=1)
        if profiles.shape[0] != n:
            raise RuntimeError("Feature-set matrices do not have matching municipality counts.")

    profiles.insert(0, "muni_index", np.arange(len(profiles)))
    summary = pd.DataFrame(summary_rows)
    loadings = pd.concat(loading_frames, ignore_index=True)

    profiles.to_csv(os.path.join(out_dir, "alternative_cluster_profiles.csv"), index=False)
    summary.to_csv(os.path.join(out_dir, "alternative_cluster_summary.csv"), index=False)
    loadings.to_csv(os.path.join(out_dir, "alternative_factor_loadings.csv"), index=False)
    return profiles, summary


def main():
    parser = argparse.ArgumentParser(description="Run alternative clustering algorithms for municipal time series.")
    parser.add_argument("--k-min", type=int, default=3)
    parser.add_argument("--k-max", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-boot", type=int, default=10, help="Subsample runs for stability estimates.")
    parser.add_argument("--out-dir", default=os.path.join(_DIR, "data", "cluster_labels"))
    args = parser.parse_args()

    profiles, summary = run(args.k_min, args.k_max, args.seed, args.n_boot, args.out_dir)
    print(f"Wrote {len(profiles)} municipality rows to {args.out_dir}")
    with pd.option_context("display.width", 180, "display.max_columns", 20):
        print(summary[[
            "feature_set", "option", "representation", "model", "k",
            "silhouette", "stability_ari", "min_cluster_size", "mean_uncertainty", "sizes",
        ]].to_string(index=False))


if __name__ == "__main__":
    main()
