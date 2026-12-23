#!/usr/bin/env python3
"""
Full reproducible, leak-free experimental pipeline for GTRO-Cal across
10 public healthcare imbalanced classification datasets.

Outputs saved under /content/gtro_cal_paper/results/ and figures/.
"""

from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml, load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import ADASYN, BorderlineSMOTE, SMOTE
from imblearn.under_sampling import RandomUnderSampler
from lightgbm import LGBMClassifier

ROOT = Path("/content/gtro_cal_paper")
sys.path.insert(0, str(ROOT / "src"))
from gtro_cal import GTROOversampler, find_best_f1_threshold, prior_shift_recalibrate

RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
SEED = 42
N_SPLITS = 5
N_REPEATS = 2  # 10 folds per dataset = 100 folds per method per classifier


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Standard equal-width 10-bin Expected Calibration Error (ECE)."""
    y_t = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(probs, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_t)
    for i in range(n_bins):
        if i < n_bins - 1:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        cnt = np.sum(mask)
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y_t[mask])) - float(np.mean(p[mask])))
    return float(ece)


def g_mean_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return float(np.sqrt(sens * spec))


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(probs, dtype=float), 1e-7, 1.0 - 1e-7)
    return {
        "pr_auc": float(average_precision_score(y_true, p)),
        "roc_auc": float(roc_auc_score(y_true, p)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "gmean": g_mean_score(y_true, y_pred),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "brier": float(brier_score_loss(y_true, p)),
        "ece": expected_calibration_error(y_true, p, n_bins=10),
    }


def make_binary_minority_positive(y_series) -> tuple[np.ndarray, str]:
    y_clean = pd.Series(y_series).astype(str).to_numpy()
    vals, cnts = np.unique(y_clean, return_counts=True)
    if len(vals) != 2:
        raise ValueError(f"Expected binary target, got {vals}")
    min_label = vals[int(np.argmin(cnts))]
    y_bin = (y_clean == min_label).astype(int)
    return y_bin, str(min_label)


def load_healthcare_datasets() -> dict[str, tuple[pd.DataFrame, np.ndarray, dict]]:
    specs = [
        ("BreastCancer", None, None, "Oncology"),
        ("PimaDiabetes", "diabetes", 1, "Endocrinology"),
        ("ILPD", "ilpd", 1, "Hepatology"),
        ("Haberman", "haberman", 1, "Oncology"),
        ("Parkinsons", "parkinsons", 1, "Neurology"),
        ("BloodTransfusion", "blood-transfusion-service-center", 1, "Hematology"),
        ("Hepatitis", "hepatitis", 1, "Hepatology"),
        ("ThoracicSurgery", "thoracic-surgery", 1, "Surgery"),
        ("SickThyroid", "sick", 1, "Endocrinology"),
        ("Mammography", "mammography", 1, "Radiology"),
    ]
    out = {}
    for label, om_name, ver, domain in specs:
        if om_name is None:
            ds = load_breast_cancer(as_frame=True)
            X = ds.data.copy()
            y, min_lbl = make_binary_minority_positive(ds.target)
        else:
            ds = fetch_openml(name=om_name, version=ver, as_frame=True, parser="auto")
            X = ds.data.copy()
            # Drop completely empty columns if any (e.g. TBG in sick thyroid)
            all_nan = [c for c in X.columns if X[c].isna().all()]
            if all_nan:
                X = X.drop(columns=all_nan)
            y_raw = ds.target
            keep = ~y_raw.isna()
            X = X.loc[keep].reset_index(drop=True)
            y_raw = y_raw.loc[keep].reset_index(drop=True)
            y, min_lbl = make_binary_minority_positive(y_raw)

        n_min = int(np.sum(y == 1))
        n_maj = int(np.sum(y == 0))
        ir = n_maj / max(n_min, 1)
        n_miss = int(X.isna().sum().sum())
        n_cat = int(sum(str(dt) in ("category", "object", "bool") for dt in X.dtypes))
        meta = {
            "dataset": label,
            "domain": domain,
            "n_samples": len(y),
            "n_features_raw": X.shape[1],
            "n_categorical": n_cat,
            "n_missing": n_miss,
            "n_minority": n_min,
            "n_majority": n_maj,
            "prevalence_pct": round(100.0 * n_min / len(y), 2),
            "imbalance_ratio": round(ir, 2),
            "minority_label": min_lbl,
        }
        out[label] = (X, y, meta)
        print(f"Loaded {label:16s} | N={len(y):5d} | p={X.shape[1]:2d} | min={n_min:3d} | IR={ir:5.2f} | miss={n_miss}")
    return out


def build_preprocessor(X_df: pd.DataFrame) -> ColumnTransformer:
    num_cols = [c for c in X_df.columns if pd.api.types.is_numeric_dtype(X_df[c])]
    cat_cols = [c for c in X_df.columns if c not in num_cols]
    transformers = []
    if num_cols:
        transformers.append(
            (
                "num",
                Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
                num_cols,
            )
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def make_classifier(clf_name: str, y_tr: np.ndarray, cost_sensitive: bool = False, seed: int = SEED):
    n_pos = max(1, int(np.sum(y_tr == 1)))
    n_neg = max(1, int(np.sum(y_tr == 0)))
    if clf_name == "LightGBM":
        spw = (n_neg / n_pos) if cost_sensitive else 1.0
        return LGBMClassifier(
            n_estimators=100,
            learning_rate=0.07,
            num_leaves=15,
            subsample_for_bin=50000,
            colsample_bytree=0.9,
            subsample=0.9,
            scale_pos_weight=spw,
            random_state=seed,
            n_jobs=2,
            verbose=-1,
        )
    elif clf_name == "RF":
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced" if cost_sensitive else None,
            random_state=seed,
            n_jobs=2,
        )
    elif clf_name == "LR":
        return LogisticRegression(
            C=1.0,
            max_iter=500,
            class_weight="balanced" if cost_sensitive else None,
            random_state=seed,
        )
    raise ValueError(clf_name)


def safe_resample(method: str, X_tr: np.ndarray, y_tr: np.ndarray, seed: int):
    n_min = int(np.sum(y_tr == 1))
    k = max(1, min(5, n_min - 1))
    if method == "RUS":
        return RandomUnderSampler(random_state=seed).fit_resample(X_tr, y_tr)
    if method in ("SMOTE", "SMOTE-Cal"):
        return SMOTE(k_neighbors=k, random_state=seed).fit_resample(X_tr, y_tr)
    if method == "BorderlineSMOTE":
        return BorderlineSMOTE(k_neighbors=k, m_neighbors=min(10, len(X_tr) - 1), random_state=seed).fit_resample(X_tr, y_tr)
    if method == "ADASYN":
        try:
            return ADASYN(n_neighbors=k, random_state=seed).fit_resample(X_tr, y_tr)
        except ValueError:
            return SMOTE(k_neighbors=k, random_state=seed).fit_resample(X_tr, y_tr)
    if method == "SMOTE-ENN":
        return SMOTEENN(smote=SMOTE(k_neighbors=k, random_state=seed), random_state=seed).fit_resample(X_tr, y_tr)
    if method == "SMOTE-Tomek":
        return SMOTETomek(smote=SMOTE(k_neighbors=k, random_state=seed), random_state=seed).fit_resample(X_tr, y_tr)
    if method == "GTRO-Cal":
        return GTROOversampler(rho=0.5, delta=0.15, noise_thresh=0.10, random_state=seed).fit_resample(X_tr, y_tr)
    raise ValueError(method)


def fit_predict_method(
    method: str,
    clf_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    seed: int,
    tune_thr_for_gtro: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    t0 = time.perf_counter()
    pi_true = float(np.mean(y_tr == 1))

    if method == "No-Resamp":
        clf = make_classifier(clf_name, y_tr, cost_sensitive=False, seed=seed)
        clf.fit(X_tr, y_tr)
        p_te = clf.predict_proba(X_te)[:, 1]
        y_pred = (p_te >= 0.5).astype(int)
        return p_te, y_pred, time.perf_counter() - t0

    if method == "Cost-Sens":
        clf = make_classifier(clf_name, y_tr, cost_sensitive=True, seed=seed)
        clf.fit(X_tr, y_tr)
        p_te = clf.predict_proba(X_te)[:, 1]
        y_pred = (p_te >= 0.5).astype(int)
        return p_te, y_pred, time.perf_counter() - t0

    if method == "SMOTE-Cal":
        Xr, yr = safe_resample("SMOTE", X_tr, y_tr, seed)
        pi_res = float(np.mean(yr == 1))
        clf = make_classifier(clf_name, yr, cost_sensitive=False, seed=seed)
        clf.fit(Xr, yr)
        p_te = prior_shift_recalibrate(clf.predict_proba(X_te)[:, 1], pi_true, pi_res)
        # Internal 3-fold OOF threshold on calibrated probs (fair comparison!)
        oof = np.zeros(len(y_tr), dtype=float)
        skf_i = StratifiedKFold(n_splits=min(3, max(2, int(np.sum(y_tr == 1)))), shuffle=True, random_state=seed)
        for fi, (ti, vi) in enumerate(skf_i.split(X_tr, y_tr)):
            Xrf, yrf = safe_resample("SMOTE", X_tr[ti], y_tr[ti], seed + fi + 1)
            cf = make_classifier(clf_name, yrf, cost_sensitive=False, seed=seed + fi + 1)
            cf.fit(Xrf, yrf)
            oof[vi] = prior_shift_recalibrate(
                cf.predict_proba(X_tr[vi])[:, 1], float(np.mean(y_tr[ti] == 1)), float(np.mean(yrf == 1))
            )
        thr = find_best_f1_threshold(y_tr, oof)
        return p_te, (p_te >= thr).astype(int), time.perf_counter() - t0

    if method == "GTRO-Cal":
        Xr, yr = safe_resample("GTRO-Cal", X_tr, y_tr, seed)
        pi_res = float(np.mean(yr == 1))
        clf = make_classifier(clf_name, yr, cost_sensitive=False, seed=seed)
        clf.fit(Xr, yr)
        p_te = prior_shift_recalibrate(clf.predict_proba(X_te)[:, 1], pi_true, pi_res)
        if tune_thr_for_gtro:
            oof = np.zeros(len(y_tr), dtype=float)
            skf_i = StratifiedKFold(n_splits=min(3, max(2, int(np.sum(y_tr == 1)))), shuffle=True, random_state=seed)
            for fi, (ti, vi) in enumerate(skf_i.split(X_tr, y_tr)):
                Xrf, yrf = safe_resample("GTRO-Cal", X_tr[ti], y_tr[ti], seed + fi + 1)
                cf = make_classifier(clf_name, yrf, cost_sensitive=False, seed=seed + fi + 1)
                cf.fit(Xrf, yrf)
                oof[vi] = prior_shift_recalibrate(
                    cf.predict_proba(X_tr[vi])[:, 1], float(np.mean(y_tr[ti] == 1)), float(np.mean(yrf == 1))
                )
            thr = find_best_f1_threshold(y_tr, oof)
        else:
            thr = 0.5
        return p_te, (p_te >= thr).astype(int), time.perf_counter() - t0

    # Standard resampling baselines
    Xr, yr = safe_resample(method, X_tr, y_tr, seed)
    clf = make_classifier(clf_name, yr, cost_sensitive=False, seed=seed)
    clf.fit(Xr, yr)
    p_te = clf.predict_proba(X_te)[:, 1]
    y_pred = (p_te >= 0.5).astype(int)
    return p_te, y_pred, time.perf_counter() - t0


def run_ablation(datasets: dict, clf_name: str = "LightGBM") -> pd.DataFrame:
    variants = {
        "Full GTRO-Cal": dict(use_rknn=True, use_frontier_kernel=True, use_trust_region=True, preserve_binary=True, use_cal=True, tune_thr=True, rho=0.5),
        "w/o rKNN Support": dict(use_rknn=False, use_frontier_kernel=True, use_trust_region=True, preserve_binary=True, use_cal=True, tune_thr=True, rho=0.5),
        "w/o Frontier Kernel": dict(use_rknn=True, use_frontier_kernel=False, use_trust_region=True, preserve_binary=True, use_cal=True, tune_thr=True, rho=0.5),
        "w/o Trust-Region": dict(use_rknn=True, use_frontier_kernel=True, use_trust_region=False, preserve_binary=True, use_cal=True, tune_thr=True, rho=0.5),
        "w/o Binary Proj.": dict(use_rknn=True, use_frontier_kernel=True, use_trust_region=True, preserve_binary=False, use_cal=True, tune_thr=True, rho=0.5),
        "w/o Prior-Shift Cal.": dict(use_rknn=True, use_frontier_kernel=True, use_trust_region=True, preserve_binary=True, use_cal=False, tune_thr=False, rho=0.5),
        "w/o OOF Threshold": dict(use_rknn=True, use_frontier_kernel=True, use_trust_region=True, preserve_binary=True, use_cal=True, tune_thr=False, rho=0.5),
    }
    rows = []
    for ds_name, (X_df, y, _) in datasets.items():
        rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
        pre_splits = []
        for tr_i, te_i in rskf.split(X_df, y):
            prep = build_preprocessor(X_df)
            Xtr = prep.fit_transform(X_df.iloc[tr_i])
            Xte = prep.transform(X_df.iloc[te_i])
            pre_splits.append((Xtr, y[tr_i], Xte, y[te_i]))

        for vname, cfg in variants.items():
            for fold_id, (Xtr, ytr, Xte, yte) in enumerate(pre_splits):
                seed = SEED + fold_id
                sampler = GTROOversampler(
                    rho=cfg["rho"],
                    delta=0.15,
                    noise_thresh=0.10,
                    use_rknn=cfg["use_rknn"],
                    use_frontier_kernel=cfg["use_frontier_kernel"],
                    use_trust_region=cfg["use_trust_region"],
                    preserve_binary=cfg["preserve_binary"],
                    random_state=seed,
                )
                Xr, yr = sampler.fit_resample(Xtr, ytr)
                clf = make_classifier(clf_name, yr, cost_sensitive=False, seed=seed)
                clf.fit(Xr, yr)
                p = clf.predict_proba(Xte)[:, 1]
                if cfg["use_cal"]:
                    p = prior_shift_recalibrate(p, float(np.mean(ytr == 1)), float(np.mean(yr == 1)))
                if cfg["tune_thr"]:
                    oof = np.zeros(len(ytr), dtype=float)
                    skf_i = StratifiedKFold(n_splits=min(3, max(2, int(np.sum(ytr == 1)))), shuffle=True, random_state=seed)
                    for fi, (ti, vi) in enumerate(skf_i.split(Xtr, ytr)):
                        sf = GTROOversampler(
                            rho=cfg["rho"], delta=0.15, noise_thresh=0.10,
                            use_rknn=cfg["use_rknn"], use_frontier_kernel=cfg["use_frontier_kernel"],
                            use_trust_region=cfg["use_trust_region"], preserve_binary=cfg["preserve_binary"],
                            random_state=seed + fi + 1,
                        )
                        Xrf, yrf = sf.fit_resample(Xtr[ti], ytr[ti])
                        cf = make_classifier(clf_name, yrf, cost_sensitive=False, seed=seed + fi + 1)
                        cf.fit(Xrf, yrf)
                        pv = cf.predict_proba(Xtr[vi])[:, 1]
                        if cfg["use_cal"]:
                            pv = prior_shift_recalibrate(pv, float(np.mean(ytr[ti] == 1)), float(np.mean(yrf == 1)))
                        oof[vi] = pv
                    thr = find_best_f1_threshold(ytr, oof)
                else:
                    thr = 0.5
                m = compute_metrics(yte, p, (p >= thr).astype(int))
                m.update({"dataset": ds_name, "variant": vname, "fold": fold_id})
                rows.append(m)
    return pd.DataFrame(rows)


def run_rho_sensitivity(datasets: dict, clf_name: str = "LightGBM") -> pd.DataFrame:
    rows = []
    for ds_name, (X_df, y, _) in datasets.items():
        rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=2, random_state=SEED)
        pre_splits = []
        for tr_i, te_i in rskf.split(X_df, y):
            prep = build_preprocessor(X_df)
            pre_splits.append((prep.fit_transform(X_df.iloc[tr_i]), y[tr_i], prep.transform(X_df.iloc[te_i]), y[te_i]))
        for rho in [0.25, 0.5, 0.75, 1.0]:
            for fold_id, (Xtr, ytr, Xte, yte) in enumerate(pre_splits):
                seed = SEED + fold_id
                sampler = GTROOversampler(rho=rho, delta=0.15, noise_thresh=0.10, random_state=seed)
                Xr, yr = sampler.fit_resample(Xtr, ytr)
                clf = make_classifier(clf_name, yr, cost_sensitive=False, seed=seed)
                clf.fit(Xr, yr)
                p = prior_shift_recalibrate(clf.predict_proba(Xte)[:, 1], float(np.mean(ytr == 1)), float(np.mean(yr == 1)))
                m = compute_metrics(yte, p, (p >= 0.5).astype(int))
                m.update({"dataset": ds_name, "rho": rho, "fold": fold_id})
                rows.append(m)
    return pd.DataFrame(rows)


def compute_statistical_tests(df: pd.DataFrame, clf_name: str, metrics: list[str]) -> dict:
    sub = df[df["classifier"] == clf_name]
    ds_means = sub.groupby(["dataset", "method"], as_index=False)[metrics].mean()
    methods = sorted(ds_means["method"].unique())
    out = {}
    for met in metrics:
        higher_is_better = met not in ("brier", "ece")
        piv = ds_means.pivot(index="dataset", columns="method", values=met)
        # Friedman test across datasets
        arrays = [piv[m].to_numpy() for m in methods]
        chi2, p_friedman = stats.friedmanchisquare(*arrays)
        # Ranks (1 = best)
        rank_df = piv.rank(axis=1, ascending=not higher_is_better, method="average")
        mean_ranks = rank_df.mean(axis=0).sort_values().to_dict()
        # Wilcoxon signed-rank GTRO-Cal vs each comparator with Holm adjustment
        p_raw = {}
        gtro = piv["GTRO-Cal"].to_numpy()
        for m in methods:
            if m == "GTRO-Cal":
                continue
            other = piv[m].to_numpy()
            diff = gtro - other
            if np.allclose(diff, 0.0):
                p_raw[m] = 1.0
            else:
                try:
                    _, pv = stats.wilcoxon(diff, alternative="two-sided")
                    p_raw[m] = float(pv)
                except ValueError:
                    p_raw[m] = 1.0
        # Holm-Bonferroni correction
        ordered = sorted(p_raw.items(), key=lambda kv: kv[1])
        k = len(ordered)
        p_holm = {}
        running_max = 0.0
        for rank_i, (m, pv) in enumerate(ordered):
            adj = min(1.0, (k - rank_i) * pv)
            running_max = max(running_max, adj)
            p_holm[m] = running_max
        wins = {}
        for m in methods:
            if m == "GTRO-Cal":
                continue
            if higher_is_better:
                wins[m] = int(np.sum(gtro > piv[m].to_numpy()))
            else:
                wins[m] = int(np.sum(gtro < piv[m].to_numpy()))
        out[met] = {
            "friedman_chi2": float(chi2),
            "friedman_p": float(p_friedman),
            "mean_ranks": {k_: round(float(v_), 3) for k_, v_ in mean_ranks.items()},
            "wilcoxon_p_raw": {k_: round(float(v_), 5) for k_, v_ in p_raw.items()},
            "wilcoxon_p_holm": {k_: round(float(v_), 5) for k_, v_ in p_holm.items()},
            "gtro_wins_out_of_10": wins,
            "mean_values": {m: round(float(piv[m].mean()), 4) for m in methods},
        }
    return out


def main():
    print("=== Loading 10 public healthcare imbalanced datasets ===")
    datasets = load_healthcare_datasets()
    meta_df = pd.DataFrame([v[2] for v in datasets.values()]).sort_values("imbalance_ratio")
    meta_df.to_csv(RESULTS_DIR / "dataset_stats.csv", index=False)

    methods = [
        "No-Resamp",
        "Cost-Sens",
        "RUS",
        "SMOTE",
        "BorderlineSMOTE",
        "ADASYN",
        "SMOTE-ENN",
        "SMOTE-Tomek",
        "SMOTE-Cal",
        "GTRO-Cal",
    ]
    classifiers = ["LightGBM", "RF", "LR"]

    print("\n=== Running 5x2 Repeated Stratified CV (10 folds x 10 datasets x 10 methods x 3 classifiers) ===")
    all_rows = []
    t_start = time.perf_counter()
    for ds_name, (X_df, y, _) in datasets.items():
        ds_t0 = time.perf_counter()
        rskf = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
        pre_splits = []
        for tr_i, te_i in rskf.split(X_df, y):
            prep = build_preprocessor(X_df)
            Xtr = prep.fit_transform(X_df.iloc[tr_i])
            Xte = prep.transform(X_df.iloc[te_i])
            pre_splits.append((Xtr, y[tr_i], Xte, y[te_i]))

        for clf_name in classifiers:
            for method in methods:
                for fold_id, (Xtr, ytr, Xte, yte) in enumerate(pre_splits):
                    p_te, y_pred, fit_s = fit_predict_method(
                        method, clf_name, Xtr, ytr, Xte, SEED + fold_id
                    )
                    m = compute_metrics(yte, p_te, y_pred)
                    m.update(
                        {
                            "dataset": ds_name,
                            "classifier": clf_name,
                            "method": method,
                            "fold": fold_id,
                            "fit_time_s": fit_s,
                        }
                    )
                    all_rows.append(m)
        print(f"Finished {ds_name:16s} in {time.perf_counter() - ds_t0:.1f}s")

    df = pd.DataFrame(all_rows)
    df.to_csv(RESULTS_DIR / "fold_results.csv", index=False)

    # Aggregate summary per classifier x method
    metrics = ["pr_auc", "roc_auc", "f1", "gmean", "mcc", "brier", "ece"]
    summary = df.groupby(["classifier", "method"], as_index=False)[metrics + ["fit_time_s"]].mean()
    summary.to_csv(RESULTS_DIR / "summary_overall.csv", index=False)

    per_ds = df.groupby(["classifier", "dataset", "method"], as_index=False)[metrics + ["fit_time_s"]].agg(["mean", "std"])
    per_ds.to_csv(RESULTS_DIR / "summary_per_dataset.csv")

    print("\n=== Overall LightGBM Summary (Mean across 10 Datasets) ===")
    lgb_sum = summary[summary["classifier"] == "LightGBM"].sort_values("pr_auc", ascending=False)
    print(lgb_sum.to_string(index=False))

    print("\n=== Overall RF Summary (Mean across 10 Datasets) ===")
    rf_sum = summary[summary["classifier"] == "RF"].sort_values("pr_auc", ascending=False)
    print(rf_sum.to_string(index=False))

    print("\n=== Overall LR Summary (Mean across 10 Datasets) ===")
    lr_sum = summary[summary["classifier"] == "LR"].sort_values("pr_auc", ascending=False)
    print(lr_sum.to_string(index=False))

    # Statistical tests
    stat_all = {c: compute_statistical_tests(df, c, metrics) for c in classifiers}
    (RESULTS_DIR / "stat_tests.json").write_text(json.dumps(stat_all, indent=2))

    # Ablation study (LightGBM)
    print("\n=== Running Ablation Study (LightGBM, 10 datasets x 15 folds) ===")
    abl_df = run_ablation(datasets, clf_name="LightGBM")
    abl_df.to_csv(RESULTS_DIR / "ablation_folds.csv", index=False)
    abl_sum = abl_df.groupby("variant", as_index=False)[metrics].mean()
    abl_sum.to_csv(RESULTS_DIR / "ablation_summary.csv", index=False)
    print(abl_sum.to_string(index=False))

    # Sensitivity sweep over rho (LightGBM)
    print("\n=== Running rho Sensitivity Sweep (LightGBM) ===")
    sens_df = run_rho_sensitivity(datasets, clf_name="LightGBM")
    sens_df.to_csv(RESULTS_DIR / "rho_sensitivity_folds.csv", index=False)
    sens_sum = sens_df.groupby("rho", as_index=False)[metrics].mean()
    sens_sum.to_csv(RESULTS_DIR / "rho_sensitivity_summary.csv", index=False)
    print(sens_sum.to_string(index=False))

    print(f"\nALL EXPERIMENTS COMPLETE in {(time.perf_counter() - t_start)/60.0:.2f} min.")


if __name__ == "__main__":
    main()
