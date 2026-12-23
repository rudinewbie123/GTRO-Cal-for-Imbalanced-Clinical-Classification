"""
GTRO-Cal: Geometry-Guided Trust-Region Oversampling with Analytical Prior-Shift Calibration.

A leak-free, model-agnostic framework for imbalanced clinical tabular classification
that simultaneously addresses:
  1. Class overlap, small disjuncts, and label noise via distance-weighted kNN purity
     + reverse-kNN minority support + unimodal Beta(2,2)-shaped frontier gating.
  2. Majority-cell intrusion via a provable Voronoi trust-region interpolation cap
     (Proposition 1: for rho <= 0.5, every synthetic sample lies no farther from its
     minority anchor than from any majority sample).
  3. Mixed discrete/binary clinical features via categorical/binary projection.
  4. Clinical risk probability miscalibration via exact Bayes prior-shift correction
     (log-odds adjustment back to true training-fold prevalence).
"""

from __future__ import annotations

import numpy as np
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors


def detect_binary_or_integer_cols(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Identify binary columns (<=2 unique values) strictly from training data."""
    n_cols = X.shape[1]
    binary_mask = np.zeros(n_cols, dtype=bool)
    binary_vals = []
    for j in range(n_cols):
        uniq = np.unique(X[:, j])
        if len(uniq) == 2:
            binary_mask[j] = True
            binary_vals.append(uniq)
        else:
            binary_vals.append(None)
    return binary_mask, np.array(binary_vals, dtype=object)


def prior_shift_recalibrate(
    probs: np.ndarray, pi_true: float, pi_resampled: float, eps: float = 1e-7
) -> np.ndarray:
    """Exact Bayes prior-shift calibration from effective training prevalence back to true prevalence."""
    p = np.clip(np.asarray(probs, dtype=float), eps, 1.0 - eps)
    pi_t = np.clip(pi_true, eps, 1.0 - eps)
    pi_r = np.clip(pi_resampled, eps, 1.0 - eps)
    shift = np.log((pi_t / (1.0 - pi_t)) * ((1.0 - pi_r) / pi_r))
    return expit(logit(p) + shift)


def find_best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """Select decision threshold maximizing F1 strictly on training OOF probabilities."""
    thresholds = np.linspace(0.05, 0.95, 91)
    best_thr = 0.5
    best_f1 = -1.0
    y_t = np.asarray(y_true, dtype=int)
    for thr in thresholds:
        pred = (probs >= thr).astype(int)
        tp = np.sum((pred == 1) & (y_t == 1))
        fp = np.sum((pred == 1) & (y_t == 0))
        fn = np.sum((pred == 0) & (y_t == 1))
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_thr = float(thr)
    return best_thr


class GTROOversampler:
    """
    Geometry-Guided Trust-Region Oversampler (GTRO).

    Parameters
    ----------
    k_neighbors : int or None
        If None, automatically set to clip(int(sqrt(n_minority)), 5, 15).
    rho : float, default=0.5
        Voronoi trust-region cap factor. When rho <= 0.5, synthetic points are
        guaranteed by triangle inequality to remain inside the anchor's minority
        half-space relative to every majority sample.
    delta : float, default=0.15
        Residual sampling weight for safe interior minority points so cores are
        not starved of representation.
    noise_thresh : float, default=0.10
        Minimum reliability score s_i = (p_i + r_i)/2 required to serve as a seed.
    sampling_ratio : float, default=1.0
        Fraction of (n_maj - n_min) gap to synthesize (1.0 -> balanced classes).
    use_rknn : bool, default=True
        Ablation toggle: include reverse-kNN minority support in reliability score.
    use_frontier_kernel : bool, default=True
        Ablation toggle: use unimodal frontier kernel 4*s_i*(1-s_i) + delta.
    use_trust_region : bool, default=True
        Ablation toggle: enforce Voronoi trust-region step cap lambda_max.
    preserve_binary : bool, default=True
        Ablation toggle: project binary/indicator features onto {v0, v1}.
    random_state : int, default=42
    """

    def __init__(
        self,
        k_neighbors: int | None = None,
        rho: float = 0.5,
        delta: float = 0.15,
        noise_thresh: float = 0.10,
        sampling_ratio: float = 1.0,
        use_rknn: bool = True,
        use_frontier_kernel: bool = True,
        use_trust_region: bool = True,
        preserve_binary: bool = True,
        random_state: int = 42,
    ):
        self.k_neighbors = k_neighbors
        self.rho = rho
        self.delta = delta
        self.noise_thresh = noise_thresh
        self.sampling_ratio = sampling_ratio
        self.use_rknn = use_rknn
        self.use_frontier_kernel = use_frontier_kernel
        self.use_trust_region = use_trust_region
        self.preserve_binary = preserve_binary
        self.random_state = random_state

    def fit_resample(self, X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.random_state)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)

        classes, counts = np.unique(y, return_counts=True)
        if len(classes) != 2:
            raise ValueError("GTROOversampler supports binary classification only.")
        min_cls = classes[np.argmin(counts)]
        maj_cls = classes[np.argmax(counts)]

        idx_min = np.where(y == min_cls)[0]
        idx_maj = np.where(y == maj_cls)[0]
        n_min, n_maj = len(idx_min), len(idx_maj)

        n_gen = int(round(self.sampling_ratio * (n_maj - n_min)))
        if n_gen <= 0 or n_min < 2:
            return X.copy(), y.copy()

        # Fold-local standardization strictly for geometric distance computations
        mu = X.mean(axis=0)
        sd = X.std(axis=0)
        sd[sd < 1e-12] = 1.0
        Xs = (X - mu) / sd

        k = (
            self.k_neighbors
            if self.k_neighbors is not None
            else int(np.clip(int(np.sqrt(n_min)), 5, 15))
        )
        k = min(k, len(X) - 1)
        eps = 1e-9

        # 1. Global kNN for distance-weighted minority purity & reverse-kNN support
        nn_all = NearestNeighbors(n_neighbors=k + 1, metric="euclidean").fit(Xs)
        dists_all, nbrs_all = nn_all.kneighbors(Xs)
        # Drop self (index 0)
        dists_all = dists_all[:, 1:]
        nbrs_all = nbrs_all[:, 1:]

        is_min = y == min_cls
        # Distance-weighted local minority purity p_i for minority samples
        inv_d = 1.0 / (dists_all[idx_min] + eps)
        min_mask = is_min[nbrs_all[idx_min]].astype(float)
        p_purity = np.sum(inv_d * min_mask, axis=1) / (np.sum(inv_d, axis=1) + eps)

        if self.use_rknn:
            # Vectorized reverse-kNN minority vs majority support ratio r_i
            g2m = np.full(len(X), -1, dtype=int)
            g2m[idx_min] = np.arange(n_min)
            nbr_loc = g2m[nbrs_all]  # shape (N, k), -1 if majority
            min_hits = nbr_loc[is_min]
            maj_hits = nbr_loc[~is_min]
            min_valid = min_hits[min_hits >= 0]
            maj_valid = maj_hits[maj_hits >= 0]
            r_plus = np.bincount(min_valid, minlength=n_min).astype(float)
            r_minus = np.bincount(maj_valid, minlength=n_min).astype(float)
            # Laplace-smoothed reverse support ratio
            r_support = (r_plus + 0.5) / (r_plus + r_minus + 1.0)
            s_rel = 0.5 * p_purity + 0.5 * r_support
        else:
            s_rel = p_purity

        # 2. Noise gating + unimodal frontier kernel w_i
        safe_mask = s_rel > self.noise_thresh
        if np.sum(safe_mask) < 2:
            # Graceful fallback for extremely overlapping cohorts
            order = np.argsort(s_rel)[::-1]
            keep_n = max(2, n_min // 2)
            safe_mask = np.zeros(n_min, dtype=bool)
            safe_mask[order[:keep_n]] = True

        safe_local_ids = np.where(safe_mask)[0]
        s_safe = s_rel[safe_local_ids]

        if self.use_frontier_kernel:
            w = 4.0 * s_safe * (1.0 - s_safe) + self.delta
        else:
            w = np.ones_like(s_safe)
        w = w / np.sum(w)

        # Allocate synthetic quota across safe seeds (multinomial for exact budget)
        quotas = rng.multinomial(n_gen, w)

        # 3. Minority-only neighbors among safe seeds & nearest majority distances
        X_safe_s = Xs[idx_min[safe_local_ids]]
        k_min = min(max(2, min(5, len(safe_local_ids) - 1)), len(safe_local_ids) - 1)
        nn_min = NearestNeighbors(n_neighbors=k_min + 1, metric="euclidean").fit(X_safe_s)
        d_min_nbr, i_min_nbr = nn_min.kneighbors(X_safe_s)
        d_min_nbr = d_min_nbr[:, 1:]
        i_min_nbr = i_min_nbr[:, 1:]

        nn_maj = NearestNeighbors(n_neighbors=1, metric="euclidean").fit(Xs[idx_maj])
        d_maj_1, _ = nn_maj.kneighbors(X_safe_s)
        d_maj_1 = d_maj_1[:, 0]

        binary_mask, binary_vals = (
            detect_binary_or_integer_cols(X) if self.preserve_binary else (None, None)
        )

        # 4. Trust-region interpolation in original feature space (scaled step identical in both spaces)
        syn_list = []
        X_safe_orig = X[idx_min[safe_local_ids]]
        for local_pos, q in enumerate(quotas):
            if q <= 0:
                continue
            xi = X_safe_orig[local_pos]
            nbr_d = d_min_nbr[local_pos]
            nbr_ids = i_min_nbr[local_pos]
            # Prefer closer same-disjunct neighbors
            p_partner = (1.0 / (nbr_d + eps))
            p_partner = p_partner / np.sum(p_partner)
            chosen_slots = rng.choice(len(nbr_ids), size=q, replace=True, p=p_partner)
            dmaj = d_maj_1[local_pos]
            for slot in chosen_slots:
                xj = X_safe_orig[nbr_ids[slot]]
                dist_ij = nbr_d[slot]
                if self.use_trust_region:
                    lam_max = float(min(1.0, self.rho * dmaj / (dist_ij + eps)))
                    lam = float(rng.uniform(0.0, lam_max))
                else:
                    lam = float(rng.uniform(0.0, 1.0))
                x_new = xi + lam * (xj - xi)
                if self.preserve_binary and binary_mask is not None:
                    for col_j in np.where(binary_mask)[0]:
                        v0, v1 = binary_vals[col_j]
                        # Snap to nearest valid observed discrete value (Bernoulli/nearest)
                        x_new[col_j] = v0 if abs(x_new[col_j] - v0) <= abs(x_new[col_j] - v1) else v1
                syn_list.append(x_new)

        if not syn_list:
            return X.copy(), y.copy()

        X_syn = np.vstack(syn_list)
        y_syn = np.full(len(X_syn), min_cls, dtype=int)
        return np.vstack([X, X_syn]), np.concatenate([y, y_syn])


class GTROCalClassifier(BaseEstimator, ClassifierMixin):
    """
    Leak-free wrapper pairing GTROOversampler with any probabilistic classifier
    and analytical Bayes prior-shift probability recalibration.
    """

    def __init__(
        self,
        base_estimator,
        k_neighbors: int | None = None,
        rho: float = 0.5,
        delta: float = 0.15,
        noise_thresh: float = 0.10,
        sampling_ratio: float = 1.0,
        use_rknn: bool = True,
        use_frontier_kernel: bool = True,
        use_trust_region: bool = True,
        preserve_binary: bool = True,
        use_calibration: bool = True,
        tune_threshold: bool = True,
        random_state: int = 42,
    ):
        self.base_estimator = base_estimator
        self.k_neighbors = k_neighbors
        self.rho = rho
        self.delta = delta
        self.noise_thresh = noise_thresh
        self.sampling_ratio = sampling_ratio
        self.use_rknn = use_rknn
        self.use_frontier_kernel = use_frontier_kernel
        self.use_trust_region = use_trust_region
        self.preserve_binary = preserve_binary
        self.use_calibration = use_calibration
        self.tune_threshold = tune_threshold
        self.random_state = random_state

    def _make_sampler(self, seed: int) -> GTROOversampler:
        return GTROOversampler(
            k_neighbors=self.k_neighbors,
            rho=self.rho,
            delta=self.delta,
            noise_thresh=self.noise_thresh,
            sampling_ratio=self.sampling_ratio,
            use_rknn=self.use_rknn,
            use_frontier_kernel=self.use_frontier_kernel,
            use_trust_region=self.use_trust_region,
            preserve_binary=self.preserve_binary,
            random_state=seed,
        )

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1])
        self.pi_true_ = float(np.mean(y == 1))

        # Optional internal OOF threshold tuning strictly on training fold
        if self.tune_threshold:
            n_min = int(np.sum(y == 1))
            n_splits = min(5, max(2, n_min))
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            oof_probs = np.zeros(len(y), dtype=float)
            for f_idx, (tr_i, va_i) in enumerate(skf.split(X, y)):
                sampler_f = self._make_sampler(self.random_state + f_idx + 1)
                Xr_f, yr_f = sampler_f.fit_resample(X[tr_i], y[tr_i])
                clf_f = clone(self.base_estimator)
                clf_f.fit(Xr_f, yr_f)
                p_va = clf_f.predict_proba(X[va_i])[:, 1]
                if self.use_calibration:
                    p_va = prior_shift_recalibrate(
                        p_va, float(np.mean(y[tr_i] == 1)), float(np.mean(yr_f == 1))
                    )
                oof_probs[va_i] = p_va
            self.threshold_ = find_best_f1_threshold(y, oof_probs)
        else:
            self.threshold_ = 0.5

        sampler = self._make_sampler(self.random_state)
        Xr, yr = sampler.fit_resample(X, y)
        self.pi_resampled_ = float(np.mean(yr == 1))
        self.estimator_ = clone(self.base_estimator)
        self.estimator_.fit(Xr, yr)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = self.estimator_.predict_proba(np.asarray(X, dtype=float))[:, 1]
        if self.use_calibration:
            p = prior_shift_recalibrate(p, self.pi_true_, self.pi_resampled_)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: np.ndarray) -> np.ndarray:
        p = self.predict_proba(X)[:, 1]
        return (p >= self.threshold_).astype(int)
