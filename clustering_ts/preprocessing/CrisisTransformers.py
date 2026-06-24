"""Crisis-aware representations for short, multivariate demographic time series.

The series here span only 13 timepoints (2010-2022) and contain two synchronized,
phase-locked shocks: the 2015 migration crisis and the 2020-21 COVID crisis. Because
those crisis years dominate the variance, a naive DTW/PCA/z-score pipeline clusters
municipalities by *crisis magnitude* rather than by demographic behaviour. This module
provides two complementary representations so both questions can be answered and
compared:

1. ``CommonModeRemover`` (structural view) -- subtracts the cross-sectional mean
   trajectory per (timestep, feature), i.e. the shared shock. Downstream clustering then
   reflects each municipality's *deviation from the average municipality*, so crisis
   magnitude no longer drives the separation. Pair it with lock-step (Euclidean) distance
   or a very tight DTW band (``sakoe_chiba_radius=1``): the crises are calendar-aligned, so
   wide time-warping would smear the 2020 spike of one municipality onto another's 2021
   spike and erase the signal.

2. ``CrisisFeatureExtractor`` (response view) -- turns each series into a handful of
   interpretable, crisis-segmented descriptors (pre-crisis level and slope, per-crisis
   impact, recovery, volatility) and standardizes them. Clustering those descriptors
   yields a *typology of crisis response*. Feature-based representation is far more robust
   than DTW or an LSTM autoencoder on series only 13 points long.

Wiring into the existing sklearn pipeline
-----------------------------------------
Structural view (stays 3-D, flows through the normal pipeline)::

    Pipeline([
        ("common_mode", CommonModeRemover()),
        ("smoother", SmoothingTransformer(...)),
        ("scaler",   ScalingTransformer(...)),
        ("clusterer", CustomTimeSeriesCluster(method="KMeans", metric="euclidean")),
        #            ^ or metric="dtw" with sakoe=1
    ])

Response view (produces a 2-D feature matrix -> KMeans on the 2-D path)::

    Pipeline([
        ("crisis_features", CrisisFeatureExtractor()),
        ("clusterer", CustomTimeSeriesCluster(method="KMeans")),
    ])

Then compare the two labellings with :func:`compare_clusterings`.
"""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler


def _linear_slope(t, Y):
    """Least-squares slope of ``Y`` against ``t`` along the last axis.

    t : array of shape (L,)
    Y : array of shape (..., L)
    Returns slopes of shape ``Y.shape[:-1]``. Returns zeros if ``L < 2``.
    """
    t = np.asarray(t, dtype=float)
    if t.shape[0] < 2:
        return np.zeros(Y.shape[:-1])
    tc = t - t.mean()
    denom = np.sum(tc * tc)
    Yc = Y - Y.mean(axis=-1, keepdims=True)
    return np.tensordot(Yc, tc, axes=([-1], [0])) / denom


class CommonModeRemover(BaseEstimator, TransformerMixin):
    """Remove the synchronized common shock (cross-sectional mean trajectory).

    Learns ``common_mode_`` of shape (1, n_timepoints, n_features) in ``fit`` and
    subtracts it in ``transform``, leaving the inter-municipality deviation that carries
    the structural signal.
    """

    def __init__(self):
        self.common_mode_ = None

    def fit(self, X, y=None):
        self.common_mode_ = X.mean(axis=0, keepdims=True)
        return self

    def transform(self, X):
        if self.common_mode_ is None:
            raise RuntimeError("CommonModeRemover must be fitted before transform.")
        return X - self.common_mode_


class CrisisFeatureExtractor(BaseEstimator, TransformerMixin):
    """Encode each multivariate series as standardized, crisis-segmented descriptors.

    Per feature the descriptors are:
      * ``baseline``  -- mean over pre-crisis timepoints (level before any shock),
      * ``pre_slope`` -- pre-crisis linear trend,
      * ``impact_k``  -- mean over crisis window ``k`` minus baseline (one per crisis),
      * ``recovery``  -- last value minus the value at the end of the last crisis,
      * ``volatility``-- std of first differences over the whole series.

    These have heterogeneous units, so the stacked matrix is standardized (learned in
    ``fit``) to be directly clusterable with KMeans/Euclidean.

    Parameters
    ----------
    base_year : int
        Calendar year of timepoint index 0.
    crisis_windows : sequence of (start_year, end_year)
        Inclusive crisis periods, in calendar years.
    standardize : bool
        Whether to z-score the descriptor matrix.
    """

    def __init__(self, base_year=2010, crisis_windows=((2015, 2015), (2020, 2021)),
                 standardize=True):
        self.base_year = base_year
        self.crisis_windows = crisis_windows
        self.standardize = standardize
        self.scaler_ = None

    def _window_indices(self, n_timepoints):
        windows = []
        for start, end in self.crisis_windows:
            s = max(0, start - self.base_year)
            e = min(n_timepoints - 1, end - self.base_year)
            if s <= e:
                windows.append((s, e))
        windows.sort()
        return windows

    def _extract(self, X):
        n_samples, n_timepoints, n_features = X.shape
        windows = self._window_indices(n_timepoints)
        if not windows:
            raise ValueError("No crisis window falls within the series time span.")

        first_start = windows[0][0]
        last_end = windows[-1][1]
        pre_idx = np.arange(0, first_start)
        t_all = np.arange(n_timepoints)

        descriptors = []

        # baseline: mean over pre-crisis points (fall back to global mean if none).
        if pre_idx.size > 0:
            baseline = X[:, pre_idx, :].mean(axis=1)
        else:
            baseline = X.mean(axis=1)
        descriptors.append(baseline)

        # pre-crisis slope (per sample, per feature).
        if pre_idx.size >= 2:
            pre_slope = _linear_slope(t_all[pre_idx], X[:, pre_idx, :].transpose(0, 2, 1))
        else:
            pre_slope = np.zeros((n_samples, n_features))
        descriptors.append(pre_slope)

        # per-crisis impact relative to baseline.
        for s, e in windows:
            win_idx = np.arange(s, e + 1)
            impact = X[:, win_idx, :].mean(axis=1) - baseline
            descriptors.append(impact)

        # recovery: final value minus value at the end of the last crisis.
        recovery = X[:, -1, :] - X[:, last_end, :]
        descriptors.append(recovery)

        # volatility: std of first differences over the whole series.
        volatility = np.diff(X, axis=1).std(axis=1)
        descriptors.append(volatility)

        return np.concatenate(descriptors, axis=1)

    def fit(self, X, y=None):
        features = self._extract(X)
        if self.standardize:
            self.scaler_ = StandardScaler().fit(features)
        return self

    def transform(self, X):
        features = self._extract(X)
        if self.standardize:
            if self.scaler_ is None:
                raise RuntimeError("CrisisFeatureExtractor must be fitted before transform.")
            features = self.scaler_.transform(features)
        return features


def compare_clusterings(labels_a, labels_b):
    """Agreement between the structural and response labellings.

    Returns adjusted Rand index (chance-corrected) and normalized mutual information.
    High agreement means crisis response and structural type largely coincide; low
    agreement means the crisis carves municipalities differently from their long-run type.
    """
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
    return {
        "adjusted_rand": adjusted_rand_score(labels_a, labels_b),
        "nmi": normalized_mutual_info_score(labels_a, labels_b),
    }
