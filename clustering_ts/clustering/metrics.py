import numpy as np
from scipy.spatial.distance import euclidean, mahalanobis
from scipy.linalg import pinv
from tslearn.metrics import dtw, soft_dtw, cdist_dtw, cdist_gak,cdist_soft_dtw
from scipy.stats import wasserstein_distance
from fastdtw import fastdtw
from tslearn.preprocessing import TimeSeriesScalerMeanVariance,TimeSeriesScalerMinMax
from scipy.stats import boxcox
class TimeSeriesDistanceCalculator:
    def __init__(self, metric="euclidean", sakoe_chiba=None, gamma = None, scale_first = False):
        """
        Initialize the distance calculator with a specified metric.
        
        Supported metrics: ["euclidean", "dtw", "softdtw", "shape_based", "mahalanobis", "ddtw", "wasserstein"]
        """
        self.metric = metric
        self.sakoe_chiba = sakoe_chiba
        self.gamma = gamma
        self.scale_first = scale_first
        
    def apply_power_transform(self,D):
        from sklearn.preprocessing import PowerTransformer

        # Yeo-Johnson can handle zeros
        pt = PowerTransformer(method='yeo-johnson')
        D_power = pt.fit_transform(D)
        return D_power
        
    def apply_log(self, D):
        c = np.min(D[D > 0]) / 10  # Smallest nonzero distance / 10
        D_log = np.log(D + c)
        return D_log

    def apply_boxcox(self, D):
        # Example distance matrix

        # Step 1: Add a small constant to make all values positive
        c = np.min(D[D > 0]) / 10  # e.g., 10% of the smallest nonzero distance
        D_shifted = D + c

        # Step 2: Apply Box-Cox transformation (only on upper triangular part)
        upper_triangular = D_shifted[np.triu_indices_from(D, k=1)]  # Extract upper triangle

        # Step 3: Apply Box-Cox
        boxcox_transformed, lambda_val = boxcox(upper_triangular)
        
        
        # Step 4: Reconstruct the symmetric matrix
        D_boxcox = np.zeros_like(D)
        D_boxcox[np.triu_indices_from(D, k=1)] = boxcox_transformed
        D_boxcox += D_boxcox.T  # Make symmetric
        return D_boxcox

    def calculate_distance(self, X):
        """
        Compute the pairwise distance matrix for a multivariate time series dataset.

        Args:
            X (numpy array): Shape (n_samples, n_timepoints, n_variables)
        
        Returns:
            numpy array: Pairwise distance matrix of shape (n_samples, n_samples)
        """
        if (self.scale_first):
            X  = TimeSeriesScalerMeanVariance().fit_transform(X)

        
        
        if self.metric == 'dtw':
            return cdist_dtw(X,X, sakoe_chiba_radius=self.sakoe_chiba)
        elif self.metric == 'softdtw':
            return cdist_soft_dtw(X,X, gamma= self.gamma)
        elif self.metric == 'cdist_gak':
            dist_matrix = cdist_gak(X,X)
            mean_dist = np.mean(dist_matrix)
            std_dist = np.std(dist_matrix)

            # Rescale with Z-score normalization
            dist_matrix_rescaled = (dist_matrix - mean_dist) / std_dist
            return dist_matrix_rescaled
        
        else:
            
            n_samples = X.shape[0]
            distance_matrix = np.zeros((n_samples, n_samples))
            for i in range(n_samples):
                for j in range(i, n_samples):
                    dist = self._compute_distance(X[i], X[j])
                    distance_matrix[i, j] = distance_matrix[j, i] = dist  # Symmetric matrix

        return distance_matrix

    def _compute_distance(self, ts1, ts2):
        """
        Compute the distance between two time series using the specified metric.

        Args:
            ts1, ts2 (numpy arrays): Shape (n_timepoints, n_variables)
        
        Returns:
            float: Distance between ts1 and ts2
        """
        if self.metric == "euclidean":
            return np.mean([euclidean(ts1[:, v], ts2[:, v]) for v in range(ts1.shape[1])])


        elif self.metric == "mahalanobis":
            return self._compute_mahalanobis(ts1, ts2)

        elif self.metric == "ddtw":
            return np.mean([dtw(np.diff(ts1[:, v]), np.diff(ts2[:, v])) for v in range(ts1.shape[1])])

        elif self.metric == "wasserstein":
            return np.mean([wasserstein_distance(ts1[:, v], ts2[:, v]) for v in range(ts1.shape[1])])

        else:
            raise ValueError(f"Unsupported distance metric: {self.metric}")

    def _compute_mahalanobis(self, ts1, ts2):
        """
        Compute Mahalanobis distance between two multivariate time series.

        Args:
            ts1, ts2 (numpy arrays): Shape (n_timepoints, n_variables)

        Returns:
            float: Mahalanobis distance
        """
        ts1_flat = ts1.flatten()
        ts2_flat = ts2.flatten()

        # Compute covariance matrix & inverse
        cov_matrix = np.cov(np.vstack([ts1_flat, ts2_flat]), rowvar=False)
        inv_cov_matrix = pinv(cov_matrix)

        return mahalanobis(ts1_flat, ts2_flat, inv_cov_matrix)

