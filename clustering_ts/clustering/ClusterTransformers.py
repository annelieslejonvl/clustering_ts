import numpy as np
import matplotlib.pyplot as plt
import scipy.cluster.hierarchy as sch
import tensorflow as tf
import sklearn
import sklearn.cluster

from collections import Counter
from scipy import stats
from scipy.cluster.hierarchy import inconsistent
from scipy.spatial.distance import mahalanobis
from scipy.special import boxcox1p
from scipy.stats import boxcox

from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.manifold import SpectralEmbedding
from sklearn.metrics import (
    davies_bouldin_score, calinski_harabasz_score,
    adjusted_rand_score, normalized_mutual_info_score,
    fowlkes_mallows_score, silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import kneighbors_graph
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from tensorflow.keras.callbacks import ReduceLROnPlateau
from tensorflow.keras import layers, Model

from hdbscan import HDBSCAN
from hmmlearn import hmm
from minisom import MiniSom
from mpl_toolkits.mplot3d import Axes3D

from tslearn.clustering import TimeSeriesKMeans, KShape
from tslearn.metrics import cdist_dtw, cdist_soft_dtw, silhouette_score as ts_silhouette_score
from tslearn.preprocessing import TimeSeriesScalerMeanVariance, TimeSeriesScalerMinMax

from frechetdist import frdist
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import confusion_matrix as _confusion_matrix
from clustering_ts.clustering.metrics import TimeSeriesDistanceCalculator


def purity_score(y_true, y_pred):
    total_samples = len(y_true)
    contingency = Counter(zip(y_pred, y_true))
    cluster_max = Counter()
    for (pred, true), count in contingency.items():
        cluster_max[pred] = max(cluster_max[pred], count)
    return sum(cluster_max.values()) / total_samples


def cohesion_separation_score(X, labels, distance_matrix=None):
    if distance_matrix is not None:
        cohesion = np.mean([
            np.mean([distance_matrix[i, j] for j in range(len(labels)) if labels[j] == labels[i]])
            for i in range(len(labels))
        ])
        separation = np.mean([
            np.min([distance_matrix[i, j] for j in range(len(labels)) if labels[j] != labels[i]])
            for i in range(len(labels))
        ])
    else:
        cohesion = np.mean([
            np.mean([np.linalg.norm(x - X[labels == label], axis=1) for x in X[labels == label]])
            for label in np.unique(labels)
        ])
        separation = np.mean([
            np.min([np.linalg.norm(x - X[labels == other_label], axis=1)
                    for other_label in np.unique(labels) if other_label != label])
            for label in np.unique(labels)
        ])
    return cohesion, separation


def get_distance_correlation(X):
    n = len(X)
    distance_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            corr = np.corrcoef(X[i].T, X[j].T)
            half = X[i].shape[1]
            cross = corr[:half, half:]
            dist = 1 - np.mean(np.abs(np.diag(cross)))
            distance_matrix[i, j] = distance_matrix[j, i] = dist
    return distance_matrix


def get_distance_metrix_Frechet(X):
    n = len(X)
    distance_matrix = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            d = frdist(X[i], X[j])
            distance_matrix[i, j] = distance_matrix[j, i] = d
    return distance_matrix


def _align_labels(reference, other, n_clusters):
    """Permute `other` labels to maximally agree with `reference` (Hungarian algorithm)."""
    C = _confusion_matrix(reference, other, labels=range(n_clusters))
    row_ind, col_ind = linear_sum_assignment(-C)
    mapping = {col: row for row, col in zip(row_ind, col_ind)}
    return np.array([mapping.get(l, l) for l in other])


def weighted_majority_voting(label_sets, weights, n_clusters):
    """
    Vote across clustering results from multiple scales, aligning label permutations
    first via the Hungarian algorithm so votes are semantically consistent.

    label_sets : list of arrays, one per scale, each of shape (n_samples,)
    weights    : importance weight per scale
    n_clusters : number of clusters (needed for confusion-matrix alignment)
    """
    # Use the highest-weight scale as the reference for alignment.
    order = np.argsort(weights)[::-1]
    reference = label_sets[order[0]]
    aligned = [None] * len(label_sets)
    aligned[order[0]] = reference
    for idx in order[1:]:
        aligned[idx] = _align_labels(reference, label_sets[idx], n_clusters)

    n_samples = len(reference)
    final_labels = np.zeros(n_samples, dtype=int)
    for i in range(n_samples):
        weighted_counts = Counter()
        for scale_idx, labels in enumerate(aligned):
            weighted_counts[labels[i]] += weights[scale_idx]
        final_labels[i] = max(weighted_counts, key=weighted_counts.get)
    return final_labels


# LSTM-autoencoder via subclassing API
class LSTMAutoencoder(Model):
    def __init__(self, latent_dim, n_timepoints, n_features):
        super().__init__()
        self.encoder_lstm = layers.LSTM(latent_dim, return_sequences=False)
        self.repeat_vector = layers.RepeatVector(n_timepoints)
        self.decoder_lstm = layers.LSTM(n_features, return_sequences=True)

    def call(self, inputs):
        encoded = self.encoder_lstm(inputs)
        repeated = self.repeat_vector(encoded)
        decoded = self.decoder_lstm(repeated)
        return decoded
    def encode(self, inputs):
        return self.encoder_lstm(inputs)










class CustomTimeSeriesCluster(BaseEstimator, ClusterMixin):
    def __init__(self, method="KMeans",metric = 'dtw', nc=3, sakoe=5, gamma=1,init='k-means++', ckn = 5, csigma = None, latent_dim = 32, visualize=False):
        self.method = method
        self.n_clusters = nc
        self.sakoe_chiba_radius = sakoe
        self.gamma = gamma
        self.model = None
        self._distance_matrix = None
        self.init = init
        self.visualize = visualize
        self.labels_ = None
        self.metric = metric
        self.kn = ckn 
        self.sigma = csigma
        self.latent_dim = latent_dim  # Set the latent dimension for the LSTM Autoencoder
        self.Distance_Calculator = TimeSeriesDistanceCalculator(self.metric, sakoe_chiba=sakoe, gamma= gamma, scale_first = True if self.method=='hdbscan' else False)
    
    def laplacian_regularized_kmeans(self, affinity, spatial_graph, lambda_reg=0.1):
        # Step 1: Embed using spectral embedding
        embedding = SpectralEmbedding(n_components=self.n_clusters, affinity='precomputed')
        U = embedding.fit_transform(affinity)

        # Step 2: Smooth the embedding (optional)
        # U = U - lambda_reg * L @ U  # L is Laplacian of spatial_graph

        # Step 3: Cluster in embedded space
        kmeans = KMeans(n_clusters=self.n_clusters, n_init=10)
        return kmeans.fit_predict(U)
    
    def visualize_scaled(self,X):
        fig,axes = plt.subplots(2,int(np.ceil(len(X)/2)))
        axes = axes.ravel()
        for i in range(len(X)):
            ax = axes[i]
            X_i = X[i]
            ax = fig.add_subplot(111, projection='3d')
            ax.scatter(X_i[:, 0], X_i[:, 1], X_i[:, 2], c=self.labels_, cmap="viridis", alpha=0.7)
            ax.set_xlabel("UMAP Dimension 1")
            ax.set_ylabel("UMAP Dimension 2")
            ax.set_zlabel("UMAP Dimension 3")
            ax.set_title(f'visualization scale {i}')
        fig.savefig(f'umap_{self.method}_{self.n_clusters}.png')
    
    
    def compute_affinity_matrix_distance(self, k=5, sigma=None):
        """
        Computes the affinity matrix using DTW distances and RBF kernel with k-NN sparsification.

        Parameters:
        - timeseries: list or array of shape (n_samples, time_length, n_features)
        - k: number of nearest neighbors
        - sigma: scale parameter for the RBF kernel (if None, computed from median)

        Returns:
        - affinity matrix: shape (n_samples, n_samples)
        """

        if sigma is None:
            sigma = np.median(self._distance_matrix)
        full_affinity = np.exp(-self._distance_matrix**2 / (2 * sigma**2))
        knn_graph = kneighbors_graph(self._distance_matrix, n_neighbors=k, mode='connectivity', metric='precomputed')
        knn_affinity = knn_graph.toarray()
        affinity_matrix = np.multiply(full_affinity, (knn_affinity + knn_affinity.T > 0))
        return affinity_matrix



    def fit(self, X, y=None):
        if len(X.shape) == 2:
            self._distance_matrix = None
            if self.method == 'KMeans':
                self.model = KMeans(n_clusters=self.n_clusters, random_state=42)
                self.labels_ = self.model.fit_predict(X)
            return self

        if self.method != "KMeans":
            self._distance_matrix = self.Distance_Calculator.calculate_distance(X)

        if 'autoencoder' in self.method:
            if len(X.shape) != 3:
                raise ValueError("Input data X must be a 3D array with shape (n_samples, n_timepoints, n_features).")
            autoencoder = LSTMAutoencoder(self.latent_dim, n_timepoints=X.shape[1], n_features=X.shape[2])
            optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
            autoencoder.compile(optimizer=optimizer, loss='mse')
            reduce_lr = ReduceLROnPlateau(monitor='loss', factor=0.5, patience=5, min_lr=1e-8, verbose=1)
            autoencoder.fit(X, X, epochs=100, batch_size=32, verbose=1, callbacks=[reduce_lr])
            latent_representations = autoencoder.encode(X).numpy()
            self.model = KMeans(n_clusters=self.n_clusters, random_state=42)
            self.labels_ = self.model.fit_predict(latent_representations)

        elif self.method == "KMeans":
            if self.metric == 'euclidean':
                self.model = TimeSeriesKMeans(n_clusters=self.n_clusters, metric=self.metric, max_iter=100, random_state=42)
            elif self.metric in ('dtw', 'softdtw'):
                self.model = TimeSeriesKMeans(
                    n_clusters=self.n_clusters, metric=self.metric, init=self.init,
                    max_iter=100, random_state=42,
                    metric_params={'sakoe_chiba_radius': self.sakoe_chiba_radius}, verbose=0,
                )
            self.labels_ = self.model.fit_predict(X)

        elif self.method == "multiscale_dtw":
            all_labels = []
            distance_matrices = []
            multiscale_weights = X[1]
            X = X[0]
            for k in range(len(X)):
                X_scale = X[k]
                distance_matrix_k = cdist_dtw(X[k], X[k], sakoe_chiba_radius=self.sakoe_chiba_radius)
                model = TimeSeriesKMeans(
                    n_clusters=self.n_clusters, metric="dtw",
                    metric_params={'sakoe_chiba_radius': self.sakoe_chiba_radius},
                    verbose=0, max_iter=100, random_state=42,
                )
                all_labels.append(model.fit_predict(X_scale))
                distance_matrices.append(distance_matrix_k)
            self._distance_matrix = np.average(np.array(distance_matrices), axis=0, weights=multiscale_weights)
            self.labels_ = weighted_majority_voting(np.array(all_labels), weights=multiscale_weights, n_clusters=self.n_clusters)
            if self.visualize:
                self.visualize_scaled(X)

        elif self.method == "hiearchical":
            sch.linkage(self._distance_matrix, method="complete")
            thresholds = np.linspace(5, np.percentile(self._distance_matrix, 95), 5)
            best_threshold = None
            for t in thresholds:
                clustering = AgglomerativeClustering(
                    n_clusters=None, distance_threshold=t, metric="precomputed", linkage="complete"
                )
                labels = clustering.fit_predict(self._distance_matrix)
                if 3 <= len(set(labels)) <= 5:
                    best_threshold = t
                    break
            self.model = AgglomerativeClustering(
                distance_threshold=best_threshold, n_clusters=None, metric="precomputed", linkage="complete"
            )
            self.labels_ = self.model.fit_predict(self._distance_matrix)

        elif self.method == "hdbscan":
            np.fill_diagonal(self._distance_matrix, 0.0)
            threshold = np.quantile(self._distance_matrix, 0.99)
            mask = np.percentile(self._distance_matrix, 95, axis=1) < threshold
            D_filtered = self._distance_matrix[np.ix_(mask, mask)]
            similarity = 1 - D_filtered / np.max(D_filtered)
            embedding = SpectralEmbedding(n_components=2, affinity='precomputed')
            embedded_data = embedding.fit_transform(similarity)
            min_sizes = np.arange(
                int(np.max([int(np.quantile(D_filtered, 0.05)), 10])),
                int(np.max([np.quantile(D_filtered, 0.90), 45])),
                2, dtype=int,
            )
            best_size = None
            quality = 0
            best_eps = 0
            best_frac_samples = 1
            for frac_samples in [1.0, 1.2, 1.5]:
                for eps_val in [0.05, 0.1, 0.2, 0.3, 0.5]:
                    for ms in min_sizes:
                        # Tune in the same Euclidean embedding space used for the final fit.
                        clusterer = HDBSCAN(
                            min_cluster_size=ms,
                            min_samples=int(frac_samples * ms),
                            cluster_selection_epsilon=eps_val,
                            metric='euclidean',
                        )
                        clusterer.fit(embedded_data)
                        if len(np.unique(clusterer.labels_)) > 1 and hasattr(clusterer, 'cluster_persistence_'):
                            c_quality = np.mean(clusterer.cluster_persistence_)
                            if not np.isnan(c_quality) and c_quality > quality:
                                quality = c_quality
                                best_size = ms
                                best_eps = eps_val
                                best_frac_samples = frac_samples
            if best_size is None:
                self.model = HDBSCAN(min_cluster_size=10, metric='euclidean')
            else:
                self.model = HDBSCAN(
                    min_cluster_size=best_size,
                    min_samples=int(best_frac_samples * best_size),
                    cluster_selection_epsilon=best_eps,
                    metric='euclidean',
                    random_state=42,
                )
            labels = np.full(self._distance_matrix.shape[0], -1)
            kept_indices = np.where(mask)[0]
            labels[kept_indices] = self.model.fit_predict(embedded_data)
            self.labels_ = labels

        elif self.method == 'KShape':
            self.model = KShape(n_clusters=self.n_clusters)
            self.labels_ = self.model.fit_predict(X)

        elif self.method == "gmm":
            self.model = GaussianMixture(n_components=self.n_clusters, covariance_type="full", random_state=42)
            self.labels_ = self.model.fit_predict(X.reshape(X.shape[0], -1))

        elif self.method == "spectral":
            affinity_matrix = self.compute_affinity_matrix_distance()
            self.model = SpectralClustering(n_clusters=self.n_clusters, affinity='precomputed', random_state=42)
            self.labels_ = self.model.fit_predict(affinity_matrix)

        elif self.method == "spectralg":
            affinity_matrix = self.compute_affinity_matrix_distance()
            self.labels_ = self.laplacian_regularized_kmeans(affinity_matrix, spatial_graph=None)

        elif self.method == 'som':
            grid_size = 3
            data_reduced = X.reshape(X.shape[0], -1)
            som = MiniSom(x=grid_size, y=grid_size, input_len=data_reduced.shape[1], sigma=0.3, learning_rate=0.1)
            som = self.train_som(X=X, som=som, data=data_reduced, initial_learning_rate=0.1, initial_sigma=0.3, max_epochs=500, tolerance=1e-4)
            som.random_weights_init(data_reduced)
            som.train_random(data_reduced, 1000)
            n_rows, n_cols = som.get_weights().shape[:2]
            self.labels_ = np.array([x * n_cols + y for x, y in [som.winner(s) for s in data_reduced]])

        else:
            raise ValueError(f"Unknown method: {self.method}")

        return self

    def train_som(self, X, som, data, initial_learning_rate, initial_sigma, max_epochs, tolerance):
        prev_q_error = np.inf
        for epoch in range(max_epochs):
            som.train_random(data, 1)
            q_error = som.quantization_error(data)
            if abs(prev_q_error - q_error) < tolerance:
                break
            prev_q_error = q_error
            som.learning_rate = initial_learning_rate * (1 - epoch / max_epochs) ** 3
            som.sigma = initial_sigma * (1 - epoch / max_epochs) ** 3
        return som

    
    def score(self, X, y=None, recalculate=False):
        if not hasattr(self, "labels_"):
            return -1
        cohesion = None
        separation = None
        davies_bouldin = None
        silhouette = None
        calinski_harabasz = None

        if len(X.shape) == 2:
            silhouette = silhouette_score(X, self.labels_)
            davies_bouldin = davies_bouldin_score(X, self.labels_)
            recalculate = False

        distance_matrix = self.Distance_Calculator.calculate_distance(X) if recalculate else self._distance_matrix

        if distance_matrix is not None:
            # DB and CH assume Euclidean geometry and cannot be computed from a
            # precomputed distance matrix — only silhouette supports metric='precomputed'.
            try:
                silhouette = silhouette_score(distance_matrix, self.labels_, metric="precomputed")
            except Exception:
                silhouette = 0
            try:
                cohesion, separation = cohesion_separation_score(X, self.labels_, distance_matrix=distance_matrix)
            except Exception:
                cohesion = 0
                separation = 0
        else:
            if len(np.unique(self.labels_)) > 1:
                X_flat = X.reshape(X.shape[0], -1)
                davies_bouldin = davies_bouldin_score(X_flat, self.labels_)
                calinski_harabasz = calinski_harabasz_score(X_flat, self.labels_)
                silhouette = silhouette_score(X_flat, self.labels_, metric='euclidean')

        return {
            "davies_bouldin": davies_bouldin,
            "calinski_harabasz": calinski_harabasz,
            "cohesion": cohesion,
            "separation": separation,
            "silhouette": silhouette,
        }


class HMMClusterer(CustomTimeSeriesCluster):

    def __init__(self, method="HMM_KMeans", nc=3, sakoe=5, gamma=1, init='k-means++', visualize=False, extractionmethod='log', numhidden=4):
        super().__init__(method, nc, sakoe, gamma, init, visualize=visualize)
        self.num_samples = 0
        self.extraction_method = extractionmethod
        self.method = method.split('_')[1]
        self.num_hidden = numhidden
        self.hmm_model = None

    def extract_features(self, X):
        if self.extraction_method == 'log':
            hmm_features = np.array([self.hmm_model.score(sample) for sample in X]).reshape(-1, 1)
        else:
            hmm_features = np.array([self.hmm_model.predict_proba(sample).mean(axis=0) for sample in X])
        return hmm_features

    def fit(self, X, y=None):
        num_hidden_states = self.num_hidden
        self.num_samples = X.shape[0]
        num_features = X.shape[-1]
        scaler = StandardScaler()
        flattened_data = scaler.fit_transform(X.reshape(-1, num_features))
        data = flattened_data.reshape(X.shape)

        kmeans = KMeans(n_clusters=num_hidden_states, random_state=42, n_init=10, init='k-means++')
        kmeans.fit(flattened_data)

        global_hmm = hmm.GaussianHMM(n_components=num_hidden_states, covariance_type="full", n_iter=200, random_state=42, init_params="")
        global_hmm.startprob_ = np.ones(num_hidden_states) / num_hidden_states
        global_hmm.transmat_ = np.ones((num_hidden_states, num_hidden_states)) / num_hidden_states
        global_hmm.means_ = kmeans.cluster_centers_
        global_hmm.covars_ = np.tile(np.cov(flattened_data.T), (num_hidden_states, 1, 1))

        try:
            global_hmm.fit(flattened_data)
        except Exception:
            self.labels_ = np.zeros(X.shape[0])
            self.labels_[0] = 1
            return self

        self.hmm_model = global_hmm
        features = self.extract_features(data)
        if self.method == 'KMeans':
            self.model = KMeans(n_clusters=self.n_clusters, random_state=42)
        elif self.method == 'dbscan':
            self.model = DBSCAN()
        elif self.method == 'gmm':
            self.model = GaussianMixture(n_components=self.n_clusters)
        self.labels_ = self.model.fit_predict(features)
        return self
