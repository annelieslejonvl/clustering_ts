from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering, HDBSCAN
from tslearn.clustering import TimeSeriesKMeans
from tslearn.metrics import cdist_dtw,cdist_soft_dtw
from tslearn.clustering import silhouette_score
from tslearn.metrics import dtw_path, soft_dtw
from frechetdist import frdist
from sklearn.metrics import pairwise_distances
from scipy.spatial.distance import mahalanobis
import numpy as np
from scipy import stats
from collections import Counter
from tslearn.clustering import KShape
from tslearn.shapelets import ShapeletModel, grabocka_params_to_shapelet_size_dict
from tslearn.shapelets import LearningShapelets
from sklearn.metrics import davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score, normalized_mutual_info_score, fowlkes_mallows_score
import numpy as np
from collections import Counter
from tslearn.preprocessing import TimeSeriesScalerMeanVariance,TimeSeriesScalerMinMax
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

def purity_score(y_true, y_pred):
    """Calculate purity score."""
    total_samples = len(y_true)
    cluster_counts = Counter(zip(y_pred, y_true))
    purity = sum([count for _, count in cluster_counts.items()]) / total_samples
    return purity


def cohesion_separation_score(X, labels, distance_matrix=None):
    """Calculate cohesion and separation scores from a distance matrix or original data."""
    if distance_matrix is not None:
        # Use precomputed distance matrix
        cohesion = np.mean([np.mean([distance_matrix[i, j] for j in range(len(labels)) if labels[j] == labels[i]]) for i in range(len(labels))])
        separation = np.mean([np.min([distance_matrix[i, j] for j in range(len(labels)) if labels[j] != labels[i]]) for i in range(len(labels))])
    else:
        # Calculate from original data
        cohesion = np.mean([np.mean([np.linalg.norm(x - X[labels == label], axis=1) for x in X[labels == label]]) for label in np.unique(labels)])
        separation = np.mean([np.min([np.linalg.norm(x - X[labels == other_label], axis=1) for other_label in np.unique(labels) if other_label != label]) for label in np.unique(labels)])

    return cohesion, separation

def get_distance_correlation(X):
    distance_matrix = np.zeros((len(X),len(X)))
    for j in range(len(X)):
        for i in range(len(X)):
            if(i == j):
                continue
            distance_matrix= dist_matrix = 1 - np.corrcoef(X[i].T)
    return distance_matrix

def get_distance_metrix_Frechet(X):
    distance_matrix = np.zeros((len(X),len(X)))
    for j in range(len(X)):
        for i in range(len(X)):
            if(i==j):
                continue
            distance_matrix[i,j] = frdist(X[i],X[j])
    return distance_matrix


import numpy as np
from collections import Counter

def weighted_majority_voting(label_sets, weights):
    """
    label_sets: list of arrays (each array contains cluster labels for each time series, from different scales)
    weights: list of floats (importance of each scale)
    
    Returns: final_labels (array of shape (n_samples,))
    """
    n_samples = len(label_sets[0])
    final_labels = np.zeros(n_samples, dtype=int)

    for i in range(n_samples):
        weighted_counts = Counter()
        for scale_idx, labels in enumerate(label_sets):
            weighted_counts[labels[i]] += weights[scale_idx]  # Add weighted vote
        
        final_labels[i] = max(weighted_counts, key=weighted_counts.get)  # Pick the most weighted label

    return final_labels




class CustomTimeSeriesCluster(BaseEstimator, ClusterMixin):
    def __init__(self, clusterer_model="KMeans",distance_metric = 'euclidean', nc=3, sakoe=5, gamma=1,init='k-means++',visualize=False):
        self.distance_metric = distance_metric
        self.clusterer_model = clusterer_model
        self.n_clusters = nc
        self.sakoe_chiba_radius = sakoe
        self.gamma = gamma
        self.model = None
        self._distance_matrix = None
        self.init = init
        self.visualize = visualize
        #self.visualizer_pca = Visualizer(method='pca')
        #self.visualizer_tsne = Visualizer(method='tsne')
        #self.visualizer_umap = Visualizer(method='umap')
        self.labels_ = None
        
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
        fig.savefig(f'umap_{self.clusterer_model}_{self.n_clusters}.png')
     


    def generate_scale_clusterings(self, X):
        all_labels = []
        multiscale = isinstance(X, tuple)
        
        if not multiscale:
            X = [X]
            multiscale_weights = [1]
        else:
            multiscale_weights, X = X[1], X[0]

        distance_matrices = []
        model = None

        for i, X_i in enumerate(X):
            distance_matrix_k = None

            if self.distance_metric in ['dtw', 'softdtw']:
                # Compute distance matrix only if needed
                if self.clusterer_model in ["hierarchical_dtw", "hdbscan"] or self.distance_metric == 'softdtw':
                    if self.distance_metric == 'dtw':
                        distance_matrix_k = cdist_dtw(X_i, X_i, sakoe_chiba_radius=self.sakoe_chiba_radius)
                    else:
                        distance_matrix_k = cdist_soft_dtw(X_i, X_i, gamma=self.gamma)

                    np.fill_diagonal(distance_matrix_k, 0)
                    distance_matrices.append(distance_matrix_k)

                if self.clusterer_model == "hierarchical_dtw":
                    model = AgglomerativeClustering(n_clusters=self.n_clusters, metric='precomputed', linkage='average')
                elif self.clusterer_model == "hdbscan":
                    model = HDBSCAN(min_cluster_size=self.n_clusters, metric='precomputed')
                else:
                    model = TimeSeriesKMeans(n_clusters=self.n_clusters, metric=self.distance_metric,
                                            metric_params={'sakoe_chiba_radius': self.sakoe_chiba_radius})

            elif self.distance_metric == 'euclidean':
                if self.clusterer_model == "KMeans":
                    model = TimeSeriesKMeans(n_clusters=self.n_clusters, metric="euclidean")
                elif self.clusterer_model == "KShape":
                    model = KShape(n_clusters=self.n_clusters)

            # Fit model
            if distance_matrix_k is not None:
                labels = model.fit_predict(distance_matrix_k)
            else:
                labels = model.fit_predict(X_i)

            all_labels.append(labels)

        # Aggregate results for multiscale clustering
        if multiscale:
            self.labels_ = weighted_majority_voting(all_labels, weights=multiscale_weights)
            if distance_matrices:
                self._distance_matrix = np.average(np.array(distance_matrices), axis=0, weights=multiscale_weights)
        else:
            self.labels_ = all_labels[0]
            if distance_matrices:
                self._distance_matrix = distance_matrices[0]

        

    def fit(self, X, y=None):
        
        # automatically checking if X is a list (and contains different scales)
        
        print(f"Fitting CustomTimeSeriesCluster using {self.clusterer_model}...")
        self.generate_scale_clusterings(X)
        if not hasattr(self, "labels_"):
            print("⚠️ Labels not set! Scoring might not be called.")
        else:
            print(f"✅ Labels set correctly: {set(self.labels_)}")
 
        if len(self.labels_)<290:
            print('labels not correct set')
        return self

    def score(self, X, y=None):
        if not hasattr(self, "labels_"):
            return -1
        cohesion = None
        separation = None
        # Calculate internal clustering metrics
        if self._distance_matrix is not None:
            #np.fill_diagonal(self._distance_matrix,0)

            davies_bouldin = davies_bouldin_score(self._distance_matrix, self.labels_)
            calinski_harabasz = calinski_harabasz_score(self._distance_matrix, self.labels_)
            
            assert np.diagonal(self._distance_matrix).sum()==0, f"wrong diagonal {np.diagonal(self._distance_matrix).sum()}"

            silhouette = silhouette_score(self._distance_matrix, self.labels_, metric="precomputed") if self._distance_matrix is not None else None
            cohesion, separation = cohesion_separation_score(X, self.labels_, distance_matrix=self._distance_matrix)


        else:
            davies_bouldin = davies_bouldin_score(X.reshape(X.shape[0], -1), self.labels_)
            calinski_harabasz = calinski_harabasz_score(X.reshape(X.shape[0], -1), self.labels_)
            silhouette = silhouette_score(X,self.labels_, metric='euclidean')
        # Calculate other clustering metrics

        #return silhouette
        return {
             "davies_bouldin": davies_bouldin,
             "calinski_harabasz": calinski_harabasz,
             "cohesion": cohesion,
             "separation": separation,
             "silhouette": silhouette
         }
