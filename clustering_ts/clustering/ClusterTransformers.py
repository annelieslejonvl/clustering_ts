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
    def __init__(self, method="KMeans", nc=3, sakoe=5, gamma=1,init='k-means++',visualize=False):
        self.method = method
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
        fig.savefig(f'umap_{self.method}_{self.n_clusters}.png')
        

    def fit(self, X, y=None):
        print(f"Fitting CustomTimeSeriesCluster using {self.method}...")
     
        if self.method == "KMeans":
            print("Using KMeans with Euclidean distance")
            self.model = TimeSeriesKMeans(n_clusters=self.n_clusters, metric="euclidean")
            self.labels_ = self.model.fit_predict(X)
            print(self.labels_[:2])

        elif self.method == "dtw":
            print("Computing DTW distance matrix...")
            self._distance_matrix = cdist_dtw(X, X, sakoe_chiba_radius=self.sakoe_chiba_radius)

            print("Using TimeSeriesKMeans with DTW distance")
            self.model = TimeSeriesKMeans(n_clusters=self.n_clusters, metric="dtw", init = self.init,
                                          metric_params={'sakoe_chiba_radius': self.sakoe_chiba_radius}, verbose=0)
            self.labels_ = self.model.fit_predict(X)

        elif self.method == "multiscale_dtw":
     
                # Store cluster labels for each scale
            all_labels = []
            distance_matrices = []
            multiscale_weights = X[1]
            X = X[0]
            for k in range(len(X)):
                X_scale = X[k]
                distance_matrix_k = cdist_dtw(X[k], X[k], sakoe_chiba_radius=self.sakoe_chiba_radius)
                # Apply TimeSeriesKMeans with DTW distance
                model = TimeSeriesKMeans(n_clusters=self.n_clusters, metric="dtw",
                                        metric_params={'sakoe_chiba_radius': self.sakoe_chiba_radius}, verbose=0)
                labels = model.fit_predict(X_scale)
                all_labels.append(labels)
                distance_matrices.append(distance_matrix_k)
            self._distance_matrix =np.average( np.array(distance_matrices),axis=0,weights = multiscale_weights)
            all_labels = np.array(all_labels)
            transposed = all_labels.T
            self.labels_  = weighted_majority_voting(all_labels, weights=multiscale_weights)
            print(f'nof labels multi: {len(self.labels_)}')
            if(self.visualize):
                self.visualize_scaled(X)
        elif self.method == "hierarchical_dtw":
            print("Computing DTW distance matrix...")
            self._distance_matrix = cdist_dtw(X, X, sakoe_chiba_radius=self.sakoe_chiba_radius)

            # Using Agglomerative Clustering with DTW distance
            print("Using AgglomerativeClustering with DTW distance")
            
            self.model = AgglomerativeClustering(n_clusters=self.n_clusters, metric="precomputed", linkage="average")
            self.labels_ = self.model.fit_predict(self._distance_matrix)
            
            

        elif self.method == "hdbscan":
            X_rescaled = TimeSeriesScalerMeanVariance().fit_transform(X)
            self._distance_matrix = cdist_dtw(X_rescaled, X_rescaled, sakoe_chiba_radius=self.sakoe_chiba_radius)
            np.fill_diagonal(self._distance_matrix,0)
            assert np.diagonal(self._distance_matrix).sum()==0, f"wrong diagonal {np.diagonal(self._distance_matrix).sum()}"
            self.model = HDBSCAN(min_cluster_size=self.n_clusters ,metric='precomputed')
            self.labels_ = self.model.fit_predict(self._distance_matrix)
            
        elif self.method == "softdtw":
            print("Computing Soft-DTW distance matrix...")
            self._distance_matrix = cdist_soft_dtw(X, X, gamma=self.gamma)
            np.fill_diagonal(self._distance_matrix,0)
            print("Using TimeSeriesKMeans with Soft-DTW distance")
            self.model = TimeSeriesKMeans(n_clusters=self.n_clusters, metric="softdtw")
            self.labels_ = self.model.fit_predict(X)
        elif self.method== 'KShape':
            # Shapelet extraction
            


            # Clustering on transformed data
            self.model = KShape(n_clusters=self.n_clusters)
            self.labels_= self.model.fit_predict(X)


        else:
            raise ValueError(f"Unknown method: {self.method}")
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
