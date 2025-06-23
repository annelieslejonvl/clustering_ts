from sklearn.base import BaseEstimator, ClusterMixin
from hdbscan import HDBSCAN
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering, SpectralClustering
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
from hmmlearn import hmm
from sklearn.preprocessing import StandardScaler
from sklearn.mixture import GaussianMixture
import scipy.cluster.hierarchy as sch
from scipy.cluster.hierarchy import inconsistent
from clustering_ts.clustering.metrics import TimeSeriesDistanceCalculator
from sklearn.preprocessing import MinMaxScaler
from minisom import MiniSom 
from scipy.special import boxcox1p
from scipy.stats import boxcox
from sklearn.neighbors import kneighbors_graph
from sklearn.cluster import KMeans
from sklearn.manifold import SpectralEmbedding
from haversine import haversine, Unit

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, RepeatVector
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ReduceLROnPlateau
import tensorflow as tf
import sklearn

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


import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Generate dummy time series data
n_samples = 300
n_timepoints = 13
n_features = 10
X = np.random.rand(n_samples, n_timepoints, n_features).astype(np.float32)


# Definieer LSTM-autoencoder via subclassing API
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

        # Step 2: Compute sigma if not given
        if sigma is None:
            sigma = np.median(self._distance_matrix)

        # Step 3: RBF kernel
        print("Converting to RBF affinity...")
        full_affinity = np.exp(-self._distance_matrix**2 / (2 * sigma**2))

        # Step 4: Apply k-NN sparsification (symmetric)
        print("Applying k-nearest neighbors...")
        knn_graph = kneighbors_graph(self._distance_matrix, n_neighbors=k, mode='connectivity', metric='precomputed')
        knn_affinity = knn_graph.toarray()
        affinity_matrix = np.multiply(full_affinity, (knn_affinity + knn_affinity.T > 0))  # symmetrize

        return affinity_matrix
        

        

    def fit(self, X, y=None):
        print(f"Fitting CustomTimeSeriesCluster using {self.method}...")
     

        if (len(X.shape)==2):
                self._distance_matrix=None
                if(self.method=='KMeans'):
                    self.model = KMeans(n_clusters=self.n_clusters,random_state=42)
                    self.labels_ = self.model.fit_predict(X)
                return self
                
        else:

            
            if(self.method!= "KMeans"):
                

                self._distance_matrix = self.Distance_Calculator.calculate_distance(X)
            if('autoencoder' in self.method):
                # Check if X is a 3D array (n_samples, n_timepoints, n_features)
                if len(X.shape) != 3:
                    raise ValueError("Input data X must be a 3D array with shape (n_samples, n_timepoints, n_features).")
                
                autoencoder = LSTMAutoencoder(self.latent_dim ,n_timepoints=X.shape[1], n_features=X.shape[2])
                optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
                autoencoder.compile(optimizer=optimizer, loss='mse')
                reduce_lr = ReduceLROnPlateau(monitor='loss', factor=0.5,
                                patience=5, min_lr=1e-8, verbose=1)

                # Train the autoencoder
                autoencoder.fit(X, X, epochs=100, batch_size=32, verbose=1, callbacks=[reduce_lr])

                # Extract latent representations
                latent_representations = autoencoder.encode(X).numpy()
                self.model = sklearn.cluster.KMeans(n_clusters=self.n_clusters, random_state=42)    
                self.labels_ = self.model.fit_predict(latent_representations)
            elif self.method == "KMeans":
                print("Using KMeans with Euclidean distance")
                if(self.metric == 'euclidean'):
                    self.model = TimeSeriesKMeans(n_clusters=self.n_clusters, metric=self.metric,  max_iter = 100, random_state=42)
                elif(self.metric=='dtw' or self.metric=='softdtw'):
                    self.model = TimeSeriesKMeans(n_clusters=self.n_clusters, metric=self.metric, init = self.init, max_iter = 100, random_state=42,
                                    metric_params={'sakoe_chiba_radius': self.sakoe_chiba_radius}, verbose=0)
                self.labels_ = self.model.fit_predict(X)
                print(self.labels_[:2])

        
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
                                            metric_params={'sakoe_chiba_radius': self.sakoe_chiba_radius}, verbose=0,  max_iter = 100, random_state=42)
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
            elif self.method == "hiearchical":

                
                linked = sch.linkage(self._distance_matrix, method="complete")

                thresholds = np.linspace(5, np.percentile(self._distance_matrix,95), 5)  # Adjust based on your data
                best_threshold = None
            
                for t in thresholds:
                    clustering = AgglomerativeClustering(n_clusters=None, distance_threshold=t, metric="precomputed", linkage="complete")
                    labels = clustering.fit_predict(self._distance_matrix)
                    if 3 <= len(set(labels)) <= 5:  # Desired number of clusters
                        best_threshold = t
                        break
            
            
                print(f'threshold:{best_threshold}')
                # Using Agglomerative Clustering with DTW distance
                print("Using AgglomerativeClustering with DTW distance")
                
                self.model = AgglomerativeClustering(distance_threshold=best_threshold, n_clusters=None,metric="precomputed", linkage="complete")
                self.labels_ = self.model.fit_predict(self._distance_matrix)
                
                

            elif self.method == "hdbscan":
                #self._distance_matrix = MinMaxScaler().fit_transform(self._distance_matrix)
                
                
                
                # Check for NaNs or invalid data
                print("NaNs in distance matrix:", np.isnan(self._distance_matrix).sum())
                
                # Apply Box-Cox transformation to non-diagonal elements
                

                np.fill_diagonal(self._distance_matrix, 0.0)
                #self._distance_matrix = self.Distance_Calculator.apply_power_transform(self._distance_matrix)

                threshold = np.quantile(self._distance_matrix, 0.99)
                mask = np.percentile(self._distance_matrix, 95, axis=1) < threshold

                D_filtered = self._distance_matrix[np.ix_(mask, mask)]
                
                similarity = 1 - D_filtered / np.max(D_filtered)

                # Spectral embedding
                embedding = SpectralEmbedding(n_components=2, affinity='precomputed')
                embedded_data = embedding.fit_transform(similarity)

                

                print(D_filtered[:5,:5])
                print(f"D_filtered shape: {D_filtered.shape}")
                print("NaNs in D_filtered:", np.isnan(D_filtered).sum())

                min_sizes = np.arange(int(np.max([int(np.quantile(D_filtered, 0.05)), 10])), 
                                    int(np.max([np.quantile(D_filtered, 0.90), 45])), 
                                    2, dtype=int)

                best_size = None
                quality = 0
                best_eps = 0
                best_frac_samples = 1

                for frac_samples in [1.0, 1.2, 1.5]:
                    for eps_val in [0.05, 0.1, 0.2, 0.3, 0.5]:
                        for ms in min_sizes:
                            clusterer = HDBSCAN(min_cluster_size=ms, 
                                                min_samples=int(frac_samples * ms), 
                                                cluster_selection_epsilon=eps_val, 
                                                metric='precomputed')
                            clusterer.fit(D_filtered)

                            # Check if clusters were found
                            if len(np.unique(clusterer.labels_)) > 1:
                                if hasattr(clusterer, 'cluster_persistence_'):
                                    c_quality = np.mean(clusterer.cluster_persistence_)
                                    if np.isnan(c_quality):
                                        print(f"NaN persistence for min_cluster_size={ms}, eps_val={eps_val}")
                                        continue
                                    if c_quality > quality:
                                        quality = c_quality
                                        best_size = ms
                                        best_eps = eps_val
                                        best_frac_samples = frac_samples
                            else:
                                print(f"No clusters found for min_cluster_size={ms}, eps_val={eps_val}")

                if best_size is None:
                    print("No good clustering found")
                    
                    self. model = HDBSCAN(min_cluster_size=10)

                else:
                    self.model = HDBSCAN(min_cluster_size=best_size, 
                                        min_samples=int(best_frac_samples * best_size), 
                                        cluster_selection_epsilon=best_eps, 
                                        metric='precomputed', 
                                        random_state=42)

                labels = np.full(self._distance_matrix.shape[0], -1)
                kept_indices = np.where(mask)[0]
                labels[kept_indices] = self.model.fit_predict(embedded_data)
                self.labels_ = labels
        
            elif self.method== 'KShape':
                # Shapelet extraction
                


                # Clustering on transformed data
                self.model = KShape(n_clusters=self.n_clusters)
                self.labels_= self.model.fit_predict(X)
            elif self.method =="gmm":
                self.model = GaussianMixture(n_components=self.n_clusters, covariance_type="full", random_state=42)
                data_reshaped = X.reshape(X.shape[0], -1)  # (n_samples, n_time * n_features)

                self.labels_=self.model.fit_predict(data_reshaped)
                print(len(self.labels_))
            elif self.method =="spectral":
                affinity_matrix = self.compute_affinity_matrix_distance()
                self.model = SpectralClustering(n_clusters=self.n_clusters, affinity='precomputed', random_state=42)
                
                self.labels_ = self.model.fit_predict(affinity_matrix)
            elif self.method=="spectralg":
                affinity_matrix = self.compute_affinity_matrix_distance()
                self.labels_ = self.laplacian_regularized_kmeans(affinity_matrix, spatial_graph=None)
            
            elif self.method== 'som':
                # Start with an approximation: sqrt of the number of clusters
                grid_size = 3# For example, for best_k = 10, grid_size = 3
                print(self.n_clusters)
                # Use a 3x3 grid for this case (you can experiment with larger grids like 5x5 or 10x10)
                data_reduced = X.reshape(X.shape[0],-1)
                # Random initialization of weights and training
                som = MiniSom(x=grid_size, y=grid_size, input_len=data_reduced.shape[1], sigma=0.3, learning_rate=0.1)
                som = self.train_som(X=X, som=som, data=data_reduced, initial_learning_rate=0.1, initial_sigma=0.3,max_epochs=500,tolerance=1e-4)
                som.random_weights_init(data_reduced)
                som.train_random(data_reduced, 1000)
                n_rows, n_cols = som.get_weights().shape[:2]  # Grid dimensions

                self.labels_ = [som.winner(sample) for sample in data_reduced]
                self.labels_ = np.array([x * n_cols + y for x, y in self.labels_])


            else:
                raise ValueError(f"Unknown method: {self.method}")
            if not hasattr(self, "labels_"):
                print("⚠️ Labels not set! Scoring might not be called.")
            else:
                print(f"✅ Labels set correctly: {set(self.labels_)}")
    
            if len(self.labels_)<280:
                print('labels not correct set')
            return self

    def train_som(self,X, som,data,initial_learning_rate,initial_sigma, max_epochs,tolerance):
        # Early stopping based on quantization error
        prev_q_error = np.inf
        for epoch in range(max_epochs):
            som.train_random(data, 1)  # Train with 1 iteration per epoch
            q_error = som.quantization_error(data)
            if abs(prev_q_error - q_error) < tolerance:
                print(f"Early stopping at epoch {epoch} with Q-error: {q_error}")
                break
            prev_q_error = q_error
            
            # Steep decay for learning rate and sigma to prevent divergence
            learning_rate = initial_learning_rate * (1 - epoch / max_epochs)**3  # Steeper decay
            sigma = initial_sigma * (1 - epoch / max_epochs)**3  # Steeper decay
            som.learning_rate = learning_rate
            som.sigma = sigma
            n_rows, n_cols = som.get_weights().shape[:2]  # Grid dimensions

            self.labels_ = [som.winner(sample) for sample in data]
            self.labels_ = np.array([x * n_cols + y for x, y in self.labels_])
            score= self.score(X, self.labels_)
            print(f"error at epoch {epoch}: {q_error} score:{score}")

            # Decay learning rate and sigma
            
            #learning_rate = initial_learning_rate * (1 - epoch / max_epochs)
            #sigma = initial_sigma * (1 - epoch / max_epochs)
            #som.learning_rate = learning_rate
            #som.sigma = sigma
        return som 

    
    def score(self, X, y=None, recalculate = False):
        if not hasattr(self, "labels_"):
            return -1
        cohesion = None
        separation = None
        davies_bouldin = None
        silhouette= None
        calinski_harabasz = None
        if(len(X.shape)==2):
            silhouette = silhouette_score(X,self.labels_)
            davies_bouldin = davies_bouldin_score(X,self.labels_)
            recalculate=False
        if(recalculate==True):
            distance_matrix = self.Distance_Calculator.calculate_distance(X)
        else:
            distance_matrix = self._distance_matrix
        
        # Calculate internal clustering metrics
        if self._distance_matrix is not None or distance_matrix is not None:
            #np.fill_diagonal(self._distance_matrix,0)
            try:
                davies_bouldin = davies_bouldin_score(distance_matrix, self.labels_)
            except:
                davies_bouldin=0
            try:    
                calinski_harabasz = calinski_harabasz_score(distance_matrix, self.labels_)
            except:
                calinski_harabasz=0
            #assert np.diagonal(self._distance_matrix).sum()==0, f"wrong diagonal {np.diagonal(self._distance_matrix).sum()}"
            try:
                silhouette = silhouette_score(distance_matrix, self.labels_, metric="precomputed") if distance_matrix is not None else None
            except:
                silhouette=0
            try:
                cohesion, separation = cohesion_separation_score(X, self.labels_, distance_matrix=distance_matrix)
            except:
                cohesion=0
                separation=0


        else:
            if(len(np.unique(self.labels_))>1):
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


class HMMClusterer(CustomTimeSeriesCluster):
    
    def __init__(self, method="HMM_KMeans", nc=3, sakoe=5, gamma=1, init='k-means++', visualize=False,extractionmethod='log',numhidden=4):
        super().__init__(method, nc, sakoe, gamma, init, visualize)
        self.num_samples = 0
        self.extraction_method = extractionmethod
        self.method =method.split('_')[1]
        self.num_hidden = numhidden
        self.hmm_model = None
        
    
    
    def extract_features(self, X):
            if(self.extraction_method=='log'):
                hmm_features = np.array([self.hmm_model.score(sample) for sample in X])  # Shape: (589,)
                hmm_features = hmm_features.reshape(-1, 1)  # Reshape for clustering
            else:
                hmm_features = np.array([self.hmm_model.predict_proba(sample).mean(axis=0) for sample in X])  # Shape: (589, num_hidden_states)
            return hmm_features

    
    
    # def fit(self,X,y=None):

    #     # Define HMM parameters
    #     num_hidden_states = self.num_hidden
    #     self.hmm_models = []
    #     self.num_samples = X.shape[0]
    #     for i in range(self.num_samples):
    #         kmeans 
    #         model = hmm.GaussianHMM(n_components=num_hidden_states, covariance_type="full", n_iter=100, random_state=42)
    #         model.fit(X[i])  # Train HMM on one time series
    #         self.hmm_models.append(model)
    #     features = self.extract_features(X)
    #     super().fit(features)
        
    def fit(self, X, y= None):
        num_hidden_states = self.num_hidden
        self.num_samples = X.shape[0]
        num_features = X.shape[-1]
        scaler = StandardScaler()
        flattened_data = X.reshape(-1, num_features)  # Shape: (589*40, 4)
        flattened_data = scaler.fit_transform(flattened_data)

        # Reshape back to (samples, time, features)
        data = flattened_data.reshape(X.shape)
                # Flatten data for training HMM (Stack all time series)

        # Use KMeans to initialize HMM means
        kmeans = KMeans(n_clusters=num_hidden_states, random_state=42, n_init=10,init='k-means++')
        kmeans.fit(flattened_data)

        # Train a global HMM
        global_hmm = hmm.GaussianHMM(n_components=num_hidden_states, covariance_type="full", n_iter=200, random_state=42,init_params="")
        global_hmm.startprob_ = np.ones(num_hidden_states) / num_hidden_states  # Uniform start probabilities
        global_hmm.transmat_ = np.ones((num_hidden_states, num_hidden_states)) / num_hidden_states  # Uniform transitions
        global_hmm.means_ = kmeans.cluster_centers_  # Initialize means with KMeans
        global_hmm.covars_ = np.tile(np.cov(flattened_data.T), (num_hidden_states, 1, 1))  # Set covariance

        # Fit HMM on all time series
        try:
            global_hmm.fit(flattened_data)
        except:
            print('clustering Failed')
            self.labels_ = np.zeros(X.shape[0])
            self.labels_[0] = 1
            return self
        self.hmm_model = global_hmm
        features = self.extract_features(data)
        if(self.method=='KMeans'):
            self.model = KMeans(n_clusters=self.n_clusters, random_state=42)
        elif(self.method=='dbscan'):
            self.model = DBSCAN()
        elif(self.method=='gmm'):
            self.model = GaussianMixture(n_components = self.n_clusters)
        self.labels_ = self.model.fit_predict(features)



        

            




    # def extract_features(self, X):
    #     if(self.extraction_method=='log'):
    #         hmm_features = np.zeros((self.num_samples, self.num_samples))

    #         for i, model in enumerate(self.hmm_models):
    #             for j in range(self.num_samples):
    #                 hmm_features[i, j] = model.score(X[j])  # Log-likelihood of j-th time series under i-th HMM
    #     else:
    #         hmm_features = np.array([model.transmat_.flatten() for model in self.hmm_models])
    #     return hmm_features
