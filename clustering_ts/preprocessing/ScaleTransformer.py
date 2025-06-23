import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from tslearn.preprocessing import TimeSeriesScalerMeanVariance,TimeSeriesScalerMinMax
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from scipy.spatial.distance import mahalanobis
import pandas as pd
from sklearn.manifold import TSNE, SpectralEmbedding
from sklearn.metrics import pairwise_distances
import tsfresh
import umap
from tsfresh.utilities.dataframe_functions import impute
from tsfresh.feature_extraction import EfficientFCParameters
import os 
import pathlib
def inverse_variance_weights(multiscale_data):
    """
    Compute inverse variance weights for different scales.
    
    Parameters:
        multiscale_data (list of np.array): List of time series at different scales.
        
    Returns:
        np.array: Weights for each scale.
    """
    variances = np.array([np.var(scale,axis=1).mean() for scale in multiscale_data])
    weights = 1 / (variances + 1e-8)  # Add small value to avoid division by zero
    return weights / np.sum(weights)  # Normalize so they sum to 1


def convert_X_df(data):
    records = []
    for gemeente_id in range(data.shape[0]):
        for tijd in range(data.shape[1]):
            row = {'id': gemeente_id, 'time': tijd}
            for var_id in range(data.shape[2]):
                row[f'var_{var_id}'] = data[gemeente_id, tijd, var_id]
            records.append(row)
    df_long = pd.DataFrame.from_records(records)
    return df_long




class ScalingTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, scper=False, scac=False, reduction=False, ncomp=None, fsext =False,  scglobal=False,scfeature=False, scmetric='euclidean', scnei= 15, scdist=0.1, savefn = None):
        """
        Custom Scaling Transformer for multivariate time series.
        :param scaling_per_community: Normalize each community separately.
        :param scaling_across_community: Normalize all communities together.
        :param use_pca: Apply PCA-based scaling to remove correlation effects.
        """
        self.scaling_per_community = scper
        self.scaling_across_community = scac
        self.reduction_method = reduction
        self.scaler_per_community = None
        self.scaler_across_community = None
        self.pca = None
        self.X_transformed = None
        self.n_components = ncomp
   
        self.scaling_global = scglobal
        self.scfeature = scfeature
        self.factors = []
        self.feature_importance = None
        self.metric = scmetric
        self.X_scaled = None
        self.neighbors = scnei
        self.min_dist = scdist
        self.fsextract = bool(fsext)
        self.savefn = pathlib.Path(savefn) if(savefn is not None) else savefn

    def set_savefn(self, savefn):
        self.savefn = pathlib.Path(savefn)
    def remove_outliers_rolling(self, X_i):
        rolling_mean = pd.DataFrame(X_i).rolling(window=5, min_periods=1,axis=0).mean()
        rolling_std = pd.DataFrame(X_i).rolling(window=5, min_periods=1,axis=0).std()
        outlier_idx = np.unique(np.where(abs(X_i - rolling_mean) > 3 * rolling_std)[0])
        X_i[outlier_idx,:] = np.nan
        X_i = pd.DataFrame(X_i).interpolate(method='polynomial', order=2).bfill(axis=0).ffill(axis=0).values
        return X_i
    
    def remove_outliers(self, X_i):
        outlier_idx = np.unique(np.where(abs(X_i - X_i.mean(axis=0)) > (3 * X_i.std(axis=0)))[0])
        X_i[outlier_idx,:] = np.nan
        X_i = pd.DataFrame(X_i).ffill(axis=0).values
        nof_nans = np.isnan(X_i).sum()
        if(nof_nans>0):
            X_i = pd.DataFrame(X_i).bfill(axis=0).values
        return X_i
    
    # 4. Winsorizing per feature via IQR
    def winsorize_iqr(self,X, lower_quantile=0.01, upper_quantile=0.99):
        
        q_low = np.quantile(X,lower_quantile,axis=0)
        q_high = np.quantile(X,upper_quantile,axis=0)
        X_winsorized = np.clip(X, q_low, q_high)
        return X_winsorized        
    
    def get_feature_importance(self,reducer,X):
        if(self.reduction_method=='pca'):
                    # Compute feature importance by weighting loadings with explained variance
            feature_importance = np.abs(reducer.components_) * reducer.explained_variance_ratio_.reshape(-1, 1)

            # Aggregate importance across PCs
            feature_importance = feature_importance.sum(axis=0)
        else:
            original_embedding = reducer.fit_transform(X)
            original_distance = pairwise_distances(original_embedding, metric=self.metric).mean()

            importance_scores = []
            for i in range(X.shape[1]):
                shuffled_X = X.copy()
                scores = []
                for _ in range(10):
                    np.random.shuffle(shuffled_X[:, i])  # Shuffle one feature
                    shuffled_embedding = reducer.fit_transform(shuffled_X)
                    shuffled_distance = pairwise_distances(shuffled_embedding, metric=self.metric).mean()
                    scores.append(abs(original_distance - shuffled_distance))
                
                importance_scores.append(np.mean(scores))
            feature_importance = np.array(importance_scores)

        # Convert to DataFrame for readability
        importance_df = pd.DataFrame({"Feature": [f"Feature {i}" for i in range(X.shape[1])],
                                    "Importance": feature_importance})
        
        return importance_df

    def fit_i(self, X, y=None):    
        if(len(X.shape)==1):
            X = np.expand_dims(X,axis=1)       
        #for i in range(X.shape[0]):
        #    X[i] = self.remove_outliers(X[i])
        self.X_scaled = X 
        X_winsorized = None
        if(self.fsextract is not False):
            df_long = convert_X_df(X)
            feature_fn =self.savefn.parent/'features'/f'{self.savefn.name}.csv'

            if (not os.path.exists(feature_fn )):
                features = tsfresh.extract_features(df_long,
                                                    column_id='id',
                                                    column_sort='time',
                                                    impute_function=impute , default_fc_parameters=EfficientFCParameters() # vult automatisch ontbrekende waarden op
                                                    )
                
                features.to_csv(str(feature_fn))
            else:
                features = pd.read_csv(str(feature_fn))


            features_cleaned = features.replace([np.inf, -np.inf], np.nan).dropna(axis=1)

            X_winsorized = np.expand_dims(self.winsorize_iqr(features_cleaned).values,axis=2)
            self.X_scaled = X_winsorized
            X_scaled = X_winsorized


        if(self.scfeature is not False):
            scaler = StandardScaler()
            data_reshaped = X.reshape(-1, X.shape[-1])
            scaled_data =scaler.fit_transform(data_reshaped)
            
            #scaled_data = np.array([scaler.fit_transform(sample) for sample in X])  # Scales each time series per feature
            X_reshaped = scaled_data.reshape(X.shape)
            self.X_scaled = X_reshaped 

        elif self.scaling_global is not False:
            X_scaled = X.reshape(-1, X.shape[2])  # Shape (n_samples * n_timepoints, n_features)
            self.scaler_global = StandardScaler()
            self.scaler_global.fit(X_scaled)  # Fit on all data
            X_reshaped = self.scaler_global.transform(X_scaled).reshape(X.shape)
        else:    
            if self.scaling_per_community is not False:
                if(self.scaling_per_community=='zscore'):
                    self.scaler_per_community = [StandardScaler() for _ in range(X.shape[0])]
                    X_scaled = np.zeros(X.shape)
                    for i in range(X.shape[0]):
                        Xs = self.scaler_per_community[i].fit_transform(X[i])
                        if(len(Xs.shape) !=len( X_scaled[i].shape)):
                            X_scaled[i] = Xs.squeeze()
                        else:
                            X_scaled[i] = Xs
                elif(self.scaling_per_community=='minmax'):
                    X_scaled = np.zeros(X.shape)
                    self.scaler_per_community = [MinMaxScaler() for _ in range(X.shape[0])]
                    for i in range(X.shape[0]):
                        Xs = self.scaler_per_community[i].fit_transform(X[i])
                        if(len(Xs.shape) != X_scaled[i].shape):
                            X_scaled[i] = Xs.squeeze()
                        else:
                            X_scaled[i] = Xs
            else:
                if(X_winsorized is None):
                    X_scaled = X
            if self.scaling_across_community is not False:
                if(self.scaling_across_community=='zscore'):
                    self.scaler_across_community = TimeSeriesScalerMeanVariance()
                elif(self.scaling_across_community=='minmax'):
                    self.scaler_across_community=TimeSeriesScalerMinMax()
                
                if(self.scaler_across_community is not False):
                    X_reshaped=self.scaler_across_community.fit_transform(X_scaled)
                X_reshaped = X_reshaped.reshape(X.shape)
            
            else:
                X_reshaped = X_scaled

        if self.reduction_method is not False:
            if(self.reduction_method == 'pca'):
                self.reducer = PCA(n_components= self.n_components)
                
            elif(self.reduction_method == 'umap'):
                self.reducer = umap.UMAP(n_neighbors=self.neighbors, metric= self.metric, min_dist = self.min_dist, n_components = self.n_components)
            elif(self.reduction_method=='tsne'):
                self.reducer= TSNE(n_components=self.n_components)
            elif(self.reduction_method=='spectral'):
                
                self.reducer = SpectralEmbedding(n_components=self.n_components, affinity='precomputed', random_state=42)
                
                similarity = np.exp(-X / X.std())
                X_transformed = self.reducer.fit_transform(similarity).reshape(X.shape[0], X.shape[1],-1)
                return X_transformed

            if(self.n_components is None):
                X_pca = np.zeros((X.shape[0], X.shape[1], 11))
            else:
                X_pca = np.zeros((X.shape[0], X.shape[1], self.n_components))

            X_reshaped_for_pca = X_reshaped.squeeze().reshape(-1, self.X_scaled.squeeze().shape[-1])
            if(hasattr(self,'reducer')):
                

                X_pca = self.reducer.fit_transform(X_reshaped_for_pca)
            else:
                X_pca = X_reshaped_for_pca
            if(self.reduction_method=='pca' ):    
                if(self.reduction_method=='pca'):
                    explained_variance = self.reducer.explained_variance_ratio_
                    cumulative_variance = np.cumsum(explained_variance)
                    print(cumulative_variance)
                self.feature_importance = self.get_feature_importance(self.reducer, X_reshaped_for_pca)
                
                
            if(self.X_scaled.shape[-1]>1):
                X_transformed = X_pca.reshape(X.shape[0],X.shape[1],-1)
            else:
                X_transformed = X_pca
        else:
            X_transformed = X_reshaped

        

        return X_transformed
    
    def fit(self,X,y  = None):
        
        if(type(X) is not list and type(X) is not tuple):
            self.X_transformed = self.fit_i(X)
            
        else:
            if(type(X)==tuple):
                self.weights = X[1]
                X = X[0]
            else:
                self.weights = inverse_variance_weights(X)
            X_arr = []
            for k in range(len(X)) :
                X_arr.append(self.fit_i(X[k]))
            self.X_transformed = X_arr
        return self 

    def transform(self, X):
        if(type(X)==list or type(X)==tuple):
            return (self.X_transformed,self.weights)
        else:
            return self.X_transformed
