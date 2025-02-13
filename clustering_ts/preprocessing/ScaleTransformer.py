import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from tslearn.preprocessing import TimeSeriesScalerMeanVariance,TimeSeriesScalerMinMax
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler,MinMaxScaler
from scipy.spatial.distance import mahalanobis
import pandas as pd
from sklearn.manifold import TSNE
import umap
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


class ScalingTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, scper=True, scac=True, reduction_method=False, ncomp=None):
        """
        Custom Scaling Transformer for multivariate time series.
        :param scaling_per_community: Normalize each community separately.
        :param scaling_across_community: Normalize all communities together.
        :param use_pca: Apply PCA-based scaling to remove correlation effects.
        """
        self.scaling_per_community = scper
        self.scaling_across_community = scac
        self.reduction_method = reduction_method
        self.scaler_per_community = None
        self.scaler_across_community = None
        self.pca = None
        self.X_transformed = None
        self.n_components = ncomp
        self.weights = None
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

    def fit_i(self, X, y=None): 
        if(len(X.shape)==1):
            X = np.expand_dims(X,axis=1)       
        for i in range(X.shape[0]):
            X[i] = self.remove_outliers(X[i])
        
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
            X_scaled = X
        if self.scaling_across_community is not False:
            if(self.scaling_across_community=='zscore'):
                self.scaler_across_community = TimeSeriesScalerMeanVariance()
            elif(self.scaling_across_community=='minmax'):
                self.scaler_across_community=TimeSeriesScalerMinMax()
            
            if(self.scaler_across_community is not False):
                X_reshaped = self.scaler_across_community.fit_transform(X_scaled.reshape(-1, X_scaled.shape[-1])).reshape(X.shape)
            X_reshaped = X_reshaped.reshape(X.shape)
        
        else:
            X_reshaped = X_scaled

        if self.reduction_method is not False:
            if(self.reduction_method == 'pca'):
                self.reducer = PCA(n_components= self.n_components)
            elif(self.reduction_method == 'umap'):
                self.reducer = umap.UMAP(n_components = self.n_components)
            elif(self.reduction_method=='tsne'):
                self.reducer= TSNE(n_components=self.n_components)

            if(self.n_components is None):
                X_pca = np.zeros((X.shape[0], X.shape[1], 11))
            else:
                X_pca = np.zeros((X.shape[0], X.shape[1], self.n_components))

            X_reshaped_for_pca = X_reshaped.reshape(-1, X.shape[2])  # Flatten time and community dimensions for PCA

            X_pca = self.reducer.fit_transform(X_reshaped_for_pca)
            #explained_variance = self.reducer.explained_variance_ratio_
            #cumulative_variance = np.cumsum(explained_variance)
            #print(cumulative_variance)
            X_transformed = X_pca.reshape(X.shape[0],X.shape[1],-1)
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
        if(self.weights is not None):
            return (self.X_transformed,self.weights)
        else:
            return self.X_transformed
