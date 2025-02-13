from sklearn.datasets import make_classification



import numpy as np
from tslearn.clustering import TimeSeriesKMeans
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin

from sklearn.base import BaseEstimator, ClusterMixin
import pywt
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
# Custom Transformer for Smoothing
class SmoothingTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, method="simple", ws=3,scales=None):
        self.method = method
        self.window_size = ws
        self.scales = scales
        self.multiscale = False
        if(scales is not None or type(ws)==list):
            self.multiscale = True
        


    
    def downsample_timeseries(self,X,scale_factor):
        """
        Downsamples the time series by averaging over windows of size `scale_factor`.
        """
        n_samples, n_timepoints, n_features = X.shape
        new_timepoints = int(n_timepoints / scale_factor)
        
        X_downsampled = np.zeros((n_samples, new_timepoints, n_features))
        
        for i in range(n_samples):
            for j in range(n_features):
                X_downsampled[i, :, j] = np.mean(X[i, :new_timepoints * scale_factor, j].reshape(-1, scale_factor), axis=1)
        
        return X_downsampled 
    
    
    def wavelet_transform_reconstruction(self,X, wavelet='db1'):
        """
        Apply Discrete Wavelet Transform, then reconstruct the time series back to the original length.
        
        Parameters:
        - X: The input time series data (shape: [n_samples, n_timepoints, n_features])
        
        Returns:
        - Reconstructed time series with the original length.
        """
        n_samples, n_timepoints, n_features = X.shape
        X_wavelet_reconstructed = np.zeros_like(X)  # Initialize array to hold the reconstructed data
        
        for i in range(n_samples):
            for j in range(n_features):
                # Apply DWT to decompose the signal
                coeffs = pywt.wavedec(X[i, :, j], wavelet)
                # Reconstruct the signal from the wavelet coefficients
                t = pywt.waverec(coeffs, wavelet)
                
                # If the reconstruction is longer than the original, truncate it
                if len(t) > n_timepoints:
                    X_wavelet_reconstructed[i, :, j] = t[:n_timepoints]
                # If the reconstruction is shorter, pad it to match the original length
                elif len(X_wavelet_reconstructed[i, :, j]) < n_timepoints:
                    padding_size = n_timepoints - len(t)
                    X_wavelet_reconstructed[i, :, j] = np.pad(t, (0, padding_size), 'constant')
                else:
                    X_wavelet_reconstructed[i,:,j] = t
        return X_wavelet_reconstructed
        

    def fit(self, X, y=None):
        return self
    
    
    def transform(self, X):
        weights = None
        if(self.scales is not None):
            X_arr = []
            for scale in self.scales:
                
               X_arr.append(self.downsample_timeseries(X,scale))
            weights =   inverse_variance_weights(X_arr)
            return (X_arr, weights)
        elif(type(self.window_size)==list):
            X_arr = []
            for ws in self.window_size:
                X_arr.append(self.transform_level(X,ws))
            weights = inverse_variance_weights(X_arr)
            return (X_arr, weights)
        else:
            return self.transform_level(X,self.window_size)

        
                
    def transform_level(self, X,ws):
        
        if self.method == "simple":  # Moving Average
            #return np.array([np.convolve(x, np.ones(self.window_size)/self.window_size, mode='same') for x in X])
            return np.array([np.convolve(X[i, :, k], np.ones(ws)/ws, mode='same') for i in range(X.shape[0]) for k in range(X.shape[2])]).reshape(X.shape)
        elif self.method == "sg":  # Savitzky-Golay Filter
            return np.array([savgol_filter(X[i, :, k], ws, polyorder=2) for i in range(X.shape[0]) for k in range(X.shape[2])]).reshape(X.shape)
    
        elif self.method == 'wavelet':
            return self.wavelet_transform_reconstruction(X)
            
        else:
            raise ValueError("Invalid smoothing method")

        
    