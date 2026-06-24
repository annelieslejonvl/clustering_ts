import pandas as pd
import numpy as np
import os

basedir = "../"


def inverse_variance_weights(multiscale_data):
    variances = np.array([np.var(scale, axis=1).mean() for scale in multiscale_data])
    weights = 1 / (variances + 1e-8)
    return weights / np.sum(weights)
algo_mapping = {'KMeans':'kmeans', 'spectral':'hdbscan', 'hdbscan':'hdbscan'}
smoothing_features = ['method', 'ws']
scaling_features = ['scfeature', 'fsext','reduction','ncomp']


def extract_bestscores(algo, metric, features, **kwargs):
    reduction = kwargs.get('reduction', 'pca')
    smmethod  = kwargs.get('smwmethod', 'sg')
    smws = kwargs.get('smws', 5)
    res_df_smooth = pd.read_csv(f'../{algo}{metric}_{features}/scores/smooth_results_{algo_mapping[algo]}.csv', names=['davies','calinski', 'cohesion','separation','silhouette','name'])
    res_df_smooth = res_df_smooth.sort_values('silhouette', ascending=False)
    res_df_original = pd.read_csv(f'../{algo}{metric}_{features}/scores/results_{algo_mapping[algo]}.csv', names=['davies','calinski', 'cohesion','separation','silhouette','name'])

    return res_df_smooth.name.values[0]


def extract_datadir(config,features_sel):
    algorithm = config.split('_')[0]
    metric= config.split('_')[1]
    datadir = os.path.join(basedir, f"{algorithm}{metric}_{features_sel}")
    return datadir, algorithm, metric


def process_input_file(input_file):
    X = np.loadtxt(input_file,delimiter=',')
    nr_timeseries = X.shape[0]
    nof_points = 13
    
    X = np.reshape(X,(nr_timeseries, nof_points, -1))
    X[np.isnan(X)] = 0
    nof_features = X.shape[-1]
    return X

def extract_fp_list(filepath, features):
    feature_dict = {}
    for feature in features:
        if(feature in filepath):
            part = filepath.split(feature)[1].split('=')[1]
            if('_' in part):
                val = part.split('_')[0]
                
                feature_dict[feature] = val
            else:
                val = part.split('.')[0]
            try:
                val = int(val)
            except:
                pass
            feature_dict[feature] = val
    return feature_dict


def extract_features(filepath):
    smoothing_param_dict = extract_fp_list(filepath,smoothing_features)
    scaling_param_dict = extract_fp_list(filepath,scaling_features)
    return smoothing_param_dict, scaling_param_dict
    


    