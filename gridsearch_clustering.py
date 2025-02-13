def warn(*args, **kwargs):
    pass
import warnings
warnings.warn = warn

from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


from tslearn.neighbors import KNeighborsTimeSeriesClassifier
from tslearn.preprocessing import TimeSeriesScalerMinMax, TimeSeriesScalerMeanVariance
from tslearn.datasets import CachedDatasets

from sklearn.model_selection import GridSearchCV, StratifiedKFold, ShuffleSplit
from sklearn.pipeline import Pipeline

import numpy as np

import matplotlib.pyplot as plt


import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, Normalizer
from sklearn.cluster import KMeans, DBSCAN
from tslearn.clustering import TimeSeriesKMeans
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GridSearchCV

from sklearn.base import BaseEstimator, ClusterMixin
from tslearn.clustering import TimeSeriesKMeans
from tslearn.metrics import cdist_dtw
from sklearn.metrics import silhouette_score
from clustering_ts.clustering.ClusterTransformers import  CustomTimeSeriesCluster
from clustering_ts.preprocessing.ScaleTransformer import ScalingTransformer

from clustering_ts.preprocessing.SmoothingTransformer import SmoothingTransformer
import sklearn.exceptions
import os
os.environ["PYTHONPATH"] = os.path.dirname(sklearn.exceptions.__file__)
os.environ["PYTHONWARNINGS"] = "ignore:: FutureWarning"
import time
import yaml
import argparse
import itertools
# Suppress FutureWarning messages

import pandas as pd
            





from sklearn.metrics import make_scorer

# Custom scoring function to use the `.score()` method of the estimator
def clustering_scorer(estimator, X, y=None):
    print(X.shape)
    print("scoring method")
    print(f"Scoring called! X.shape = {X.shape}")
    print(f"estimator: {estimator}")
    score = estimator.score(X)
    print(f"Score: {score}")
    return score

def build_param_grid_from_yaml(params):
    params_grid = {}
    for k,v in params.items():
        obj_name = f"{k}__"
        for el in v:
            for el_k, el_v in el.items():
                params_grid[obj_name+el_k] = el_v
    return [params_grid]




def process_input_file(input_file):
    X = np.loadtxt(input_file,delimiter=',')
    nr_timeseries = 293
    nof_points = 33
    
    X = np.reshape(X,(nr_timeseries, nof_points, -1))
    nof_features = X.shape[-1]
    return X
    
    
def create_out_fn(param_grid):
    fn = ""
    for k,v in param_grid.items():
        v_n = v
        k_n = k
        k_n = k_n.replace('_','')
        
        if(type(v_n)==list):
            v_n = ('-').join(str(e) for e in v_n)
        fn += f'{k_n}_{v_n}'
    return fn
    
    
# Convert the list of dicts to a dictionary of lists for easier combination generation
def convert_list_of_dicts_to_dict(param_list):
    result = {}
    for param_dict in param_list:
        for key, value in param_dict.items():
            if key not in result:
                result[key] = value
            else:
                result[key].extend(value)
    return result

def convert_list_str(list_param):
    if(type(list_param) is list):
        return (',').join(str(e) for e in list_param)
    else:
        return list_param

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_file','-c', type=str, default="multi_dtw", required=True)
    parser.add_argument('--save', '-s',type=str, default='best', help='save model results', required=False )
    parser.add_argument('--res_dir', '-r', type=str, default='../out')
    parser.add_argument('--input_file', '-i', type=str, default='ts_matrix_age.csv', help='input_matrix',required=True)

    args = parser.parse_args()
    config_file = args.config_file
    input_file = os.path.join('./data/input_clustering/',args.input_file)
    save_mode = args.save
    res_dir = args.res_dir
    if(not os.path.exists(res_dir)):
        os.makedirs(res_dir)
        os.makedirs(res_dir+"/labels/")
        os.makedirs(res_dir+ "/scores/")
    print(f'current directory: {os.getcwd()}')
    print(f'current subdirs:{os.listdir()}')
    with open(os.path.join('clustering_ts','config',config_file+".yaml"),"r") as file: 
        params = yaml.safe_load(file)['param_grid']
    param_grid = build_param_grid_from_yaml(params)
    
    X = process_input_file(input_file)

    cv = ShuffleSplit(n_splits=1, test_size=0.00)
    # Generate combinations for each section (scaler, smoother, clusterer)
   


    # Convert scaler, smoother, and clusterer
    scaler_params = convert_list_of_dicts_to_dict(params['scaler'])
    smoother_params = convert_list_of_dicts_to_dict(params['smoother'])
    clusterer_params = convert_list_of_dicts_to_dict(params['clusterer'])

        # Generate combinations for each section (scaler, smoother, clusterer)
    scaler_combinations = list(itertools.product(*[scaler_params[key] for key in scaler_params]))
    smoother_combinations = list(itertools.product(*[smoother_params[key] for key in smoother_params]))
    clusterer_combinations = list(itertools.product(*[clusterer_params[key] for key in clusterer_params]))


    # Generate all possible combinations of scaler, smoother, and clusterer
    all_combinations = list(itertools.product(scaler_combinations, smoother_combinations, clusterer_combinations))
    results = []
    res_fn = os.path.join(res_dir,'scores', 'results_'+config_file+'.csv')
    start = time.time()
    for combo in all_combinations:
        scaler_params_val, smoother_params_val, clusterer_params_val = combo
        pipeline =Pipeline([
            ("smoother", SmoothingTransformer(**dict(zip(smoother_params.keys(), smoother_params_val)))),

            ("scaler", ScalingTransformer(**dict(zip(scaler_params.keys(), scaler_params_val)))),




            ("clusterer",CustomTimeSeriesCluster(**dict(zip(clusterer_params.keys(), clusterer_params_val))))
            
        ])
        pipeline.fit(X)
        
        score_dict = pipeline[-1].score(X)
        res_file = open(res_fn, 'a')

         # Generate a string name based on the parameter combinations
        scaler_name = '_'.join([f"{key}={convert_list_str(value)}" for key, value in zip(scaler_params.keys(), scaler_params_val)])
        smoother_name = '_'.join([f"{key}={convert_list_str(value)}" for key, value in zip(smoother_params.keys(), smoother_params_val)]).replace(',','')
        clusterer_name = '_'.join([f"{key}={convert_list_str(value)}" for key, value in zip(clusterer_params.keys(), clusterer_params_val)])
        pipeline_name = '_'.join([scaler_name,smoother_name,clusterer_name])
        print(f"{pipeline_name} =----davies:{score_dict['davies_bouldin']} cohesion:{score_dict['cohesion']} silhouette: {score_dict['silhouette']}")
        np.savetxt(os.path.join(res_dir,'labels',scaler_name+smoother_name+clusterer_name+'.txt'),pipeline[-1].labels_)
        score_dict['name'] = pipeline_name
        res_file.write(','.join([str(e) for e in list(score_dict.values())])+'\n')
        res_file.close()
    #results_pd = pd.DataFrame(results)
    #results_pd.to_csv(os.path.join(res_dir+'/scores', 'results_'+config_file+'.csv'))
    end = time.time()
    print(f'Elapsed time: {end-start}s for {len(all_combinations)}')
    

            
            
                
    

    
    
    
