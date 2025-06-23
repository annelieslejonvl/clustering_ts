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
from clustering_ts.clustering.ClusterTransformers import  CustomTimeSeriesCluster, HMMClusterer
from clustering_ts.preprocessing.ScaleTransformer import ScalingTransformer
from clustering_ts.clustering.metrics import TimeSeriesDistanceCalculator

from clustering_ts.preprocessing.SmoothingTransformer import SmoothingTransformer
import sklearn.exceptions
import os
os.environ["PYTHONPATH"] = os.path.dirname(sklearn.exceptions.__file__)
os.environ["PYTHONWARNINGS"] = "ignore:: FutureWarning"
import time
import yaml
import argparse
import itertools
from utils.process_data import process_input_file
from clustering_ts.utils.visualization import Visualizer
# Suppress FutureWarning messages

import pandas as pd
import seaborn as sns
            

import plotly.express as px
from itertools import combinations

import re

from sklearn.metrics import silhouette_score

from sklearn.metrics import make_scorer


def safe_filename(s):
    return re.sub(r'[<>:"/\\|?*]', "_", s)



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
    
from tslearn.metrics import dtw
import seaborn as sns
    
def compute_feature_importance(X, cluster_labels, label_cols ,metric="dtw"):
    num_features = X.shape[-1]
    cluster_centers = {label: np.mean(X[cluster_labels == label], axis=0) for label in np.unique(cluster_labels)}
    
    importance_scores = np.zeros(num_features)
    for i in range(num_features):
        distances = []
        for label in np.unique(cluster_labels):
            center = cluster_centers[label]
            for ts in X[cluster_labels == label]:
                if metric == "dtw":
                    distances.append(dtw(ts[:, i], center[:, i]))  # Compute DTW per feature
                elif metric == "euclidean":
                    distances.append(np.linalg.norm(ts[:, i] - center[:, i]))  # Euclidean distance
        importance_scores[i] = np.mean(distances)
        




    
    return importance_scores



def vis_results(X_reduced, n_components, labels ):
    df_vis = pd.DataFrame(X_reduced, columns=[f"Component {i+1}" for i in range(n_components)])
    df_vis["Cluster"] = labels

    # Scatter Plots for First Two Components
    plt.figure(figsize=(8, 6))
    sns.scatterplot(data=df_vis, x="Component 1", y="Component 2", hue="Cluster", palette="viridis", alpha=0.7)
    plt.title("Cluster Visualization (Scatter Plot for First Two Components)")
    plt.show()

    # Interactive 3D Plot for First Three Components (if n_components >= 3)
    if n_components >= 3:
        fig = px.scatter_3d(df_vis, x="Component 1", y="Component 2", z="Component 3", color=df_vis["Cluster"].astype(str), 
                            title="Cluster Visualization (3D Plot)", opacity=0.7)
        fig.show()

    # Pairwise Plots for All Component Combinations (if n_components > 2)
    if n_components > 2:
        selected_components = df_vis.columns[:-1]  # Exclude cluster label
        for comp_x, comp_y in combinations(selected_components, 2):
            plt.figure(figsize=(8, 6))
            sns.scatterplot(data=df_vis, x=comp_x, y=comp_y, hue="Cluster", palette="viridis", alpha=0.7)
            plt.title(f"Cluster Visualization ({comp_x} vs {comp_y})")
            plt.show()

    # Pairwise Plot (Seaborn) for First Few Components
    df_subset = df_vis.iloc[:, :6]  # Select first few components for pairplot
    df_subset["Cluster"] = labels
    sns.pairplot(df_subset, hue="Cluster", palette="viridis")
    plt.show()


def get_silhouette(X,labels, metric, sakoe):
    if(len(X.shape)==3):
        calculator = TimeSeriesDistanceCalculator(metric)
        dist = calculator.calculate_distance(X)
        return silhouette_score(dist,labels, metric='precomputed')
    else:
        return silhouette_score(X,labels)


def write_score_dict( X_val, fn_val,pipeline, pipeline_name):
    res_file  = open(fn_val,'a')
    score_dict = pipeline[-1].score(X_val,y=pipeline[-1].labels_, recalculate=True)
    score_dict['name'] = pipeline_name
    res_file.write(','.join([str(e) for e in list(score_dict.values())])+'\n')
    print('%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%')

    print(fn_val)
    print(f"{pipeline_name} =----davies:{score_dict['davies_bouldin']} cohesion:{score_dict['cohesion']} silhouette: {score_dict['silhouette']}")
    print('%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%')
    res_file.close()



if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--config_file','-c', type=str, default="multi_dtw", required=True)
    parser.add_argument('--save', '-s',type=str, default='best', help='save model results', required=False )
    parser.add_argument('--input_file', '-i', type=str, default='ts_matrix_age.csv', help='input_matrix',required=True)
    parser.add_argument('--visualization', '-v', type=bool, default=False, help='visualize results', required=False)

    args = parser.parse_args()
    config_file = args.config_file
    input_file = os.path.join('./data/input_clustering/',args.input_file)
    save_mode = args.save
    visualize = args.visualization

    print(f'current directory: {os.getcwd()}')
    print(f'current subdirs:{os.listdir()}')
    tsdata= pd.read_csv('../normed_demography.csv', delimiter=',')
    feature_sel = args.input_file.split('matrix_')[1].split('_normed')[0]
    label_cols = []
    if( feature_sel !='all'):
        label_cols = [col for col in tsdata.columns if  feature_sel.split('_excl')[0] in col and 'jaar' not in col and 'refnis' not in col]
    else:
        label_cols = tsdata.columns
    if(feature_sel=='emigr'):
        label_cols = [col for col in label_cols if 'intern' not in col]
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
    
    start = time.time()
    for combo in all_combinations:
        scaler_params_val, smoother_params_val, clusterer_params_val = combo
             # Generate a string name based on the parameter combinations
        scaler_name = '_'.join([f"{key}={convert_list_str(value)}" for key, value in zip(scaler_params.keys(), scaler_params_val)])
        smoother_name = '_'.join([f"sm{key}={convert_list_str(value)}" for key, value in zip(smoother_params.keys(), smoother_params_val)]).replace(',','')
        clusterer_name = '_'.join([f"c{key}={convert_list_str(value)}" for key, value in zip(clusterer_params.keys(), clusterer_params_val)])
    
        pipeline_name = '_'.join([scaler_name,smoother_name,clusterer_name])
        pipeline_name = pipeline_name.replace('False','0').replace('True','1')
        print(pipeline_name)
        pipeline =Pipeline([
            ("smoother", SmoothingTransformer(**dict(zip(smoother_params.keys(), smoother_params_val)))),

            ("scaler", ScalingTransformer(**dict(zip(scaler_params.keys(), scaler_params_val)))),




            



            ("clusterer",CustomTimeSeriesCluster(**dict(zip(clusterer_params.keys(), clusterer_params_val)))) if('Hmm' not in clusterer_params_val[0]) else 
            ("clusterer",HMMClusterer(**dict(zip(clusterer_params.keys(), clusterer_params_val))))
            
        ])
        
        base_dir = "C:\\Users/lejonan/Documents/VSArepos/demografie_analysis/"
        res_dir = os.path.join(base_dir, pipeline[-1].method + pipeline[-1].metric+ '_'+ (args.input_file).split('matrix_')[1].split('.csv')[0]) 
        res_dir = res_dir.replace('exclbig','eb').replace('ageweights','aw').replace('False','0').replace('True','1')
        res_fn = os.path.join(res_dir,'scores', 'results_'+config_file+'.csv')
        res_fn_smooth =  os.path.join(res_dir,'scores', 'smooth_results_'+config_file+'.csv')
        res_fn_scaled = os.path.join(res_dir,'scores', 'scaled_results_'+config_file+'.csv')
        pipeline[1].set_savefn(res_dir)
      
        
        X_smooth = pipeline[0].fit_transform(X.copy())
        #X_scaled = X_smooth
        X_scaled = pipeline[1].fit_transform(X_smooth.copy())                                  
        pipeline.fit(X.copy())
       

        if(not os.path.exists(res_dir)):
            os.makedirs(res_dir)
            os.makedirs(res_dir+"/labels/")
            os.makedirs(res_dir+ "/scores/")
            os.makedirs(res_dir+'/figs/')
            os.makedirs(res_dir+'/figs_red/')
            os.makedirs(res_dir+'/fs/')
        #print(f'current directory: {os.getcwd()}')
        #print(f'current subdirs:{os.listdir()}')
        write_score_dict(X.copy(), res_fn, pipeline, pipeline_name=pipeline_name)
        write_score_dict(X_smooth.copy(), res_fn_smooth, pipeline, pipeline_name=pipeline_name)
        write_score_dict(X_scaled.copy(), res_fn_scaled, pipeline, pipeline_name=pipeline_name)

        excl_big = 'exclbigTrue' in args.input_file
        silhouette_smooth = get_silhouette(X_smooth,pipeline[-1].labels_, metric=pipeline[-1].metric, sakoe = pipeline[-1].sakoe_chiba_radius)
        
        silhouette_orig = get_silhouette(X,pipeline[-1].labels_, metric=pipeline[-1].metric, sakoe = pipeline[-1].sakoe_chiba_radius)
        silhouette_cluster = get_silhouette(X_scaled,pipeline[-1].labels_, metric=pipeline[-1].metric, sakoe = pipeline[-1].sakoe_chiba_radius)
        np.savetxt(os.path.join(res_dir,'labels',pipeline_name+'.txt'),pipeline[-1].labels_)
        visualizer_ts = Visualizer(output_dir=os.path.join(res_dir,'figs_red'), vis_map=False, vis_ts=True)
        visualizer_ts_scaled = Visualizer(output_dir=os.path.join(res_dir,'figs'), vis_map=True, vis_ts=False)
        custom_colors = {
                '0': '#EDEDED',
                '2':'#4B6C7A', # maincol1
                '3': '#8ED2EE', # maincol3
                '4': '#795032',
                '5': "#26343A", # maincol1
                '6': "#E4A578",
                '7': "#FF6A00",
                '1': '#E5E5E5'
                
            }
        if(visualize):
            if('imm' in feature_sel or 'interne' in feature_sel ):

                visualizer_ts.visualize(X_smooth,f'{pipeline_name.replace('.txt','')}_v1', labels=pipeline[-1].labels_,label_cols=label_cols, colormap=custom_colors, start_feature=0, end_feature=7 )
                visualizer_ts.visualize(X_smooth,f'{pipeline_name.replace('.txt','')}_v2', labels=pipeline[-1].labels_,label_cols=label_cols, colormap=custom_colors, start_feature=7, end_feature=X.shape[2]) 
            #    # 📊 Plot DTW-based feature importance0
            metric='euclidean' if 'dtw' not in pipeline[-1].method else 'dtw'
            #importance_scores =compute_feature_importance(X_scaled, pipeline[-1].labels_,label_cols=[col for col in label_cols if 'jaar' not in col and 'refnis' not in col],  metric=metric)
            # idx = np.argsort(np.array(importance_scores))
            # plt.figure(figsize=(12, 8))
            # sns.barplot(x=np.array([col for col in label_cols if 'jaar' not in col and 'refnis' not in col])[idx], y=importance_scores[idx])
            # plt.xticks(rotation=90, fontsize=7)
            # plt.xlabel("Feature Index")
            # plt.ylabel(f"{metric} Importance Score")
            # plt.title(f"{metric} Feature Importance for Clustering")
            # plt.tight_layout()
            # plt.savefig(os.path.join(res_dir, 'fs', 'cluster_'+pipeline_name+'.png'))
            

        # if(pipeline[1].reduction_method=='pca' or pipeline[1].reduction_method=='umap'):
        #     if(pipeline[1].feature_importance is not None):
        #         fs = pipeline[1].feature_importance.sort_values('Importance',ascending=False)
                
        #         fs.index = [col for col in label_cols if 'jaar' not in col and 'refnis' not in col]
        #         os.makedirs(os.path.join(res_dir, 'fs'),exist_ok=True)
        #         fs.to_csv(os.path.join(res_dir,'fs', pipeline_name+'.csv'))
        if(visualize):

            visualizer_ts_scaled.visualize(X,pipeline_name.replace('.txt',''), labels = pipeline[-1].labels_, label_cols=label_cols, colormap=custom_colors)
        #visualizer_ts_scaled.visualize(X,pipeline_name.replace('.txt','').replace('ageweights','aw').replace('exclbig','eb').replace('False','0').replace('True','1'), labels=pipeline[-1].labels_,label_cols=label_cols )

    #results_pd = pd.DataFrame(results)
    #results_pd.to_csv(os.path.join(res_dir+'/scores', 'results_'+config_file+'.csv'))
    end = time.time()
    print(f'Elapsed time: {end-start}s for {len(all_combinations)}')
    

            
            
                
    

    
    
    
