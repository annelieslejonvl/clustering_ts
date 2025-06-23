import numpy as np	
import pandas as pd
from sklearn.cluster import KMeans  
from sklearn.metrics import silhouette_score, davies_bouldin_score, confusion_matrix
import argparse
import pandas as pd
from gridsearch_clustering import process_input_file
from scipy.stats import mode
import os
from clustering_ts.clustering.metrics import TimeSeriesDistanceCalculator
import numpy as np
from sklearn.metrics import davies_bouldin_score
from scipy.optimize import differential_evolution
import matplotlib.pyplot as plt

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import davies_bouldin_score
from scipy.optimize import differential_evolution
from sklearn.datasets import make_blobs
import sys
basedir = "../"
algo_mapping = {'KMeans':'kmeans', 'spectral':'hdbscan', 'hdbscan':'hdbscan'}

def get_aligned_labels(labels1, labels2):
    """
    Aligns two sets of cluster labels by finding the best permutation.
    """
    from scipy.optimize import linear_sum_assignment

    # Compute confusion matrix before alignment
    conf_before = confusion_matrix(labels1, labels2)

    # Apply Hungarian algorithm to align labels_2 to labels_1
    cost_matrix = -conf_before  # maximize overlap
    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    aligned_labels = np.zeros_like(labels2)
    for i, j in zip(col_ind, row_ind):
        aligned_labels[labels2 == i] = j


    return aligned_labels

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







# Callback om voortgang op te slaan
progress = []
def make_callback(labels1, labels2, dist_matrix):
    def callback(xk, convergence):
        weights = xk.reshape(-1, 2)
        weights = weights / weights.sum(axis=1, keepdims=True)
        combined = combine_labels(weights, labels1, labels2)
        discrete = np.round(combined).astype(int)
        discrete = np.clip(discrete, 0, n_clusters - 1)

        if len(np.unique(discrete)) < 2:
            score = np.inf
        else:
            try:
                score = -silhouette_score(dist_matrix, discrete, metric='precomputed')
            except:
                score = np.inf
        progress.append(score)
    return callback





# One-hot encodering
def one_hot(labels, n_clusters):
    return np.eye(int(n_clusters))[np.array(labels, dtype=int)]

# Combineer labels met gewichten
def combine_labels(weights, labels1, labels2):
    combined = weights[:, 0:1] * labels1 + weights[:, 1:2] * labels2
    return np.argmax(combined, axis=1)

def objective(weights, labels1, labels2, dist_matrix, n_clusters, min_cluster_size=20, penalty_weight=1000):
    weights = weights.reshape(-1, 2)
    weights = weights / weights.sum(axis=1, keepdims=True)
    discrete_labels = combine_labels(weights, labels1, labels2)

    # Check of er voldoende clusters zijn
    if len(np.unique(discrete_labels)) < 2:
        return np.inf

    # Bereken silhouette score
    try:
        score = -silhouette_score(dist_matrix, discrete_labels, metric='precomputed')
    except Exception:
        return np.inf

    # Bereken penalty voor te kleine clusters
    unique, counts = np.unique(discrete_labels, return_counts=True)
    penalty = sum(penalty_weight * (min_cluster_size - c) for c in counts if c < min_cluster_size)

    return score + penalty







def creer_weights(labels_l, labels_k, X, d1,d2):
    
    n_clusters1 = np.unique(labels_l).size
    n_clusters2 = np.unique(labels_k).size
    n_clusters = max(n_clusters1, n_clusters2)
    n_samples = len(labels_l)
    # Initialiseer bounds: elk gewicht tussen 0 en 1
    bounds = [(0, 1)] * (n_samples * 2)
  
    # Voorbereiding
    labels_l_oh = one_hot(labels_l, n_clusters)
    labels_k_oh = one_hot(labels_k, n_clusters)
    bounds = [(0, 1)] * (n_samples * 2)
        # Optimalisatie uitvoeren
    result = differential_evolution(
        func=objective,
        bounds=bounds,
        args=(labels_l_oh, labels_k_oh, d1, n_clusters),
        strategy='best1bin',
        maxiter=200,
        popsize=5,
        tol=0.01,
        mutation=(0.5, 1),
        recombination=0.7,
        seed=42,
        disp=True,
        workers=1  # Belangrijk: geen parallelisatie
    )

    # Resultaat tonen
    optimal_weights = result.x.reshape(-1, 2)
    optimal_weights = optimal_weights / optimal_weights.sum(axis=1, keepdims=True)
    final_labels = combine_labels(optimal_weights, labels_l_oh, labels_k_oh)
    final_score = silhouette_score(d1, final_labels, metric='precomputed')


    return optimal_weights,final_labels, final_score

def vis_weights(optimal_weights, final_dbi):

    # Visualiseer gewichtsverdeling
    plt.figure(figsize=(12, 5))
    plt.plot(optimal_weights[:, 0], label='Gewicht voor labels_l')
    plt.plot(optimal_weights[:, 1], label='Gewicht voor labels_k')
    plt.title(f'Optimale gewichten per gemeente (DBI = {final_dbi:.3f})')
    plt.xlabel('Gemeente index')
    plt.ylabel('Gewicht')
    plt.legend()
    plt.tight_layout()
    plt.show()



def cluster_ensemble(X, config1, config2, features_sel, combine_mode = 'mode'):
    
    datadir1, algo1, metric1 = extract_datadir(config1, features_sel)
    datadir2, algo2, metric2 = extract_datadir(config2, features_sel)

    best_algo1 = extract_bestscores(algo1, metric1, features_sel)
    best_algo2 = extract_bestscores(algo2, metric2, features_sel)

 

    # Load the best clustering resultsX
    cluster_labels1 = np.loadtxt(os.path.join(datadir1, "labels",f"{best_algo1}.txt")).flatten()
    cluster_labels2 = np.loadtxt(os.path.join(datadir2, "labels",f"{best_algo2}.txt")).flatten()

    aligned_labels = get_aligned_labels(cluster_labels1, cluster_labels2)
    
    ensemble_labels = np.array([cluster_labels1, aligned_labels])
    calculator1 = TimeSeriesDistanceCalculator( metric=config1.split('_')[1])
    calculator2 = TimeSeriesDistanceCalculator( metric=config2.split('_')[1])
    distance_matrix1 =  calculator1.calculate_distance(X)
    distance_matrix2 =  calculator2.calculate_distance(X)
    if combine_mode == 'mode':
        final_labels, _ = mode(ensemble_labels, axis=0)
        final_labels = final_labels.flatten()
    elif combine_mode == 'weights':
        optimal_weights, final_labels, final_dbi = creer_weights(cluster_labels1, aligned_labels, X, distance_matrix1, distance_matrix2)
    score1= silhouette_score(distance_matrix1, cluster_labels1, metric='precomputed')
    score2= silhouette_score(distance_matrix1, cluster_labels2, metric='precomputed')
    score1f  = silhouette_score(distance_matrix1, final_labels, metric='precomputed')
    score_str = ','.join([f"{score1:.3f}", f"{score2:.3f}", f"{score1f:.3f}"])
    return final_labels, cluster_labels1, cluster_labels2, score_str


def run_ensemble(input_file, config1, config2, combine_mode):
    input_file  = os.path.join('./data/input_clustering/',input_file)
    features_sel = args.input_file.split('matrix_')[1].split('.csv')[0]

    X = process_input_file(input_file)
    
    if (config1==config2):
        score = 0
    else:
        new_labels, cluster_labels1, cluster_labels2, scores = cluster_ensemble(X, config1,config2,features_sel=features_sel, combine_mode= args.combine_mode)
        np.savetxt(os.path.join(basedir, 'ensemble_res', 'labels', f'{config1.replace('_','')}_{config2.replace('_','')}_{combine_mode}.txt'), new_labels)

    return scores


def write_to_file(config1, config2,scores, output_file ):
    output_file =os.path.join(basedir, 'ensemble_res', f'cluster_{output_file.split('_')[2]}.csv')
    f = open(output_file,'a')
    f.write(','.join([config1,config2, scores])+'\n')
    f.close()


def main(args=None):
    
    scores = run_ensemble(args.input_file, args.config1, args.config2, args.combine_mode)
    write_to_file(args.config1, args.config2,scores, f'{args.input_file}.csv')    



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Cluster ensemble for time series data')
    parser.add_argument('--input_file', type=str, required=True, help='Path to the input data file')
    parser.add_argument('--config1', type=str, required=True, help='Path to the input data file')
    parser.add_argument('--config2', type=str, required=True, help='Path to the input data file')
    parser.add_argument('--combine_mode', type=str, default='mode', choices=['mode', 'weights'], help='Method to combine cluster labels')
    args = parser.parse_args()
        
    main(args)

    
    

    

