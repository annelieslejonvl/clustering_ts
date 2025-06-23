import numpy as np	
import pandas as pd
from sklearn.cluster import KMeans  
from sklearn.metrics import silhouette_score, davies_bouldin_score, confusion_matrix
import argparse
import pandas as pd
from scipy.stats import mode
import os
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
from utils.process_data import extract_bestscores, extract_datadir, process_input_file
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from clustering_ts.preprocessing.SmoothingTransformer import SmoothingTransformer
from clustering_ts.preprocessing.ScaleTransformer import ScalingTransformer
import shap
from utils.process_data import extract_features
basedir = "C:\\Users\\lejonan\\Documents\\VSArepos\\demografie_analysis\\"
algo_mapping = {'KMeans':'kmeans', 'spectral':'hdbscan', 'hdbscan':'hdbscan'}

nis_codes = np.loadtxt('../refnis_codes_new.txt').astype(int)


def load_data(X , config, features_sel, filepath= None):
    
    datadir, algo, metric= extract_datadir(config, features_sel)

    best_algo = extract_bestscores(algo, metric, f'{features_sel}_normed')


    if(filepath== None):
    # Load the best clustering results
        cluster_labels = np.loadtxt(os.path.join(f'{datadir}_normed', "labels",f"{best_algo}.txt")).flatten()
    else:
        cluster_labels = np.loadtxt(os.path.join(f'{datadir}_normed', "labels",filepath)).flatten()
    return cluster_labels 




def write_to_file(config1, config2,scores, output_file ):
    output_file =os.path.join(basedir, 'ensemble_res', f'cluster_{output_file.split('_')[2]}.csv')
    f = open(output_file,'a')
    f.write(','.join([config1,config2, scores])+'\n')
    f.close()


def create_dataframe(input_file, config, features_sel, label_path, stage='init' ):
    X = process_input_file(input_file)
    smoothing_feature_dict, scaling_feature_dict = extract_features(label_path)
    smoother = SmoothingTransformer(**smoothing_feature_dict)
    scaler = ScalingTransformer(**scaling_feature_dict)
    X_smooth = smoother.fit_transform(X)
    X_scaled = scaler.fit_transform(X_smooth)

    tsdata = pd.read_csv('../normed_demography.csv')
    if(features_sel=='birthsel'):
        label_cols = [col for col in tsdata.columns if  'birth'.split('_excl')[0] in col and 'jaar' not in col and 'refnis' not in col]
        label_cols = label_cols[:4]
    else:
        label_cols = [col for col in tsdata.columns if  features_sel.split('_excl')[0] in col and 'jaar' not in col and 'refnis' not in col]

    if(stage =='init'):

        X_reshaped = X.copy()
    elif(stage=='smooth'):
        X_reshaped = X_smooth.copy()
    else:
        X_reshaped = X_scaled.copy()
    X_reshaped = np.transpose(X_reshaped, (0,2,1))
    X_reshaped = X_reshaped.reshape(X_reshaped.shape[0],-1)
    n_samples = X.shape[0]
    n_timepoints = X.shape[1]
    expanded_cols = [f"{var}_t{t}" for var in label_cols for t in range(1,n_timepoints+1)]

    tsdata_sel = pd.DataFrame(X_reshaped,columns=expanded_cols)
    cluster_labels = load_data(X, config, features_sel, filepath =label_path)
    tsdata_sel['label'] = cluster_labels
    return tsdata_sel


def get_shap_values(X_df, cluster_labels):
        # Train model
    model = XGBClassifier(random_state=42)
    model.fit(X_df,cluster_labels)
    # SHAP analyse
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_df)
    return shap_values , explainer

def get_index_gemeente(gemeente_naam):
    refnis = pd.read_excel(os.path.join(basedir,"bevolkingsstats\\TU_COM_REFNIS.xlsx"))
    nis_code = refnis.loc[refnis.TX_REFNIS_NL==gemeente_naam]['CD_REFNIS'].values[0]
    idx = np.where(nis_codes==nis_code)[0][0]
    return idx

def create_short_names(feature_names):
    var_names = []

    for k,v in enumerate(feature_names):
        elements = v.split('_')
        f = '_'.join(v.split('_')[:-2])
        if(np.mod(k,13)==0):
            
            var_names.append(f'{f}({elements[-1]})' )
        else:
            var_names.append(f'{(elements[-1])}')
    return var_names

def get_barplot_mean(shap_values,feature_names,  class_labels, idx, gemeente ):
    shap_values_disp = None
    n_features =len(feature_names)
    n_classes = len(np.unique(class_labels))
    # Bereken gemiddelde absolute SHAP-waarden per feature per klasse
    if (idx is None):
        shap_values_disp = shap_values.mean(axis=0)
        title = 'mean'
    else:
        title = gemeente
        shap_values_disp = shap_values[idx]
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

    # Plot: gegroepeerde bar plot
    x = np.arange(n_features)
    width = 0.15
    
    

    fig, ax = plt.subplots(figsize=(20, 6))
    for i in range(n_classes):
        ax.bar(x + i * width, shap_values_disp[:, i], width, label=class_labels[i], color=custom_colors.get(str(i+1)))

    # Labels en layout
    ax.set_xticks(x + width)
    ax.set_xticklabels(create_short_names(feature_names), rotation=45, ha='right')
    ax.set_ylabel("Gemiddelde absolute SHAP-waarde")
    ax.set_title(f"SHAP-waarden {title} per feature en klasse")
    ax.legend()
    plt.tight_layout()
    return fig, ax



def main(args=None, filepath= None):
    input_file = os.path.join('./data/input_clustering/',args.input_file)
    features_sel = args.input_file.split('_')[2]    
    out_dir = os.path.join(basedir,args.out_dir, features_sel)
    os.makedirs(out_dir, exist_ok=True)
    tsdata_sel = create_dataframe(input_file, args.config,features_sel, label_path=args.cluster_labels, stage=args.stage)
    X_df = tsdata_sel.drop(columns = ['label'])
    cluster_labels =  tsdata_sel['label'].values
    shap_values, explainer = get_shap_values(X_df, cluster_labels=cluster_labels)
    n_classes = len(np.unique(cluster_labels))
    # Feature-namen
    
    feature_names = X_df.columns
    n_features = len(feature_names)
    class_labels = [f"Klasse {i}" for i in range(n_classes)]
    if(args.gemeente is None):
        gemeente = None
        idx = None
        fig = get_barplot_mean(shap_values, feature_names , class_labels, idx, gemeente)
        plt.savefig(os.path.join(out_dir, f'{args.stage}_{str(args.cluster_labels).replace('txt', 'png')}'))
    else:
        gemeente = args.gemeente
        idx = get_index_gemeente(gemeente)
        fig = get_barplot_mean(shap_values, feature_names , class_labels, idx, gemeente)
        plt.savefig(os.path.join(out_dir, f'{args.gemeente}_{str(args.cluster_labels).replace('txt', 'png')}'))
    plt.close(fig)
    #shap.force_plot(explainer.expected_value[1], shap_values[...,1][idx], X_df.iloc[idx])
 
    #write_to_file(args.config1, args.config2,scores, f'{args.input_file}.csv')    



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Cluster ensemble for time series data')
    parser.add_argument('--input_file', type=str, required=True, help='Path to the input data file')
    parser.add_argument('--config', type=str, required=True, help='Path to the input data file')
    parser.add_argument('--cluster_labels', type=str, required=False)
    parser.add_argument('--stage', type=str, default='init', required=True)
    parser.add_argument('--out_dir', type=str )
    parser.add_argument('--gemeente', type=str, default=None, help='Name of the gemeente for which to plot SHAP values')
    args = parser.parse_args()
    
    main(args)

    
    

    

