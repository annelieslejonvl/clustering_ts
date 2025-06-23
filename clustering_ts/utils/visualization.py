import matplotlib.pyplot as plt
from tslearn.barycenters import dtw_barycenter_averaging
import numpy as np
from tslearn.metrics import cdist_dtw
import os
import pandas as pd
import geopandas as gpd
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FuncFormatter
import folium
import geopandas as gpd
from folium import plugins
from shapely.geometry import Point
import contextily as ctx  # for basemap tiles
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, Normalize
import matplotlib.patches as mpatches
import contextily as ctx
from mpl_toolkits.axes_grid1 import make_axes_locatable
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def format_tick(x, pos):
    return f"{x:.4g}"  # 4 significant digits

def find_matches_bignis(big_list, sublist):
    
    indices = []
    current_el = sublist[0]
    counter = 0
    for k, el in enumerate(big_list):
        if(el == current_el):
            indices.append(k)
            counter+=1
            if(counter==len(sublist)):
                return indices
            current_el = sublist[counter]

        
    return indices

# Kleurenschema volgens jouw definitie
color_map_sv = {
    'A': '#4E7E71',  # pal1col1
    'B': '#75C4AF',  # pal1col2
    'C': '#79D9BF',  # pal1col3
    'D': '#795032',  # pal2col1
    'E': '#A66E45',  # pal2col2
    'F': '#D18955',  # pal2col3
    'G': '#767344',  # pal3col1
    'H': '#A5A059',  # pal3col2
    'I': '#C1BB67',  # pal3col3
    'Z': '#EDEDED',  # fallback kleur (bv. grijs voor 'onbekend')
}
# Labels en corresponderende kleuren
label_order = ['A', 'B', 'C']
colors = ['#4E7E71', '#75C4AF', '#79D9BF']  # pal1 colors
fallback_color = '#EDEDED'  # For missing labels


def get_shap_values(X_df, cluster_labels):
        # Train model
    model = RandomForestClassifier(random_state=42)
    model.fit(X_df,cluster_labels)
    # SHAP analyse
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_df)
    return shap_values , explainer



class Visualizer:
    def __init__(self, output_dir,vis_ts = False,vis_map=False, exclBig = False):
        self.output_dir = output_dir
        self.vis_ts = vis_ts
        self.vis_map = vis_map
        self.gdf = None
        self.exclBig = exclBig
        self.nis_big = [11002,44021]
        self.initialize_gdf()
        
        
        
    def initialize_gdf(self):
        
        bevolking_df = pd.read_excel('../bevolking_nis.xlsx')
        bevolings_df = bevolking_df.loc[bevolking_df.Jaar==2023]
    
        self.nis_codes_fl = np.loadtxt('../refnis_codes_new.txt', dtype=np.int32)
        if(self.exclBig):
            self.nis_codes_fl = np.setdiff1d(self.nis_codes_fl, self.nis_big)
        geopath = "../Shapefile/Refgem.shp"
        gdf = gpd.read_file(geopath).to_crs("EPSG:31370")
        gdf['centroid'] = gdf.geometry.centroid
        gdf = gdf.to_crs("EPSG:4326")
        gdf['NISCODE'] = gdf["NISCODE"].astype(int)
        gdf = gdf[gdf['NISCODE'].isin(self.nis_codes_fl)]

        #gdf = gdf.merge(bevolking_df, left_on = 'NISCODE', right_on = 'gemeente - niscode')
        self.gdf = gdf
        

    def vis_clusters_map(self, labels, fn, fig, ax, name_column="NAAM", colormap=None):
        import numpy as np

        # Voeg labels toe aan GeoDataFrame

        self.set_labels(labels)
        self.gdf = self.gdf[self.gdf.geometry.type != "Point"]
        gdf_web_merc = self.gdf.to_crs(epsg=3857)
        gdf_web_merc["centroid"] = gdf_web_merc.geometry.centroid

        # Bepaal kleurtoewijzing
        if isinstance(colormap, dict):
            unique_labels = sorted(set(labels))
            colormap = {int(k): v for k, v in colormap.items()}
            
            colors = [colormap.get(int(label)+1, "#EDEDED") for label in unique_labels]
            label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
            gdf_web_merc["label_idx"] = gdf_web_merc["labels"].map(label_to_idx)
            cmap = ListedColormap(colors)
            use_label_column = "label_idx"
            norm = Normalize(vmin=-0.5, vmax=len(colors)-0.5)
        elif isinstance(colormap, ListedColormap):
            cmap = colormap
            use_label_column = "labels"
            norm = Normalize(vmin=min(labels), vmax=max(labels))
        else:
            cmap = plt.cm.viridis
            use_label_column = "labels"
            norm = Normalize(vmin=min(labels), vmax=max(labels))

        # Plot kaart
        gdf_web_merc.plot(
            column=use_label_column,
            cmap=cmap,
            linewidth=0.3,
            edgecolor="black",
            ax=ax,
            alpha=0.8,
            legend=False,
            norm=norm
        )

        # Voeg basemap toe
        ctx.add_basemap(ax, source=ctx.providers.OpenStreetMap.Mapnik)

        # Voeg gemeentenamen toe
        for _, row in gdf_web_merc.iterrows():
            x, y = row["centroid"].x, row["centroid"].y
            ax.text(x, y, str(row[name_column]), fontsize=5.5, ha="center", va="center", alpha=0.6)

        ax.axis("off")

        # Colorbar
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="1.5%", pad=0.2)

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm._A = []
        cbar = plt.colorbar(sm, cax=cax)
        cbar.ax.tick_params(labelsize=10)

        # Titel
        #ax.set_title(fn, fontsize=12, pad=10)

        # Legende voor categorische labels (optioneel)
        if isinstance(colormap, dict):
            legend_handles = [
                mpatches.Patch(color=colormap[int(label)+1], label=str(label)) for label in unique_labels
            ]
            ax.legend(handles=legend_handles, loc="lower left", fontsize=6)




    # def vis_clusters_map(self, labels, fn, fig, ax): 
    #     self.set_labels(labels)
    #     gdf_vis = self.gdf[~self.gdf.geometry.apply(lambda g: isinstance(g,Point))]

    #     # Convert Timestamps to strings
    #     for col in gdf_vis.columns:
    #         if pd.api.types.is_datetime64_any_dtype(gdf_vis[col]):
    #             gdf_vis[col] = gdf_vis[col].astype(str)

    #     # Create a folium map centered around your data's geographical center
    #     map_center = [
    #         gdf_vis.geometry.centroid.y.mean(),
    #         gdf_vis.geometry.centroid.x.mean()
    #     ]
    #     m = folium.Map(location=map_center, zoom_start=12, control_scale=True)

    #     # Normalize label colors
    #     max_label = max(labels) if max(labels) > 0 else 1

    #     def style_function(feature):
    #         label = feature['properties']['labels']
    #         red = int(255 * label / max_label)
    #         blue = int(255 * (1 - label / max_label))
    #         return {
    #             'fillColor': f'rgba({red},0,{blue},0.5)',
    #             'color': 'black',
    #             'weight': 0.3,
    #             'fillOpacity': 0.5
    #         }
    #     gdf_vis = gdf_vis[gdf_vis.geometry.type != "Point"]
    #     # ✅ Use to_json to avoid Timestamp serialization issues
    #     folium.GeoJson(
    #         gdf_vis.drop(['centroid'],axis=1).to_json(),
    #         name="labels",
    #         style_function=style_function,
    #         tooltip=folium.GeoJsonTooltip(fields=["labels"])
    #     ).add_to(m)

    #     m.save("cluster_map.html")
    #     print("Saved interactive map to cluster_map.html")

    #     # Optional: integrate into matplotlib (static fallback)
    #     ax.set_title(fn, fontsize=12)
    #     ax.axis("off")
    #     fig.tight_layout()
        
    
    def set_labels(self, labels):
        label_dict = {int(self.nis_codes_fl[k]): labels[k] for k in range(len(labels))}
        self.gdf['labels'] = self.gdf['NISCODE'].apply(lambda x: label_dict.get(x, None))




    def visualize_ts(self, X, fn, labels, label_cols, fig, gs,fs = 10, colormap = None, start_feature=0, end_feature =-1):
        formatter = FuncFormatter(format_tick)

        n_clusters = len(np.unique(labels))
        unique_labels = np.unique(labels)
        n_features = end_feature - start_feature

        fig.set_size_inches(1.5 * n_clusters,4.0 * n_features, )
        # Compute medoids
        medoids = []
        for cluster_id in unique_labels:
            cluster_indices = np.where(labels == cluster_id)[0]
            cluster_series = X[cluster_indices]
            distances = cdist_dtw(cluster_series)
            medoid_idx = cluster_indices[np.argmin(np.sum(distances, axis=1))]
            medoids.append(X[medoid_idx])
        medoids = np.array(medoids)

        # Define the overall grid
        gs_upper = gridspec.GridSpecFromSubplotSpec(n_features, n_clusters, subplot_spec=gs[0])
        fig.set_size_inches(n_clusters * 3.0, n_features *3.0)  # Tune scaling as needed
        # Predefine all axes
        axes  = []
        #axes = [[fig.add_subplot(gs_upper[i, j]) for j in range(n_clusters)] for i in range(n_features)]
        axes = fig.subplots(n_features, n_clusters, squeeze=False)

        # Compute y-limits per feature to apply consistently over cluster dimension
        y_limits = {}
        for k in range(start_feature,end_feature):
            feature_data = X[:, :, k].flatten()
            y_min = np.percentile(feature_data, 1)
            y_max = np.percentile(feature_data, 99)
            y_limits[k] = (y_min, y_max)
            
        years = np.arange(2010, 2023)
        for j, cluster_id in enumerate(unique_labels):
            cluster_indices = np.where(labels == cluster_id)[0]
            random_selection = np.random.choice(cluster_indices, size=min(len(cluster_indices), 50), replace=False)
            random_data = X[random_selection]
            for k in range(start_feature, end_feature):
                ax = axes[k-start_feature][j]  # row = feature, col = cluster

                # Clip and compute summary statistics
                q_low = np.percentile(random_data[:, :, k], 1)
                q_high = np.percentile(random_data[:, :, k], 99)
                clipped_data = np.clip(random_data[:, :, k], q_low, q_high)

                cluster_slice = random_data[:, :, k]
                median = np.median(cluster_slice, axis=0)
                q25 = np.percentile(cluster_slice, 25, axis=0)
                q75 = np.percentile(cluster_slice, 75, axis=0)

                # Plot elements
                ax.plot(clipped_data.T, alpha=0.1, color=colormap.get(str(j+1)), label="Random Data")
                ax.fill_between(np.arange(median.shape[0]), q25, q75, color=colormap.get(str(j+1)), alpha=0.8, label="IQR")
                #ax.plot(median, color='b', linewidth=1.5, label="Median")
                #ax.plot(medoids[j, :, k].T, linewidth=2, label="Medoid")

                # Titles on top row only
                #if k == 0:
                #    ax.set_title(f"Cluster {cluster_id}", fontsize=9)

                # Label rows (features) on leftmost column only
                #if j == 0:

                title_k = ' - '.join(label_cols[k].split('_')[1:3]) + ' jaar'
                ax.set_title(title_k, fontsize=fs)

                # Y-limits consistent across clusters for same feature
                ax.set_ylim(y_limits[k])
                visible_ticks = [2010, 2013, 2016, 2019, 2022]
                ax.set_xticks(np.linspace(0, random_data.shape[1] - 1, len(years)))
                ax.set_xticklabels(years, rotation=45, fontsize=18)
                ax.set_xticks([i for i, year in enumerate(years) if year in visible_ticks])
                ax.set_xticklabels([year for year in years if year in visible_ticks], rotation=45, fontsize=12)
                ax.tick_params(axis='y', labelsize=12)
                xtick_positions = [i for i, year in enumerate(years) if year in visible_ticks]
                xtick_labels = [year for year in years if year in visible_ticks]

                ax.set_xticks(xtick_positions)
                ax.set_xticklabels(xtick_labels, rotation=45, fontsize=12)
                ax.set_xticks(xtick_positions, minor=False)
            
                # Add detailed gridlines on the y-axis
                ax.yaxis.set_major_locator(plt.MultipleLocator(0.05))
                ax.yaxis.set_minor_locator(plt.MultipleLocator(0.1))
                ax.grid(True, axis='y', which='major', linestyle='--', linewidth=0.5, alpha=0.7)
                ax.grid(True, axis='y', which='minor', linestyle=':', linewidth=0.5, alpha=0.5)


                #ax.tick_params(axis='both', labelsize=6)
                # Format ticks to max 4 digits
                #ax.ticklabel_format(style='plain', useOffset=False)
                #ax.set_yticks(ax.get_yticks())
                #ax.set_yticklabels([f"{tick:.2f}" for tick in ax.get_yticks()])
                
                ax.grid(True, which='both', linestyle='--', linewidth=0.5, alpha=0.7)
                # Clean aesthetics
                ax.spines['top'].set_visible(False)
                ax.spines['right'].set_visible(False)
                ax.spines['left'].set_visible(True)
                ax.spines['bottom'].set_visible(True)

                #if j > 0:
                #    ax.set_yticklabels([])  # Hide redundant y-ticks
                #if k < n_features - 1:
                #    ax.set_xticklabels([])  # Hide inner x-ticks
            # Reduce whitespace around the figure
        plt.subplots_adjust(
            left=0.12, right=0.98,
            top=0.97, bottom=0.12,
            hspace=0.4, wspace=0.3)

        
    def visualize(self, X, fn, labels, label_cols, colormap=None, start_feature = 0, end_feature = -1 ):
        if(self.vis_ts):
            fig = plt.figure(figsize=(10, 20), dpi=200)

            # Define a vertical layout with 2 rows: Upper for time series, Lower for the map
            gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1])

            # Visualize time series in the upper part
            self.visualize_ts(X, fn, labels, label_cols, fig, gs, colormap=colormap, start_feature=start_feature, end_feature=end_feature)

            # Visualize th  e map in the lower part
            if(self.vis_map):
                ax_map = fig.add_subplot(gs[1])
                self.vis_clusters_map(labels, fn, fig, ax_map)
                plt.tight_layout()


        if(self.vis_map):
            fig, ax_map = plt.subplots(figsize=(20, 10), dpi=200, constrained_layout=True)

            self.vis_clusters_map(labels, fn, fig, ax_map,colormap=colormap)

        # Save with high resolution and aligned layout
        fig_fn = os.path.join(self.output_dir, fn + ".png")
        if(os.path.exists(fig_fn)):
            os.remove(fig_fn)

        plt.savefig(fig_fn, dpi=300)
        plt.close(fig)
