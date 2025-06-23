import os
import sys
template = r"""\documentclass[border=1mm, varwidth]={{standalone}}
\usepackage{{graphicx}}
\usepackage{{subcaption}}
\begin{{document}}

{}

\end{{document}}"""


def generate_latex(method, features):
    reduction_methods = ["0", "pca", "umap"]
    scaling_methods = ["0", "zscore"]  # "0" represents no scaling
    image_blocks = []
    image_folder = f"fig_{method}_{features}_selection"
    for reduction in reduction_methods:
        for scale in scaling_methods:
            # Find the corresponding files
            base_filename = f"scper=0_scac=0_scfeature={scale}_reduction_method={reduction}" 
            
            # Search for matching files in the directory
            files = [f for f in os.listdir(image_folder) if base_filename in f]
            
            # Ensure pairs exist (map and cluster images)
            for f in sorted(files):
                if "cluster" in f:
                    continue  # Skip cluster here, as we pair below
                cluster_f = f.replace("scper=0", "cluster_scper=0")  # Assuming consistent naming
                if cluster_f in files:
                    image_path = os.path.join(image_folder, f).replace("\\", "/")
                    cluster_image_path = os.path.join(image_folder, cluster_f).replace("\\", "/")
                    image_blocks.append(
                        f"""
                        \\begin{{minipage}}{{0.48\\textwidth}}
                        \\includegraphics[width=\\linewidth]{{{image_path}}}
                        \\end{{minipage}}
                        \\begin{{minipage}}{{0.48\\textwidth}}
                        \\includegraphics[width=\\linewidth]{{{cluster_image_path}}}
                        \\end{{minipage}}
                        """
                    )
    
    latex_code = template.format("\n".join(image_blocks))
    output_file = f"figures_{method}_{features}.tex"
    with open(output_file, "w") as f:
        f.write(latex_code)
    print(f"Generated LaTeX file: {output_file}")

if __name__=="__main__":
    method=sys.argv[1]
    features = sys.argv[2]
    
    generate_latex(method, features)
    