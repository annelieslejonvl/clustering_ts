bash_script = """#!/bin/bash

# Check if feature parameter is provided
if [ -z "$1" ]; then
  echo "Usage: $0 <feature_parameter>"
  exit 1
fi

FEATURE_PARAM=$1
OUTPUT_FILE="${FEATURE_PARAM}.csv"

# Initialize output file with header
echo "config1,config2,combine_mode,score" > "$OUTPUT_FILE"

# Define clustering algorithms and distance metrics
ALGORITHMS=("KMeans" "Spectral")
METRICS=("euclidean" "dtw")
COMBINE_MODES=("mode" "weights")

# Loop over all combinations
for algo1 in "${ALGORITHMS[@]}"; do
  for metric1 in "${METRICS[@]}"; do
    for algo2 in "${ALGORITHMS[@]}"; do
      for metric2 in "${METRICS[@]}"; do
        for mode in "${COMBINE_MODES[@]}"; do
          CONFIG1="${algo1}_${metric1}"
          CONFIG2="${algo2}_${metric2}"
          echo "Running: $CONFIG1 + $CONFIG2 with combine_mode=$mode"
          SCORE=$(python3 cluster_ensemble.py --input_file ts_"matrix_${FEATURE_PARAM}_normed.csv" --config1 "$CONFIG1" --config2 "$CONFIG2" --combine_mode "$mode" | tail -n 1)
          echo "$CONFIG1,$CONFIG2,$mode,$SCORE" >> "$OUTPUT_FILE"
        done
      done
    done
  done
done
"""

with open("run_cluster_ensemble.sh", "w") as f:
    f.write(bash_script)

print("Bash script 'run_cluster_ensemble.sh' has been generated.")

