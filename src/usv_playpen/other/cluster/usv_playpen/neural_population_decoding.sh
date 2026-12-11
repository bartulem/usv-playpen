#!/bin/bash
#SBATCH --job-name=neural_population_decoding
#SBATCH --output=logs/neural_population_decoding_%A_%a.out
#SBATCH --error=logs/neural_population_decoding_%A_%a.err
#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --mail-user=nsurname@domain.edu
#SBATCH --mail-type=FAIL

# One recording day of the population content decoding per array task: the ridge probe, then the decode
# (observed scores, shift nulls, unique contributions and the size- and rate-matched curves).
#
# Usage:
#   1. after the cohort run is consolidated, assemble every recording day once (about a minute per day;
#      writes <population_dir>/assembly/<rec_date>.pkl and assembly_summary.csv):
#        python -m usv_playpen.neural_modeling.main_neural_population_dispatcher assemble \
#            --results-directory <results_dir> --output-directory <population_dir> \
#            --exclude-recording-days <YYYYMMDD ...>
#   2. submit one task per assembled day from a directory holding a logs/ subdirectory (SLURM opens the
#      --output/--error files below before this script runs), N being the number of files in
#      <population_dir>/assembly:
#        mkdir -p logs && sbatch --array=0-<N-1> neural_population_decoding.sh <population_dir> <cohort_table>
#      Task i takes the i-th assembled day in ascending date order. Each task runs under the shipped
#      neural-modeling and population settings, which must be the ones `assemble` ran under (a stored
#      assembly built under other settings, or another unit selection, is refused); DATA_ROOT below must
#      be the data root of the cohort run. Days named in EXCLUDED_DAYS are recorded in the provenance and
#      should repeat the ones given to `assemble`:
#        EXCLUDED_DAYS="20250909" sbatch --array=0-<N-1> neural_population_decoding.sh ...
#
# A task that fails or times out is resubmitted with the same index and starts the day again.
# A day none of whose units pass the unit selection has no population to decode, and its task fails.
# Per task: logs/neural_population_decoding_<job>_<task>.out; the day's outputs are
# <population_dir>/ridge_probe_<rec_date>.csv, population_decode_<rec_date>.pkl,
# population_decode_<rec_date>.csv and matched_curves_<rec_date>.csv.

POPULATION_DIR=$1
COHORT_TABLE=$2
if [ -z "$POPULATION_DIR" ] || [ -z "$COHORT_TABLE" ]; then
  echo "Usage: sbatch --array=0-<N-1> neural_population_decoding.sh <population_dir> <cohort_table>"
  exit 1
fi

EXPERIMENTER_ID="Name"
USV_PLAYPEN_PATH="/usr/people/nsurname/usv-playpen/"
DATA_ROOT="/mnt/cup/labs/falkner/$EXPERIMENTER_ID/Data"
ASSEMBLY_DIRECTORY="assembly"
EXCLUDED_DAYS=${EXCLUDED_DAYS:-}

mkdir -p logs

set -e

# Environment
source ${USV_PLAYPEN_PATH}.venv/bin/activate

export PYTHONUNBUFFERED=1
export JAX_PLATFORMS=cpu
export MPLBACKEND=Agg
# One BLAS thread per process: the spawned worker pools run one single-threaded fit each, and a pool
# of eight workers that each start a node-sized thread pool oversubscribes the task's CPUs many times over.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# The task's recording day: the i-th stored assembly, in ascending date order.
mapfile -t ASSEMBLIES < <(ls "$POPULATION_DIR/$ASSEMBLY_DIRECTORY"/*.pkl | sort)
if [ "$SLURM_ARRAY_TASK_ID" -ge "${#ASSEMBLIES[@]}" ]; then
  echo "task ${SLURM_ARRAY_TASK_ID} has no assembled day: ${#ASSEMBLIES[@]} in $POPULATION_DIR/$ASSEMBLY_DIRECTORY"
  exit 1
fi
REC_DATE=$(basename "${ASSEMBLIES[$SLURM_ARRAY_TASK_ID]}" .pkl)

echo "node=$(hostname)  task=${SLURM_ARRAY_TASK_ID}  rec_date=${REC_DATE}  cpus=${SLURM_CPUS_PER_TASK}"

for STAGE in probe decode; do
  python -m usv_playpen.neural_modeling.main_neural_population_dispatcher "$STAGE" \
      --output-directory "$POPULATION_DIR" \
      --cohort-table "$COHORT_TABLE" \
      --rec-date "$REC_DATE" \
      --data-root "$DATA_ROOT" \
      --exclude-recording-days $EXCLUDED_DAYS
done
