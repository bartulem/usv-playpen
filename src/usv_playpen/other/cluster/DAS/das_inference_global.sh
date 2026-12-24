#!/bin/bash

# Usage: bash das_inference_global.sh

# -------------------------------------------------- #
# ------------- SELECT HYPER-PARAMETERS ------------ #

EXPERIMENTER_ID="Name"
CUP_ROOT_DIR="falkner/$EXPERIMENTER_ID/Data"
WORK_DIR="/mnt/cup/labs/falkner/$EXPERIMENTER_ID/DAS"
AUDIO_CH_NUM=24
CPUS_PER_TASK=1
# DAS holds one whole channel's predictions in memory until it writes them:
# ~23 GB and ~12 min on one CPU core for a 20-minute channel sampled at 250 kHz.
MEMORY_PER_CPU="32G"
TIME_RESTRICTION="00:40:00"
EMAIL_ADDRESS="nsurname@domain.edu"
EMAIL_TYPE="NONE"
# DAS is a dependency of usv-playpen, so the job runs it from that environment.
USV_PLAYPEN_PATH="/usr/people/nsurname/usv-playpen"
DAS_CONFIDENCE_THRESHOLD=0.5
DAS_SEGMENT_MIN_LEN_MS=15
DAS_SEGMENT_FILL_GAP_MS=15
DAS_BATCH_SIZE=48

# -------------------------------------------------- #
# ---------------- CREATE JOB SCRIPT --------------- #

JOB_SCRIPT="$WORK_DIR/das_inference_settings.sh"

mkdir -p "$WORK_DIR/logs"

touch "$JOB_SCRIPT"
echo "#!/bin/bash" > "$JOB_SCRIPT"
echo "#SBATCH --job-name=das_inference" >> "$JOB_SCRIPT"
echo "#SBATCH --output=$WORK_DIR/logs/das_inference_%j.out" >> "$JOB_SCRIPT"
echo "#SBATCH --error=$WORK_DIR/logs/das_inference_%j.err" >> "$JOB_SCRIPT"
echo "#SBATCH --cpus-per-task=$CPUS_PER_TASK" >> "$JOB_SCRIPT"
echo "#SBATCH --mem-per-cpu=$MEMORY_PER_CPU" >> "$JOB_SCRIPT"
echo "#SBATCH --time=$TIME_RESTRICTION" >> "$JOB_SCRIPT"
echo "#SBATCH --mail-type=$EMAIL_TYPE" >> "$JOB_SCRIPT"
echo "#SBATCH --mail-user=$EMAIL_ADDRESS" >> "$JOB_SCRIPT"
echo "" >> "$JOB_SCRIPT"
echo "das_confidence_threshold=$DAS_CONFIDENCE_THRESHOLD" >> "$JOB_SCRIPT"
echo "das_segment_min_len_ms=$DAS_SEGMENT_MIN_LEN_MS" >> "$JOB_SCRIPT"
echo "das_segment_fill_gap_ms=$DAS_SEGMENT_FILL_GAP_MS" >> "$JOB_SCRIPT"
echo "das_batch_size=$DAS_BATCH_SIZE" >> "$JOB_SCRIPT"
echo "" >> "$JOB_SCRIPT"
echo "das_model_base=\"$WORK_DIR/model_2024-03-25/20240325_073951\"" >> "$JOB_SCRIPT"
echo "inference_file=\$(ls /mnt/cup/labs/$CUP_ROOT_DIR/\$1/audio/hpss_filtered/*.wav | sort | sed -n \"\$2 p\")" >> "$JOB_SCRIPT"
echo "" >> "$JOB_SCRIPT"
echo "echo \"Performing DAS inference on \$inference_file.\"" >> "$JOB_SCRIPT"
echo "" >> "$JOB_SCRIPT"
echo "source $USV_PLAYPEN_PATH/.venv/bin/activate" >> "$JOB_SCRIPT"
echo "" >> "$JOB_SCRIPT"
echo "python -m das.cli predict --data-dir \"\$inference_file\" --checkpoint \"\${das_model_base}_model.h5\" --output-dir \"/mnt/cup/labs/$CUP_ROOT_DIR/\$1/audio/das_annotations\" --segment-threshold-low \"\$das_confidence_threshold\" --segment-threshold-high \"\$das_confidence_threshold\" --min-syllable-ms \"\$das_segment_min_len_ms\" --fill-gap-ms \"\$das_segment_fill_gap_ms\" --batch-size \"\$das_batch_size\"" >> "$JOB_SCRIPT"

# -------------------------------------------------- #
# ---------------- CREATE JOB ARRAY ---------------- #

ARRAY_ARGS_FILE="$WORK_DIR/job_list.txt"

DIR_NUM=$(grep -c "^" "$ARRAY_ARGS_FILE")
NUM_JOBS=$((DIR_NUM*"$AUDIO_CH_NUM"))

echo "Jobs: $NUM_JOBS"

for i in $(seq 1 "$DIR_NUM");
do
    session_id=$(sed -n "$i p" $ARRAY_ARGS_FILE)
    session_id=$(echo "$session_id" | tr -d '\r\n')
	mkdir -p "/mnt/cup/labs/$CUP_ROOT_DIR/$session_id/audio/das_annotations"

    for j in $(seq 1 $AUDIO_CH_NUM);
    do
        sbatch "$JOB_SCRIPT" "$session_id" "$j"
    done
done
