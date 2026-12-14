#!/bin/bash
# Train one DALE-CT model on one node with 8 GPUs (the paper's setup: 8 GPUs x 64 slabs
# = a global batch of 512). Fill in the placeholders for your cluster, then:
#
#   MODEL=d2 sbatch examples/slurm_train.sbatch      # u, g1, g2, d1 or d2
#
# The job runs train_lejepa.py once per GPU (srun ranks) inside a container built from
# the Dockerfile in this repository. It resumes from the latest checkpoint in
# $DALECT_OUTPUT_ROOT/DALE-CT-<MODEL>/ when re-submitted, and exits 0 only when the run
# has written its DONE file (training complete).
#
# Resume reads the run directory's config.yaml, written at the first launch: config
# edits do not reach a run that has already started.
#
#SBATCH --job-name=dale-ct-train
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=8
#SBATCH --gres=gpu:8
#SBATCH --cpus-per-task=16
#SBATCH --time=3-00:00:00
#SBATCH --output=dale-ct-train-%j.out
##SBATCH --partition=<your partition>
##SBATCH --account=<your account>

set -uo pipefail

MODEL=${MODEL:?set MODEL to u, g1, g2, d1 or d2}
case "$MODEL" in u|g1|g2|d1|d2) ;; *) echo "MODEL must be u, g1, g2, d1 or d2 (got $MODEL)"; exit 1 ;; esac

# --- placeholders -----------------------------------------------------------
CONTAINER=${CONTAINER:-<registry>/<image>:<tag>}   # built from ./Dockerfile
HOST_DATA=${HOST_DATA:-/path/to/data}               # holds ctrate_train_shards/ (and _rexpos/)
HOST_OUTPUT=${HOST_OUTPUT:-/path/to/outputs}        # run directories are written here
HOST_REPO=${HOST_REPO:-$PWD}                        # this repository
# ----------------------------------------------------------------------------

export DALECT_DATA_ROOT=/data
export DALECT_OUTPUT_ROOT=/outputs
CONFIG=configs/pretrain/dale_ct_${MODEL}.yaml
RUN_DIR=${HOST_OUTPUT}/DALE-CT-${MODEL^^}

if [ -f "${RUN_DIR}/DONE" ]; then
  echo "$(date): ${RUN_DIR}/DONE exists: training is complete."
  exit 0
fi

export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$((SLURM_JOB_ID % 16384 + 49152))
# NCCL operation timeout in seconds (read by utils/dist_utils.py; default 600).
export NCCL_TIMEOUT_S=${NCCL_TIMEOUT_S:-3600}

# The srun container flags below are those of the pyxis/enroot plugin; with Apptainer,
# wrap the command in `apptainer exec --nv --bind ...` instead.
srun --kill-on-bad-exit=1 \
     --container-image="$CONTAINER" \
     --container-mounts="${HOST_REPO}:/repo,${HOST_DATA}:/data,${HOST_OUTPUT}:/outputs" \
     --no-container-mount-home \
     bash -c 'export RANK=$SLURM_PROCID LOCAL_RANK=$SLURM_LOCALID WORLD_SIZE=$SLURM_NTASKS; \
              cd /repo && python -u train_lejepa.py --train_config_file '"$CONFIG"
status=$?

if [ -f "${RUN_DIR}/DONE" ]; then
  echo "$(date): training complete."
  exit 0
fi
echo "$(date): no DONE file (time limit or crash, srun exit $status); re-submit to resume."
exit 1
