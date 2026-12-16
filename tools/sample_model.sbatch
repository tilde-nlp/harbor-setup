#!/bin/bash
# Sample a model dir on training prompts (tools/sample_model.py): one vLLM engine, tp 4, on 4 GCDs of one node.
# From the repo root on LUMI:
#     mkdir -p samples
#     MODEL=$PWD/tildeopen_think sbatch tools/sample_model.sbatch [sample_model.py options, e.g. --prompts 32]
#  -> samples/<model dir name>-<jobid>.jsonl, log samples/sample_model-<jobid>.out
# DATA: the parquet (default data/so_openq_points/train.parquet). SCRIPT: the script (default tools/sample_model.py).
# Time: ~15 min to load a 30B model, then as long as the longest response (16,384 tokens: ~10 min).
#
#SBATCH --job-name=sample_model
#SBATCH --account=project_465003062
#SBATCH --partition=dev-g
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=28
#SBATCH --mem=240G
#SBATCH --time=01:00:00
#SBATCH --exclude=nid[005018-005021]
#SBATCH --output=samples/%x-%j.out
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
: "${MODEL:?set MODEL to the model directory}"
: "${DATA:=$ROOT/data/so_openq_points/train.parquet}"
: "${SCRIPT:=tools/sample_model.py}"
: "${SANDBOX:=$ROOT/multitorch_sandbox.sif}"
OUT="$ROOT/samples/$(basename "$MODEL")-${SLURM_JOB_ID:-manual}.jsonl"

srun singularity exec -B /var/spool/slurmd,/scratch/project_465003062,/pfs "$SANDBOX" bash -c "
  . /opt/venv/bin/activate
  export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 HF_HOME=$ROOT/hf VLLM_WORKER_MULTIPROC_METHOD=spawn
  export HIP_VISIBLE_DEVICES=\${ROCR_VISIBLE_DEVICES:-0,1,2,3}; unset ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
  cd $ROOT && python $SCRIPT --model $MODEL --data $DATA --out $OUT $*"
