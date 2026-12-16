#!/bin/bash
#SBATCH -J vlcv5_vllm_bm
#SBATCH -A scholar
#SBATCH -p spark-batch
#SBATCH -N 8
#SBATCH --ntasks-per-node=1
#SBATCH -c 20
#SBATCH --gres=gpu:1
#SBATCH --mem=100G
#SBATCH -t 01:00:00
#SBATCH -o /scratch/scholar/manors/languagespec/vlc_v5/logs/vllm_bm-%j.out
set -u
L=/scratch/scholar/manors/languagespec
V=$L/sfthr/venv/bin/python
export HF_HOME=$L/hf HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$L/vlc_v5/scripts:$L/code_repo_head
srun --ntasks=8 --ntasks-per-node=1 bash -c '
  L=/scratch/scholar/manors/languagespec
  V=$L/sfthr/venv/bin/python
  echo "$(date -Is) rank=$SLURM_PROCID host=$(hostname)"
  read FREE TOT < <($V -c "import torch; f,t=torch.cuda.mem_get_info(); print(f/2**30, t/2**30)")
  echo "rank=$SLURM_PROCID cuda free ${FREE}/${TOT} GiB"
  export VLLM_UTIL=$(python3 -c "print(round(min(0.65, (float(\"${FREE}\") - 10) / float(\"${TOT}\")), 3))")
  $V -u $L/vlc_v5/scripts/vlcv5_rft_vllm.py --domains barn,metaworld --shard "${SLURM_PROCID}/8"
'
cat $L/vlc_v5/rft_barn/samples_sh*.jsonl > $L/vlc_v5/rft_barn/samples_all.jsonl
cat $L/vlc_v5/rft_mw/samples_sh*.jsonl > $L/vlc_v5/rft_mw/samples_all.jsonl
echo "$(date -Is) DONE barn=$(wc -l < $L/vlc_v5/rft_barn/samples_all.jsonl) mw=$(wc -l < $L/vlc_v5/rft_mw/samples_all.jsonl)"
