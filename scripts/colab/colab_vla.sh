#!/bin/bash
# whole VLA baseline on one Colab L4, each stage skipped when its output exists; stage markers go to /content/vla.log
#   rollouts (system python, compiled MPC) || openpi setup -> LeRobot dataset -> norm stats -> pi0 LoRA STEPS -> eval
set -uo pipefail
STEPS=${STEPS:-4000}
# VLA_RUN (HF prefix, default vla_run) and VLA_XI (demonstration draws per oracle record, default 16) select a run
export VLA_RUN=${VLA_RUN:-vla_run}
C=/content/spec2mpc
OP=/content/openpi
export HF_LEROBOT_HOME=/content/lerobot TMPDIR=/tmp
log() { echo "STAGE $* $(date -Is)" >> /content/vla.log; }
log start
# HF backup (vla_backup.sh, needs HF_TOKEN in the environment): restore it on a fresh VM, then keep it current
if python3 -c "from huggingface_hub import HfApi; HfApi().whoami()" > /dev/null 2>&1; then
  python3 - <<'EOF'
import os, shutil
from huggingface_hub import HfApi, snapshot_download
P, OP = os.environ.get("VLA_RUN", "vla_run"), "/content/openpi"
fs = [f for f in HfApi().list_repo_files("ShayManor/Spec2MPC", repo_type="dataset") if f.startswith(P + "/")]
steps = sorted({int(f.split("/")[2]) for f in fs if f.startswith(P + "/ckpt/")})
pats = [P + "/vla_rec.pt", P + "/norm/*", P + "/eval_nav/*"] + ([f"{P}/ckpt/{steps[-1]}/*"] if steps else [])
d = snapshot_download("ShayManor/Spec2MPC", repo_type="dataset", allow_patterns=pats, local_dir="/content/hf_restore") + "/" + P
for src, dst in ((d + "/vla_rec.pt", "/content/vla_rec.pt"), (d + "/norm", OP + "/assets/pi0_kart_lora"),
                 (d + "/eval_nav/chunks", "/content/eval_nav/chunks")) + tuple(
        (f"{d}/ckpt/{s}", f"{OP}/checkpoints/pi0_kart_lora/run1/{s}") for s in steps[-1:]):
    if os.path.exists(src) and not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        (shutil.copytree if os.path.isdir(src) else shutil.copy)(src, dst)
EOF
  pgrep -f "vla_backu[p].sh" > /dev/null || nohup bash $C/scripts/colab/vla_backup.sh > /dev/null 2>&1 &
  log restored
fi
pip install -q hydra-core "zarr<3" > /content/pip.log 2>&1
( cd $C && [ -f /content/vla_rec.pt ] || VLA_REC=/content/vla_rec.pt PYTHONPATH=$C python scripts/gen_vla_data.py \
    data/oracle/train spec2mpc/kart_vla ${VLA_XI:-16} cuda > /content/gen_vla.log 2>&1 ) &
GEN=$!
( grep -q "vla setup done" /content/vla_setup.log 2>/dev/null || bash $C/scripts/colab/vla_setup.sh > /content/vla_setup.log 2>&1
  cd $OP && uv pip install --python .venv/bin/python httpx scikit-learn >> /content/vla_setup.log 2>&1 &&
  uv pip install --python .venv/bin/python --no-deps "sentence-transformers>=6.2.0" >> /content/vla_setup.log 2>&1 ) &
SET=$!
wait $GEN || { log FAIL rollouts; exit 1; }
log rollouts_done
wait $SET || { log FAIL setup; exit 1; }
log setup_done
PY=$OP/.venv/bin/python
cd $C
[ -f $HF_LEROBOT_HOME/spec2mpc/kart_vla/meta/info.json ] || VLA_REC=/content/vla_rec.pt PYTHONPATH=$C $PY \
  scripts/gen_vla_data.py data/oracle/train spec2mpc/kart_vla ${VLA_XI:-16} cuda > /content/gen_vla2.log 2>&1 || { log FAIL dataset; exit 1; }
log dataset_done
cd $OP
[ -f assets/pi0_kart_lora/spec2mpc/kart_vla/norm_stats.json ] || PYTHONPATH=$C $PY $C/scripts/colab/openpi_kart.py norm \
  > /content/norm.log 2>&1 || { log FAIL norm; exit 1; }
log norm_done
CK=$OP/checkpoints/pi0_kart_lora/run1
if [ ! -d $CK/$((STEPS - 1)) ]; then
  R=; [ -d $CK ] && R=resume
  XLA_PYTHON_CLIENT_MEM_FRACTION=0.85 BATCH=8 SAVE_INTERVAL=1000 PYTHONPATH=$C $PY $C/scripts/colab/openpi_kart.py \
    train $STEPS $R > /content/train.log 2>&1 || { log FAIL train; exit 1; }
fi
log train_done
cd $C
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 PYTHONPATH=$C $PY scripts/run_eval.py device=cuda oracle_root=data/oracle \
  out_dir=/content/eval_nav group=n chunk=24 "seeds=[0]" "methods=[vla]" vla.checkpoint=$CK/$((STEPS - 1)) \
  > /content/w_vla.log 2>&1 || { log FAIL eval; exit 1; }
log eval_done
