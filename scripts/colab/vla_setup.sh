#!/bin/bash
# Colab: openpi (pi0) venv with spec2mpc installed into it, for the VLA baseline. Log: /content/vla_setup.log
set -e
cd /content
# a fresh VM may already hold openpi/{assets,checkpoints} restored from HF: clone beside it and merge them in
[ -f openpi/pyproject.toml ] || { git clone --recurse-submodules https://github.com/Physical-Intelligence/openpi.git openpi.src &&
  { [ ! -d openpi ] || cp -a openpi/. openpi.src/; } && rm -rf openpi && mv openpi.src openpi; }
cd openpi
command -v uv >/dev/null || pip install -q uv
GIT_LFS_SKIP_SMUDGE=1 uv sync --python 3.11
uv pip install --python .venv/bin/python --no-deps -e /content/spec2mpc
uv pip install --python .venv/bin/python hydra-core omegaconf pyarrow "zarr<3" huggingface_hub
.venv/bin/python -c "import jax, torch, spec2mpc, lerobot; print(jax.devices(), torch.__version__, torch.cuda.is_available())"
echo "vla setup done"
