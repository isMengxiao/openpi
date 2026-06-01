XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_libero --policy.dir=checkpoints/pi05_libero

export CUDA_VISIBLE_DEVICES=2
XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 uv run scripts/serve_policy.py policy:checkpoint --policy.config=pi05_libero --policy.dir=$HOME/workspace/workspace2/pi0_fast/openpi/openpi-assets/checkpoints/pi05_libero


export ALL_PROXY=http://127.0.0.1:59527
export http_proxy=http://127.0.0.1:59527
export https_proxy=http://127.0.0.1:59527


export https_proxy="http://10.39.10.174:7890"

export HF_ENDPOINT=https://hf-mirror.com

export http_proxy=http://10.39.9.43:6258
export https_proxy=http://10.39.9.43:6258