# Pi0.5 全量微调配置对比（OpenPI 原生 vs 当前工程）

本文对比以下两种“全量 pi0.5”训练设置：

- OpenPI 原生 `pi05_libero`（仓库默认配置）
- 当前工程常用脚本下的全量训练（支持外部数据集路径 + 50k steps）

## 1. 核心配置对比

| 项目 | OpenPI 原生全量 (`pi05_libero`) | 当前工程全量（推荐） |
| --- | --- | --- |
| 配置名 | `pi05_libero` | `pi05_libero`（或 `pi05_libero_ldp_mvp`） |
| 数据集 repo_id | `physical-intelligence/libero` | 可由 `LEROBOT_REPO_ID` 指定；或用 `LEROBOT_DATASET_PATH` 自动解析 |
| 数据集本地路径 | 由 `HF_LEROBOT_HOME + repo_id` 决定 | 同左，但新增单参入口 `LEROBOT_DATASET_PATH` |
| 初始权重 | `gs://openpi-assets/checkpoints/pi05_base/params` | 常用本地路径 `./openpi-assets/checkpoints/pi05_libero/params`（可改） |
| 全局 batch size | 256（默认） | 由脚本 `BATCH_SIZE` 控制（按显存调） |
| 训练步数 | `30_000` | 新增 `NUM_TRAIN_STEPS` 外部参数（全量默认 `50_000`） |
| EMA | `ema_decay=0.999` | 由 `DISABLE_EMA` 控制，建议全量训练保持开启 |
| 优化器 | AdamW + `clip_grad_norm=1.0` | 与原生一致（除非手动改） |
| 学习率策略 | Cosine，`peak_lr=5e-5` | 与原生一致（除非手动改） |
| FSDP | 由 `fsdp_devices` 控制 | 由 `FSDP_DEVICES` 外部参数控制 |

## 2. 你当前新增的外部参数接口

### 2.1 数据集路径接口

新增变量：

- `LEROBOT_DATASET_PATH=/abs/path/to/lerobot/<org>/<dataset>`

作用：

- 自动解析为 `LEROBOT_HOME + LEROBOT_REPO_ID`，无需手改脚本内部路径。
- 兼容原有 `LEROBOT_HOME` / `LEROBOT_REPO_ID` 写法。

### 2.2 训练步数接口

新增变量：

- `NUM_TRAIN_STEPS`

行为：

- `FULL_FINETUNE=true` 时默认 `50000`
- 非全量（LoRA）默认 `30000`
- 可手动覆盖，例如 `NUM_TRAIN_STEPS=60000`

## 3. 推荐命令（全量 + 全数据 + 50k）

```bash
CUDA_VISIBLE_DEVICES=0,1 \
FULL_FINETUNE=true \
BASE_CONFIG_NAME=pi05_libero \
LEROBOT_DATASET_PATH=/data/lerobot/mxzhang/libero_all \
NUM_TRAIN_STEPS=50000 \
BATCH_SIZE=48 \
FSDP_DEVICES=2 \
NUM_WORKERS=8 \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
WANDB_ENABLED=true \
DISABLE_EMA=false \
bash run_finetune_pi05_4gpu.sh
```

## 4. 若切到 LDP MVP 全量

仅替换：

- `BASE_CONFIG_NAME=pi05_libero_ldp_mvp`

建议：

- 在同显存条件下，LDP 版本比原生全量更吃显存，`BATCH_SIZE` 通常需要更保守。
