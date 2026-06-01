# π₀.5 + LIBERO 推理所需文件路径清单

> 生成日期：2026-05-22  
> 项目根目录：`/data2/mxzhang/workspace/workspace2/pi0_fast/openpi`  
> 符号链接：`/home/mxzhang/workspace/workspace2` → `/data2/mxzhang/workspace/workspace2`

---

## 1. 模型权重（必需）

### 1.1 π₀.5-LIBERO（JAX / 推荐，`uv run` 默认使用）

| 说明 | 路径 |
|------|------|
| **Checkpoint 根目录（主路径，推荐使用）** | `/data2/mxzhang/workspace/workspace2/pi0_fast/openpi/openpi-assets/checkpoints/pi05_libero` |
| 模型参数 `params/` | `/data2/mxzhang/workspace/workspace2/pi0_fast/openpi/openpi-assets/checkpoints/pi05_libero/params` |
| 归一化统计 `norm_stats.json` | `/data2/mxzhang/workspace/workspace2/pi0_fast/openpi/openpi-assets/checkpoints/pi05_libero/assets/physical-intelligence/libero/norm_stats.json` |
| 官方 GCS 源（自动下载用） | `gs://openpi-assets/checkpoints/pi05_libero` |

**缓存副本（内容与主路径相同，任选其一即可）：**

| 说明 | 路径 |
|------|------|
| 用户 cache | `/home/mxzhang/.cache/openpi/openpi-assets/checkpoints/pi05_libero` |
| data2 workspace cache | `/data2/mxzhang/workspace/.cache/openpi/openpi-assets/checkpoints/pi05_libero` |

---

### 1.2 π₀.5-LIBERO（PyTorch，可选）

| 说明 | 路径 |
|------|------|
| **Checkpoint 根目录** | `/data2/mxzhang/workspace/workspace2/pi0_fast/openpi/openpi-assets/checkpoints/pi05_libero_pytorch` |
| 权重 `model.safetensors`（约 6.8G） | `/data2/mxzhang/workspace/workspace2/pi0_fast/openpi/openpi-assets/checkpoints/pi05_libero_pytorch/model.safetensors` |
| 模型配置 | `/data2/mxzhang/workspace/workspace2/pi0_fast/openpi/openpi-assets/checkpoints/pi05_libero_pytorch/config.json` |
| 归一化统计 | `/data2/mxzhang/workspace/workspace2/pi0_fast/openpi/openpi-assets/checkpoints/pi05_libero_pytorch/assets/physical-intelligence/libero/norm_stats.json` |

---

### 1.3 其他相关 checkpoint（非 LIBERO 推理必需）

| 说明 | 路径 |
|------|------|
| π₀.5-DROID（JAX） | `/data2/mxzhang/workspace/workspace2/pi0_fast/openpi/openpi-assets/checkpoints/pi05_droid` |
| π₀ base（项目根目录副本） | `/data2/mxzhang/workspace/workspace2/pi0_fast/pi0_base` |
| π₀ base（cache） | `/home/mxzhang/.cache/openpi/openpi-assets/checkpoints/pi0_base` |

---

## 2. PaliGemma Tokenizer（必需，运行时自动加载）

> **说明**：PaliGemma 视觉/语言**权重已包含在** `pi05_libero` 的 `params/` 或 `model.safetensors` 中，**无需**单独下载 HF 权重。  
> 推理仅需 SentencePiece tokenizer 文件。

| 说明 | 路径 |
|------|------|
| **Tokenizer 文件（已缓存）** | `/home/mxzhang/.cache/openpi/big_vision/paligemma_tokenizer.model` |
| Tokenizer lock 文件 | `/home/mxzhang/.cache/openpi/big_vision/paligemma_tokenizer.lock` |
| 官方 GCS 源 | `gs://big_vision/paligemma_tokenizer.model` |
| data2 侧 cache（若存在） | `/data2/mxzhang/workspace/.cache/openpi/big_vision/paligemma_tokenizer.model` |

**OpenPI 默认缓存目录：**

| 环境变量 | 默认值 |
|----------|--------|
| `OPENPI_DATA_HOME` | 未设置时使用 `~/.cache/openpi` |
| 默认绝对路径 | `/home/mxzhang/.cache/openpi` |

---

## 3. LIBERO 仿真环境资源（推理必需）

| 说明 | 路径 |
|------|------|
| LIBERO 包根目录 | `/data2/mxzhang/workspace/workspace2/pi0_fast/openpi/third_party/libero` |
| benchmark 根目录 | `/data2/mxzhang/workspace/workspace2/pi0_fast/openpi/third_party/libero/libero/libero` |
| BDDL 任务定义 | `/data2/mxzhang/workspace/workspace2/pi0_fast/openpi/third_party/libero/libero/libero/bddl_files` |
| 初始状态 | `/data2/mxzhang/workspace/workspace2/pi0_fast/openpi/third_party/libero/libero/libero/init_files` |
| MuJoCo 场景资源（约 405M） | `/data2/mxzhang/workspace/workspace2/pi0_fast/openpi/third_party/libero/libero/libero/assets` |
| 用户配置文件 | `/home/mxzhang/.libero/config.yaml` |

**`~/.libero/config.yaml` 中记录的路径：**

```yaml
assets:       .../third_party/libero/libero/libero/./assets
bddl_files:   .../third_party/libero/libero/libero/./bddl_files
benchmark_root: .../third_party/libero/libero/libero
datasets:     .../third_party/libero/libero/libero/../datasets
init_states:  .../third_party/libero/libero/libero/./init_files
```

---

## 4. Python 虚拟环境（运行必需）

| 用途 | 路径 |
|------|------|
| OpenPI 主环境（策略服务 `uv run`） | `/data2/mxzhang/workspace/workspace2/pi0_fast/openpi/.venv` |
| LIBERO 评测客户端（`main.py`） | `/data2/mxzhang/workspace/workspace2/pi0_fast/openpi/examples/libero/.venv` |

---

## 5. 推理启动命令（路径引用）

### 终端 1：策略服务（JAX + pi05_libero）

```bash
cd /data2/mxzhang/workspace/workspace2/pi0_fast/openpi

export CUDA_VISIBLE_DEVICES=2   # 按需修改

XLA_PYTHON_CLIENT_MEM_FRACTION=0.4 uv run scripts/serve_policy.py \
  policy:checkpoint \
  --policy.config=pi05_libero \
  --policy.dir=/data2/mxzhang/workspace/workspace2/pi0_fast/openpi/openpi-assets/checkpoints/pi05_libero
```

### 终端 2：LIBERO 评测

```bash
cd /data2/mxzhang/workspace/workspace2/pi0_fast/openpi
source examples/libero/.venv/bin/activate
export PYTHONPATH=$PYTHONPATH:$PWD/third_party/libero
python examples/libero/main.py
```

### 已有快捷脚本

| 文件 | 路径 |
|------|------|
| 服务启动脚本 | `/data2/mxzhang/workspace/workspace2/pi0_fast/openpi/uv_run.sh` |

---

## 6. 训练 / 微调相关（推理不必需，仅供参考）

| 说明 | 路径 | 状态 |
|------|------|------|
| 自定义微调输出（空） | `.../checkpoints/pi05_libero/pi05_libero_goal_modified/` | 未完成 |
| LeRobot 数据集元信息 | `.../openpi-assets/lerobot/mxzhang/libero_goal_modified/meta/info.json` | 仅元数据 |
| LIBERO spatial 数据 | `/data2/mxzhang/workspace/workspace2/datasets/libero_spatial` | 约 5.9G |
| LIBERO goal 数据 | `/data2/mxzhang/workspace/workspace2/datasets/libero_goal_origin` | 约 6.0G |
| LIBERO goal no_noops | `/data2/mxzhang/workspace/workspace2/datasets/libero_goal_no_noops` | 约 1.8G |
| 微调预训练源（GCS） | `gs://openpi-assets/checkpoints/pi05_base/params` | 微调时用 |

---

## 7. 配置名称速查

| 用途 | `policy.config` / 训练 config 名 |
|------|----------------------------------|
| LIBERO 推理（π₀.5） | `pi05_libero` |
| serve_policy 默认 LIBERO（π₀-FAST，勿混用） | `pi0_fast_libero` |
| asset_id（加载 norm_stats） | `physical-intelligence/libero` |

---

## 8. 磁盘占用摘要（便于管理）

| 路径 | 约大小 |
|------|--------|
| `openpi-assets/checkpoints/`（合计） | 30G |
| `pi05_libero` | 12G |
| `pi05_libero_pytorch` | 6.8G |
| `pi05_droid` | 12G |
| `~/.cache/openpi` | 23G |
| `openpi/.venv` | 8.2G |
| `examples/libero/.venv` | 4.5G |

---

## 9. 检查清单（推理前快速核对）

- [ ] `pi05_libero/params/` 存在且约 12G
- [ ] `pi05_libero/assets/physical-intelligence/libero/norm_stats.json` 存在
- [ ] `~/.cache/openpi/big_vision/paligemma_tokenizer.model` 存在（约 4.2MB）
- [ ] `third_party/libero/libero/libero/bddl_files/` 含 libero_spatial 等子目录
- [ ] `git submodule` 已初始化（`third_party/libero`）
- [ ] 启动时显式指定 `--policy.config=pi05_libero`（不要用默认的 `pi0_fast_libero`）
