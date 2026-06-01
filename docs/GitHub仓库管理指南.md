# GitHub 仓库管理指南

本文档记录本工程与 GitHub 相关的配置、体积评估、忽略规则及推送流程，便于后续协作与迁移时查阅。

**最后更新**：2026-06-01  
**当前分支**：`mxz_0312`  
**Fork 地址**：https://github.com/isMengxiao/openpi

---

## 1. 工程体积评估

### 1.1 磁盘占用概览

| 目录 / 文件 | 大小 | 是否适合上传 GitHub |
|-------------|------|---------------------|
| `openpi-assets/` | ~98 GB | ❌ 否（模型权重与数据集） |
| `pi0_fast_libero.zip` | ~11 GB | ❌ 否（本地压缩包） |
| 根目录 `.venv/` | ~9.2 GB | ❌ 否（虚拟环境，已忽略） |
| `examples/libero/.venv/` | ~4.5 GB | ❌ 否（虚拟环境，已忽略） |
| `third_party/`（submodule 工作区） | ~842 MB | ⚠️ 仅 submodule 指针入库 |
| 源码 + 脚本 + 文档 | ~2 MB | ✅ 是 |
| `.git/` 对象库（pack） | ~25 MB | ✅ 是 |

`openpi-assets/` 主要构成：

- `checkpoints/pi05_libero_lora` — ~62 GB
- `checkpoints/pi05_libero` — ~12 GB
- `checkpoints/pi05_droid` — ~12 GB
- `lerobot/` — ~5.9 GB

### 1.2 结论

- **工作区总大小约 123 GB**，不适合整体上传到 GitHub。
- **纯代码与文档（约几十 MB）** 完全适合 GitHub。
- Git 历史中无超过 GitHub 100 MB 单文件限制的大文件；当前跟踪文件约 140 个。

### 1.3 大文件存放建议

模型权重、数据集、压缩包等应使用外部存储，并在 README 或文档中注明下载方式，例如：

- Hugging Face Hub
- Google Drive / 网盘
- S3 / OSS 等对象存储

---

## 2. 仓库归属与 Remote 配置

### 2.1 仓库关系

| 项目 | 说明 |
|------|------|
| **上游官方仓库** | [Physical-Intelligence/openpi](https://github.com/Physical-Intelligence/openpi) |
| **个人 Fork** | [isMengxiao/openpi](https://github.com/isMengxiao/openpi) |
| **本地分支** | `mxz_0312` |
| **Git 提交身份** | `Mxzhang_64 <mxzhangice@gmail.com>`（global 配置） |

历史提交主要来自 Physical Intelligence 团队（如 Kevin Black / kvablack）；本地自定义改动以 `mxz_0312` 分支上的 commit 记录为准。

### 2.2 Remote 一览

```bash
# 查看当前 remote
git remote -v
```

| Remote | 地址 | 用途 |
|--------|------|------|
| `origin` | `https://ghfast.top/https://github.com/Physical-Intelligence/openpi.git` | 拉取上游（经 ghfast 镜像加速） |
| `fork` | `git@github.com:isMengxiao/openpi.git` | 推送到个人 Fork（SSH） |

### 2.3 首次配置 Fork Remote（参考）

若在新机器上 clone 后需重新配置：

```bash
git remote add fork git@github.com:isMengxiao/openpi.git
git push -u fork mxz_0312
```

---

## 3. `.gitignore` 规则

以下规则已写入 `.gitignore`，防止大文件被误提交：

```gitignore
# Data directories.
assets/
checkpoints/
data/
wandb/
openpi-assets/
logs/

# Large local archives.
*.zip
```

### 3.1 绝对不要 `git add` 的内容

- `openpi-assets/`（模型 checkpoint、LeRobot 数据等）
- `pi0_fast_libero.zip` 及任意大型 `.zip`
- `.venv/`、`examples/libero/.venv/`
- `data/`、`checkpoints/`、`logs/`

### 3.2 验证忽略规则是否生效

```bash
git check-ignore -v openpi-assets/checkpoints pi0_fast_libero.zip logs/
```

### 3.3 安全提交示例

仅添加源码、脚本、文档与配置文件：

```bash
git add .gitignore src/ scripts/ examples/ docs/ pyproject.toml uv.lock run_*.sh uv_run.sh
git status   # 确认无大文件出现在 staged 列表中
git commit -m "your message"
git push fork mxz_0312
```

---

## 4. 推送流程记录

### 4.1 2026-06-01 首次推送到 Fork

**Commit**：`d1eef89` — *Add pi0.5 Libero fine-tuning customizations and local dev tooling.*

**推送分支**：`mxz_0312` → https://github.com/isMengxiao/openpi/tree/mxz_0312

**包含内容（26 个文件）**：

- 源码：`src/openpi/models/ldp_modules.py` 及 pi0 / training 相关改动
- 脚本：`scripts/finetune_pi05_libero_goal_modified.py`、`run_*.sh`、`uv_run.sh`
- 文档：`docs/` 下架构说明、推理路径、微调指南等
- 配置：`.gitignore`、`pyproject.toml`、`uv.lock`

**未包含**：`openpi-assets/`、`pi0_fast_libero.zip`、`logs/`、虚拟环境

### 4.2 推送方式说明

| 方式 | 结果 |
|------|------|
| HTTPS 直连 `github.com` | ❌ 连接超时 |
| ghfast 镜像 HTTPS push | ❌ 无法交互式输入凭据 |
| **SSH** `git@github.com:isMengxiao/openpi.git` | ✅ 成功（已认证为 isMengxiao） |

**推荐**：向 Fork 推送一律使用 SSH：

```bash
git push fork mxz_0312
```

### 4.3 日常开发推送

```bash
# 1. 确认状态
git status

# 2. 选择性暂存（避免 git add .）
git add <files>

# 3. 提交
git commit -m "描述本次改动"

# 4. 推送到 Fork
git push fork mxz_0312
```

### 4.4 向上游同步（可选）

```bash
git fetch origin
git merge origin/main   # 或 rebase，按团队习惯选择
```

### 4.5 向官方仓库提 PR

Fork 推送完成后，可在 GitHub 创建 Pull Request：

https://github.com/isMengxiao/openpi/pull/new/mxz_0312

目标仓库为 `Physical-Intelligence/openpi`（需有相应权限或由维护者 review）。

---

## 5. GitHub 限制速查

| 限制项 | 说明 | 本工程状态 |
|--------|------|------------|
| 单文件硬限制 | 100 MB | ✅ 无超标文件 |
| 建议仓库体积 | < 1 GB | ✅ 纯代码约几十 MB |
| Submodule | `third_party/aloha`、`third_party/libero` | 克隆后需 `git submodule update --init` |

---

## 6. 常见问题

### Q1：`git push` 到 origin 失败？

`origin` 指向 Physical-Intelligence 官方仓库，无写权限时会失败。应推送到 `fork`：

```bash
git push fork mxz_0312
```

### Q2：`git add .` 后 staged 里出现 GB 级文件？

立即取消暂存并检查 `.gitignore`：

```bash
git reset HEAD <path>
```

确认 `openpi-assets/`、`*.zip`、`logs/` 已在 `.gitignore` 中。

### Q3：clone 后 submodule 为空？

```bash
git submodule update --init --recursive
```

### Q4：HTTPS 无法 push，SSH 可以？

本环境已配置 SSH 密钥并绑定 GitHub 账号 `isMengxiao`。推送 Fork 请使用 `fork` remote（SSH URL）。

---

## 7. 相关文档

- [全量微调模型运行逻辑指南](./全量微调模型运行逻辑指南.md)
- [架构与流程说明](./架构与流程说明.md)
- [pi05 Libero 推理路径说明](./pi05_libero_inference_paths.md)
