# GPT-600：从零构建 LLM

本项目用于学习从数据准备到模型构建、预训练的完整流程。目前提供可运行的 OLMo 风格预训练基线，以及三阶段继续预训练示例。

默认使用 [Dolma v1.7](https://huggingface.co/datasets/allenai/dolma) 的 100 篇文档和现成的 [OLMo tokenizer](https://huggingface.co/allenai/gpt-neox-olmo-dolma-v1_5)，不需要自行训练 tokenizer。数据和模型规模都很小，目标是跑通流程，而不是训练出实用的语言模型。

## 开始前

以下命令均在仓库根目录执行：

```bash
git clone git@github.com:Feaxure-fresh/Build-LLM-from-Scratch.git
cd Build-LLM-from-Scratch
python3.12 -m venv .venv
source .venv/bin/activate
PIP_CACHE_DIR="$PWD/.cache/pip" python -m pip install -r requirements.txt
```

首次运行请按步骤 1–3 下载公开样本并生成训练数据。步骤 1–3 的数据生成脚本不会覆盖已有输出；已有结果时跳过对应步骤。如需重新生成，先明确清理该步骤的输出。

## 流程总览

| 步骤 | 执行文件 | 得到什么 |
| --- | --- | --- |
| 1. 下载文本 | `scripts/download_sample.py` | 原始 JSONL 文档及下载记录 |
| 2. 清洗与划分 | `scripts/prepare_data.py` | 训练集、验证集及处理报告 |
| 3. 编码为 token | `scripts/tokenize_data.py` | tokenizer、二进制 token 分片及索引 |
| 4. 检查训练样本 | `scripts/read_pretraining_data.py` | 输入与预测目标的读取检查报告 |
| 5. 跑通单阶段预训练 | `scripts/pretrain.py` | 模型 checkpoint、训练指标和配置 |
| 6. 运行三阶段预训练 | `scripts/pretrain_stages.py` | 三个依次衔接的阶段及各自 checkpoint |

步骤 4 是读取检查，不生成训练必需的新数据。步骤 5 是独立的快速实验；步骤 6 可直接使用步骤 3 的数据，不依赖步骤 5 的 checkpoint。

## 1. 下载文本样本

从 Dolma 的 C4-filtered 数据中下载少量文档：

```bash
python scripts/download_sample.py
```

输出：

- `data/raw/dolma_c4_sample.jsonl`：原始文档，每行一条 JSON 记录。
- `data/raw/dolma_c4_sample.manifest.json`：来源、下载统计和校验信息。

**完成结果：** 默认示例保存 100 篇文档，供后续清洗使用。

## 2. 清洗、去重并划分数据

读取步骤 1 的文件，规范化文本、过滤短文档、去除完全重复的内容，再划分训练集和验证集：

```bash
python scripts/prepare_data.py
```

输出：

- `data/processed/train.jsonl`：清洗后的训练文档。
- `data/processed/validation.jsonl`：清洗后的验证文档。
- `results/preparation_report.json`：数量统计和校验信息。

**完成结果：** 当前示例得到 90 篇训练文档、10 篇验证文档。

## 3. 编码并写入 token 分片

使用 OLMo tokenizer 编码文档，在每篇文档末尾追加 EOS，并分别保存训练集和验证集：

```bash
python scripts/tokenize_data.py
```

首次执行需要从 Hugging Face 下载 tokenizer，之后可复用本地文件。

输出：

- `assets/tokenizer/`：tokenizer 及来源记录。
- `data/tokenized/train/part-*.npy`：训练 token 分片。
- `data/tokenized/validation/part-*.npy`：验证 token 分片。
- `data/tokenized/manifest.json`：分片顺序、token 数量和校验信息。
- 各 split 下的 `documents.jsonl`：文档在 token 流中的位置索引。
- `results/tokenization_report.json`：编码检查报告。

**完成结果：** 当前示例得到 40,472 个训练 token（3 个分片）和 4,685 个验证 token（1 个分片），可以交给训练程序读取。

注意：这些 `.npy` 是没有 NumPy 文件头的原始 `uint32` 文件，应通过项目 loader 或 `np.memmap(..., dtype="<u4")` 读取，不能直接使用 `np.load`。

## 4. 检查训练样本读取

读取 token 分片，检查能否生成用于 next-token prediction 的输入和标签：

```bash
python scripts/read_pretraining_data.py --split train --sequence-length 128
python scripts/read_pretraining_data.py --split validation --sequence-length 128
```

输出：

- 终端中的样本读取摘要。
- `results/train_reader_report.json`。
- `results/validation_reader_report.json`。

**完成结果：** 当前数据在序列长度 128 下可读取 316 个完整训练样本和 36 个验证样本。每个样本包含 `input_ids` 和已向后错开一位的 `labels`，不需要再次移动标签。

训练程序内部会通过 `scripts/pretrain_data.py` 完成同样的数据读取和 batch 组装。

## 5. 跑通单阶段预训练

下面的 CPU 命令使用小模型训练 5 步，适合先验证整个训练流程：

```bash
python scripts/pretrain.py \
  --device cpu \
  --steps 5 \
  --batch-size 2 \
  --microbatch-size 1 \
  --sequence-length 64 \
  --dim 64 \
  --heads 4 \
  --layers 2 \
  --mlp-hidden-size 128 \
  --eval-batches 2 \
  --output-dir runs/quickstart \
  --set resume=false
```

输出位于 `runs/quickstart/`：

```text
config.json                 本次运行的配置
metrics.jsonl               loss、学习率、验证等训练指标
checkpoints/latest.json     最新 checkpoint 的位置
checkpoints/step-*/rank-*.pt 模型和恢复训练所需的状态
```

**完成结果：** 从随机权重出发，完成模型构建、前向与反向传播、参数更新、验证和 checkpoint 保存。

如需运行默认的 20 步基线，执行：

```bash
python scripts/pretrain.py
```

默认配置在 `configs/baseline.json`，输出到 `runs/baseline_pretrain/`。默认会恢复输出目录中的最新 checkpoint；上面的快速实验通过 `--set resume=false` 从头开始。

## 6. 运行三阶段预训练

此步骤读取 `configs/three_stage.json`，依次运行三个阶段。可以先查看计划，再开始训练：

```bash
python scripts/pretrain_stages.py --dry-plan
python scripts/pretrain_stages.py
```

| 阶段 | 示例设置 | 输出目录 |
| --- | --- | --- |
| Stage 1：通用预训练 | 随机初始化，序列长度 32，训练 4 步 | `runs/three_stage/stage1/` |
| Stage 2：继续预训练 | 接续 Stage 1 的权重和 Adam 状态，调整学习率，训练 4 步 | `runs/three_stage/stage2/` |
| Stage 3：长上下文扩展 | 接续 Stage 2，序列长度扩展到 256，启用 YaRN、文档 packing 和模拟 FP8，训练 4 步 | `runs/three_stage/stage3/` |

每个目录都保存该阶段的配置、训练指标和可恢复的 checkpoint。

**完成结果：** 跑通“通用预训练 → 继续预训练 → 长上下文扩展”的衔接流程。示例默认使用 CPU，三个阶段复用同一份小数据；真实训练时应分别准备通用、高质量定向和长文档语料。

这一流程默认支持断点恢复，重新执行时已完成的阶段不会重新训练。模拟 FP8 用于学习数值效果，不提供 FP8 硬件加速。

## 可选：运行检查

运行项目单元测试：

```bash
python -m unittest discover -s tests -v
```

如需验证张量并行、上下文并行和专家并行的双进程路径，分别执行：

```bash
python tests/distributed_smoke.py tensor
python tests/distributed_smoke.py context
python tests/distributed_smoke.py expert
```

**完成结果：** 检查数据、模型、训练恢复、阶段衔接及相关并行实现是否按预期工作。

## 进一步阅读

- `configs/baseline.json`：单阶段训练配置。
- `configs/three_stage.json`：三阶段训练配置。
- [学习笔记](README.md)：LLM 数据、模型与训练原理笔记。
- [预训练流程图](attachments/pretraining_flowchart.html?raw=true)：预训练流程与阶段衔接图。

当前操作流程到预训练结束，SFT、DPO 和 RL 的概念可在学习笔记中查看。
