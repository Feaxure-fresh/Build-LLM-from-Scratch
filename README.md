# 从零开始构建 LLM

[前言](#section-1) · [数据获取](#section-2) · [构建 tokenizer](#section-3) · [使用训练好的 tokenizer 编码文本](#section-4) · [数据准备与加载](#section-5) · [构建模型架构](#section-6) · [LLM 训练基础](#section-7) · [构建预训练 Pipeline](#section-8) · [后训练](#section-9) · [Say something](#section-10)

<a id="section-1"></a>

## 前言

[Learn-LLM 源码](scripts/) · [训练与测试指南](TRAINING.md) · [训练配置](configs/) · [测试用例](tests/)

本篇主要是对 OLMo 3 代码的拆解，基于主要机制对各个步骤做简单的代码实现，方便理解和后续使用。

OLMo 是 Ai2（Allen Institute for AI）开发的语言模型系列，强调训练透明度和可复现研究。以 OLMo 3 为例，提供 7B、32B 规模，以及 Base、Instruct、Think 等版本。

OLMo 的特点是：不仅开放模型权重，也尽量开放“模型是怎样训练出来的”。相比之下，DeepSeek、Qwen 的代表性开放模型主要让用户能够下载、部署和微调，完整复现其原始训练的材料则没有全部公开。OLMo 的开放内容包括：

1. [OLMo-core](https://github.com/allenai/OLMo-core)：模型实现、分布式预训练框架。

2. OLMo 3 官方训练脚本：各阶段训练配置、数据配比与运行入口。

3. [Open Instruct](https://github.com/allenai/open-instruct)：SFT、偏好优化和强化学习等后训练代码。

4. [Dolma](https://github.com/allenai/dolma)：数据处理工具。

虽然 OLMo 本身性能不如主流 LLMs，但其开源程度是极其“反常”的，非常适合学习 LLMs 的训练机制。

![赞美开源](assets/figure-01.png)

本篇主要聚焦于训练 LLM 的基本方法，更偏工程实现，本质是在回答如何训练一个 LLM（就是所有 LLM 都会采用的技术）。

<a id="section-2"></a>

## 数据获取

关于一些主流 LLM 的预训练数据来源，可以参考下表。

<details>
<summary>LLM data sources · 10 个模型及系列的预训练数据来源与配比</summary>

| 模型 | 预训练消耗的词元数 | 已披露的数据来源 | 已公布的数据配比 | 来源 |
| --- | --- | --- | --- | --- |
| Qwen3 | 约36万亿 | 通用及多语言文本、书籍、代码、STEM（科学、技术、工程、数学）及推理数据；通过OCR从PDF中提取的文本；合成教材、问答、指令和代码 | 未披露来源配比；已披露各阶段的数据规模 | Qwen3 Technical Report, §3.1–3.2 |
| DeepSeek‑V3 | 14.8万亿 | 多语言语料，主要为英语和中文；增加了数学和编程内容 | 未披露精确的数据来源或领域配比 | DeepSeek‑V3 Technical Report, §4.1 |
| GPT‑3 | 采样3000亿词元 | 经过过滤的Common Crawl、WebText2、两个图书语料库、英文维基百科 | 已公布：60/22/8/8/3% | GPT‑3 paper, §2.2 and Table 2.2 |
| GPT‑4 | 未披露 | 公开互联网数据及经授权的第三方数据 | 无 | GPT‑4 Technical Report, §2 |
| GPT‑4o | 未披露 | 公开网页及数据集、经授权的数据及合作伙伴数据；涵盖网页、代码与数学、图像、音频及视频数据 | 无 | GPT‑4o System Card, “Model data & training” |
| Llama 3.1 405B | 15.6万亿文本词元 | 主要来自网页的数据，包括针对代码、数学和多语言文本的专门网页提取数据 | 领域配比：50/25/17/8% | Llama 3 paper, §3.1 |
| Llama 4 Scout | 约40万亿多模态词元 | 公开数据、经授权的数据、Meta产品及服务数据 | 无 | Official Llama 4 Model Card, “Training Data” |
| Llama 4 Maverick | 约22万亿多模态词元 | 数据的大类与Scout相同 | 无 | Official Llama 4 Model Card, “Training Data” |
| Gemma 3 27B | 14万亿词元 | 网页文档、代码、数学、图像 | 无 | Official Gemma 3 Model Card, “Training Dataset” |
| Mistral/Mixtral | 通常未披露 | Mistral明确将训练数据集视为专有信息 | 无 | Mistral Help Center: dataset disclosure |

</details>

### 获取大规模文本语料

#### Common Crawl

Common Crawl 是一个非营利组织运营的公开网页数据集项目‌，自 2008 年起定期抓取互联网网页并免费开放给公众使用，是获取互联网规模数据的常用途径，主要提供三种文件：

- WARC：原始 HTTP 响应和网页内容。

- WAT：从 WARC 记录中提取的元数据。

- WET：已经提取出的纯文本。

#### 科学文献

可能的数据来源包括：

- 开放获取知识库。

- 机构知识库。

- arXiv。

- Unpaywall 关联的文档。

- Semantic Scholar 的文献发现基础设施。

- 政府和大学网站。

PDF 比 HTML 难处理得多，因为需要重建阅读顺序、公式、表格、页眉、脚注和扫描页面。

#### 代码

对于代码，自然的组织单位往往是仓库，而不是孤立文件。值得保留的元数据包括：

- 仓库和 commit 标识。

- 文件路径。

- 检测出的编程语言。

- 许可证。

- 文件大小。

- 是否为自动生成、vendor 或 minified 文件。

- 仓库中文件之间的关系。

OLMo 3 复用了 Stack-Edu，它源于 The Stack v2，并经过筛选以保留具有教学价值的代码。

#### Wikipedia 和结构化 dump

优先使用官方 dump，而不是抓取渲染后的页面。解析 dump，清除标记和模板残留，并保留页面标识和修订日期。

OLMo 3 使用了 Dolma 中的英文及 Simple Wikipedia/Wikibooks 数据，通过 WikiExtractor处理，并删除词数不超过 25 的文档。

### 整理文本数据集

原始文档可以保存为这样的记录：

<details>
<summary>C4 网页记录</summary>

```json
{
  "id": "f6f23378978e4387426c0d938cf02dc3",
  "source": "c4",
  "text": "Beginners BBQ Class Taking Place in Missoula!\nDo you want to get better at making delicious BBQ? ...",
  "metadata": {
    "lang": "en",
    "url": "https://klyq.com/beginners-bbq-class-taking-place-in-missoula/",
    "split": "train"
  }
}
```

</details>

text 才是文章正文，其余字段记录身份、来源、时间或上游处理信息。在这里，只有text 会被编码为训练 token；元数据用于追溯、检查数据。

下载后，prepare_data.py 依次完成：

1. 文本规范化：统一等价的 Unicode 表示和换行符，将每行重复的空格、制表符合并，清除文档首尾空白。

2. 过滤过短文档。

3. 删除完全重复的文档。

4. 打乱数据，划分训练集和验证集。

5. 写出两个处理后的 JSONL 文件，保留原始元数据，增加清洗后文本的指纹，并记录文档数量和文件校验和。

<a id="section-3"></a>

## 构建 tokenizer

### 第一步：选择 tokenizer 训练语料

通常从最终的 LLM 语料中选择相对较小、但具有代表性的样本。这些语料只用于决定哪些字节组合值得拥有独立 token，不一定是完整的 LLM 预训练语料。它应包含预期配比的：

- 自然语言。

- 代码。

- 数学。

- 科学写作。

- 网页文本。

- 空白和格式模式。

### 第二步：用正则表达式进行预切分

正则先把每篇文档分成若干片段。例如：

```text
原文：Hello, OLMo 3!

片段：["Hello", ",", " OLMo", " ", "3", "!\n"]
```

BPE 通常不会跨越这些片段边界合并。例如，即使 Happy birthday 很常见，也可能只学到 Happy 和  birthday 两个 token，而不能将它们合成一个。

### 第三步：把每个片段编码为 UTF-8 字节

```text
"in " → [0x69, 0x6e, 0x20]
概念上对应：[b"i", b"n", b" "]
```

初始词表包含全部 256 种字节值，即 0x00 到 0xFF 。为什么不直接从字符开始？因为字符集合庞大、依赖语言，而且很难穷尽；字节级起点只需 256 个基础 token，就能表达有效Unicode 文本的 UTF-8 编码。

### 第四步：反复合并最高频的相邻 token 对

训练器统计语料中各片段内部的相邻对：

```text
(i, n)      count = ...
(n, p)      count = ...
(space, i)  count = ...
```

假设选中了 i + n ，就新增 token in ，并替换训练表示中可合并的位置：

```text
i + n → in
[i, n, p, u, t] → [in, p, u, t]
```

每轮合并后重新统计，直到达到目标词表大小。对于 cl100k_base ：

```text
256 个初始字节 token + 100,000 次合并 = 100,256 个可合并 token
```

### 第五步：加入特殊 token 和应用专用 token

普通 BPE 词表训练完成后，还可以加入：

```text
<|endoftext|>
<|fim_prefix|>
|||EMAIL_ADDRESS|||
<|pad|>
```

<a id="section-4"></a>

## 使用训练好的 tokenizer 编码文本

仍以 Hello, OLMo 3! 为例。

### 第一步：按固定正则预切分

```text
["Hello", ",", " OLMo", " ", "3", "!\n"]
```

这还只是预切分结果，不是最终 token。

### 第二步：把各片段转换为字节

```text
" OLMo" → [0x20, 0x4f, 0x4c, 0x4d, 0x6f]
初始 token：[" ", "O", "L", "M", "o"]
```

### 第三步：按训练好的合并优先级执行 BPE

最初，相邻对为：

```text
[ , O, L, M, o]
 └─┘
    └─┘
       └─┘
          └─┘
```

```text
(空格, O) → rank 800
(O, L)    → rank 9000
(L, M)    → rank 120
(M, o)    → 无规则
```

rank 越小，说明训练时越早建立这条合并规则，优先级越高。因此编码器不是简单从左向右合并，而是先选择当前可用且 rank 最小的相邻对：

```text
[" ", "O", "L", "M", "o"]
              ↓ 合并 L + M
[" ", "O", "LM", "o"]
              ↓ 继续执行可用规则
[" O", "LM", "o"]
```

整句话最终得到：

```text
["Hello", ",", " O", "LM", "o", " ", "3", "!\n"]
```

### 第四步：将 token 映射为词表 ID

将 token 映射为词表 ID：

<details>
<summary>Token 与词表 ID 的对应关系</summary>

```text
"Hello" → 9906
","     → 11
" O"    → 507
"LM"    → 11237
"o"     → 78
" "     → 220
"3"     → 18
"!\n"   → 4999

结果：[9906, 11, 507, 11237, 78, 220, 18, 4999]
```

</details>

<a id="section-5"></a>

## 数据准备与加载

### 将文档转换为训练数据

```text
整体流程
下载网页或文档
→ 提取可读文本
→ 过滤、去重、调整数据配比
→ 按文档划分训练集与验证集
→ 逐篇 tokenize，并追加 EOS
→ 将 token ID 写入二进制 shard（当前内容）
```

假设 processed/train.jsonl 中有两篇文档：

```text
{"id":"doc-001","text":"Hello"}
{"id":"doc-002","text":"The capital of France is Paris."}
```

编码后，在每篇末尾追加示例 EOS 50279 ：

```text
doc-001: [9906, 50279]
doc-002: [791, 6864, 315, 9822, 374, 12366, 13, 50279]

拼接后：[9906, 50279, 791, 6864, 315, 9822, 374, 12366, 13, 50279]
```

这套流程将数据拆为多个后缀为 .npy 、但没有 NumPy 文件头的原始二进制 shard。对于该两篇文档，上述数组只是方便阅读的表示，真实文件保存 uint32 整数，共 10 × 4 = 40 字节，不包含括号、逗号、文档 ID 或原文。

| npy 分片存储的用途 | 好处 |
| --- | --- |
| 并行预处理 | 各 worker 独立读写文件，不必协调一个超大文件的写入 |
| 传输和缓存 | 可以只下载或缓存需要的 shard |
| 故障恢复 | 只重建或重传损坏部分 |
| 数据集调整 | 增删、替换来源时无需重写全部数据 |
| 分布式存储 | 可放在不同磁盘或存储服务器上 |

### 👉训练本身不要求所有数据都必须在同一个文件中，dataloader 完全支持加载分片数据集。

需要额外保存一个manifest.json 文件，loader 通过该文件获取 shard 顺序、路径和token 数量：

<details>
<summary>训练集分片清单 manifest.json</summary>

```json
{
  "splits": {
    "train": {
      "token_count": 40472,
      "shards": [
        {
          "path": "train/part-00000.npy",
          "token_count": 16384
        },
        {
          "path": "train/part-00001.npy",
          "token_count": 16384
        },
        {
          "path": "train/part-00002.npy",
          "token_count": 7704
        }
      ]
    }
  }
}
```

</details>

在读数时会先读 manifest.json ，再按需读取特定的.npy 数据文件。

### 从 shard 中切出训练序列

loader 将多个文件视为一条逻辑连续的 token 流，连续序列可以跨文件保存：

```text
shard 0 npy: [10, 11, 12]
shard 1 npy: [13, 14, 15]
shard 2 npy: [16, 17, 18]

逻辑流：[10, 11, 12, 13, 14, 15, 16, 17, 18]
全局下标：0   1   2   3   4   5   6   7   8
```

也就是说不必把一篇内容完整保留在一个.npy 下，怎么切.npy 往往取决于固定文件大小等因素。

序列长度为 T = 4 时，next-token prediction 的每个样本需要读取 T + 1 = 5 个token：

```text
样本 1，读取全局区间 [0, 5)：
window:    [10, 11, 12, 13, 14]
input_ids: [10, 11, 12, 13]
labels:    [11, 12, 13, 14]

样本 2，起点前进 T，读取 [4, 9)：
window:    [14, 15, 16, 17, 18]
input_ids: [14, 15, 16, 17]
labels:    [15, 16, 17, 18]
```

窗口可以跨 shard，样本 1 的边界 token 14 被再次用作样本 2 输入，但预测目标没有重复。

### 按需访问文件，而不是一次性读入内存

np.memmap 可以把磁盘文件当作数组访问，无需先将整个文件复制进 RAM：

```text
tokens = np.memmap(path, dtype="<u4", mode="r")
x = tokens[1000:1129]
```

示例中，tokens 只是一个映射并不是完整数据集，当运行x = tokens[1000:1129] 时128 个 token 才正式占用内存。由于每个 token 占 4 字节：

```text
token 1000 从字节 4000 开始
token 1128 大约在字节 4515 结束
```

np.memmap 让当前需要的页面按需占用物理 RAM。但 memory map 并不意味着绝不会耗尽内存，下面两种写法仍会保留大量数据：

```text
# 把所有样本都保存在内存中。
all_sequences = [dataset[i] for i in range(len(dataset))]

# 将整个映射文件复制成普通内存数组。
all_tokens = np.array(tokens)
```

### 根据 manifest 定位 shard

我们的数据虽然已经保存成 shard，但在训练时我们想把全部的 shard 视为完整的数据集，不受 shard 切分的影响，那么 manifest 的作用就是为了实现这个。前述 manifest 对应的累计边界为：

```text
0 -------- 16384 -------- 32768 -------- 40472
   shard 0       shard 1        shard 2
```

如果请求区间为 [16320, 16449) ，可以看出这个序列跨越了 shard 边界：

```text
                  shard 0              shard 1
0 ----------------------- 16384 ----------------------- 32768
                    16320   |   16449
                      |-----+-----|
                      请求的序列 [16320, 16449)
```

读取器会确定从 shard 0 加载 64 个 token，从 shard 1 加载 65 个 token。概念上：

```text
window = concatenate([
    shard_0[16320:16384],
    shard_1[0:65],
])
```

<a id="section-6"></a>

## 构建模型架构

> 本文的 HTML 附件可下载后用浏览器打开。

### 开源可供训练的GPT

#### nanoGPT

nanoGPT  复现了 GPT-2 在 OpenWebText 数据集上的效果，默认配置约 1.24 亿参数，训练需使用 8 张 A100 40GB 耗时 4 天。模型架构如下：

[nanogpt-architecture.html](attachments/nanogpt-architecture.html?raw=true)

#### nanoChat

nanochat 对标 GPT-2 XL，DCLM CORE 综合评测达到或超过 GPT-2 XL。相比 nanoGPT，它更接近一套用于训练和研究小型聊天模型的工具链，默认训练配置约 8.97 亿参数，其强调：用8 张 H100，在约两小时量级内达到 GPT-2 XL 的综合评测水平。模型架构如下：

[nanochat-architecture.html](attachments/nanochat-architecture.html?raw=true)

### LLMs 开源模型架构

#### 腾讯 Hy4

近期腾讯开源了 770B 参数量的 Hy4 模型，这些 LLMs 的模型架构主干基本不变，只是在某些模块上发生了升级替换：

| 对比项 | nanochat d20 | Hy4-preview |
| --- | --- | --- |
| 主干结构 | 稠密 Decoder Transformer | MoE Decoder Transformer |
| 层数 | 20 | 78 |
| 隐藏宽度 | 1280 | 6144 |
| 前馈网络 | 每层一个稠密 MLP，ReLU² | 第 1 层稠密 FFN，其余 77层 MoE |
| 专家机制 | 无 | 每层 256 个路由专家＋1 个共享专家；每 token 选 8 个路由专家 |
| 注意力 | MHA，支持 GQA；长短窗口交替 | Gated DSA，结合 MLA 压缩与 IndexCache |
| 残差路径 | 单路残差，附加 x₀ 混合等机制 | iHC，4 路残差流 |
| 位置编码 | RoPE | RoPE |
| 上下文配置 | 2048 | 1,048,576 |
| 词表大小 | 32,768 | 120,832 |
| 输入／输出权重 | 不共享 | 不共享 |

[hy4-preview-architecture.html](attachments/hy4-preview-architecture.html?raw=true)

<a id="section-7"></a>

## LLM 训练基础

### 混合分片数据并行（HSDP）

| 方面 | DataParallel（DP） | Distributed Data Parallel（DDP） | Fully Sharded Data Parallel（FSDP） | Hybrid Sharded Data Parallel（HSDP） |
| --- | --- | --- | --- | --- |
| 1. 主要解决的问题 | 使用一个Python 进程，在单机上实现简单的多 GPU 加速。 | 消除 DP 的单进程/GIL 瓶颈、GPU 0 负载不均和扩展性差的问题。 | 将模型状态分片到各 GPU，突破单卡显存限制。 | 扩展到大规模多节点集群时，在保留模型状态分片的同时降低FSDP 的通信成本。 |
| 2. 执行模型 | 1 个进程 → N张 GPU。 GPU0 持有主模型，并将输入分发给各副本。 | N 个进程 → N张 GPU。 每个进程拥有完整模型副本。 | N 个进程 → N张 GPU。 模型状态在整个FSDP 组中分片。 | N 个进程 → N张 GPU。 GPU被组织为分片组× 副本组。 |
| 3. 每次优化器更新的全局batch | B | BN | BN | BN |
| 4. 每张 GPU持久保存的模型参数 | 计算时约一份完整模型副本。GPU 0 持有主模型。 | Ψ | 若在全部 N 个rank 上分片，约为 Ψ/N 。 | 约为 Ψ/S ，其中 S 是分片组大小，不一定是GPU 总数。 |
| 5. GPU 显存均衡性 | 较差。 GPU 0 通常承担额外工作和状态。 | 较好，但开销大。 每张 GPU基本上持有相同的完整模型状态。 | 均衡且节省显存。 | 较好。 比全局FSDP 占用更多显存，但远少于DDP。 |
| 6. 核心取舍 | 简单易用，但扩展性差。 | 通信较快，但每卡都需要完整模型状态。 | 最大程度节省显存，代价是昂贵的分布式参数重建。 | 牺牲部分 FSDP显存收益，换取更好的通信局部性和扩展性。 |
| 7. 最适用的场景 | 单机多 GPU 工作站上的小实验；主要用于旧代码或图方便的场景。 | 模型能轻松放入每张 GPU，且优先追求训练吞吐量。 | 模型或优化器状态无法装入单卡，尤其是中等分布式规模。 | 大规模多节点集群上的超大模型，全局 FSDP通信成本较高。 |

#### 数据并行（DP）

DP 完全运行在主机 CPU 上执行的单个 Python 进程中。

![DP 数据并行](assets/figure-02.png)

<details>
<summary>DP 的数据流与梯度汇集</summary>

```text
[ 主 GPU 0 ] ─── 分发输入 minibatch ────> [ 工作 GPU 1..N-1 ]
[ 主 GPU 0 ] ─── 复制参数 ─────────────> [ 工作 GPU 1..N-1 ]
[ 主 GPU 0 ] <── 前向 / 汇集输出 ──────── [ 工作 GPU 1..N-1 ]
                              │
                           计算 loss
                              │
[ 主 GPU 0 ] ─── 分发 loss / 初始梯度 ─────> [ 工作 GPU 1..N-1 ]
[ 主 GPU 0 ] <── 汇集梯度 ────────────── [ 工作 GPU 1..N-1 ]
                              │
                     优化器更新（GPU 0）
```

</details>

1. 复制参数（广播）：

每次前向传播前，主线程读取 GPU 0 上的主模型权重，将其复制到 GPU 1 至 GPU N-1 。

2. 分发输入 minibatch：

全局输入 batch（例如 4 张 GPU 上 batch size 为 128）先加载到 GPU 0，再拆为大小相同的子 batch（每份 32）。GPU 0 将子 batch 1、2、3 分别发送到 GPU 1、2、3。

3. 并行前向计算：

每张 GPU 独立处理自己的子 batch。所有工作 GPU 的输出（logits/预测结果）都发送回 GPU 0，执行 Gather。

4. 计算 loss 与反向传播：

GPU 0 根据汇集的输出和目标计算全局 loss，然后计算初始 loss 梯度，并将其分发回对应工作GPU。每张 GPU 执行本地反向传播，计算自己这部分数据的参数梯度。

5. 汇集梯度与优化器更新：

所有工作 GPU 将计算出的梯度传回 GPU 0，并在 GPU 0 上求和。GPU 0 使用优化器更新参数。工作 GPU 不保留供下一轮使用的持久状态，下一轮重新从第一步开始。

#### 分布式数据并行（DDP）

DDP 为每张 GPU 启动一个独立的 Python 进程。

![DDP 分布式数据并行](assets/figure-03.png)

<details>
<summary>DDP 的并行训练流程</summary>

```mermaid
flowchart TD
    A["GPU 0 进程 · 独立 batch 切片"] --> B["本地前向 → 本地反向"]
    C["GPU 1 进程 · 独立 batch 切片"] --> D["本地前向 → 本地反向"]
    B --> E["Ring-AllReduce · 全局平均梯度"]
    D --> E
    E --> F["GPU 0 本地优化器更新"] --> G["GPU 0 更新后的本地权重"]
    E --> H["GPU 1 本地优化器更新"] --> I["GPU 1 更新后的本地权重"]
```

</details>

1. 独立加载数据：

每个进程使用 DistributedSampler ，将自己独有的数据切片直接读入本地显存。不需要由主进程执行 CPU 到各 GPU 的数据分发。

2. 本地前向传播：

由于所有进程从相同参数开始，每张 GPU 独立执行前向传播。本地 loss 和梯度的计算不需要跨GPU 通信，也不需要汇集输出。

3. 与计算重叠的梯度同步：

反向传播时，DDP 在模型参数上注册 autograd hook。一旦某层完成梯度计算，DDP 就异步启动该层梯度的 Ring-AllReduce ，与此同时 CPU/GPU 继续计算反向传播中更前面各层的梯度。反向结束时，每张 GPU 都持有所有参数完全相同的平均梯度张量。

4. 并行执行本地优化器更新：

每张 GPU 在自己的参数上执行本地 optimizer.step() 。由于初始权重相同，收到的平均梯度也相同，更新后的权重保持完全同步，无需通过网络传输参数。

假设有 $N=4$ 张 GPU（GPU 0、1、2、3），每张 GPU 持有大小为 $M$ 的梯度张量。

准备：将张量拆分为块

每张 GPU 将梯度张量均分为 $N$ 块。4 张 GPU 对应 A、B、C、D 四块：

- GPU 0 持有： $[A_0,B_0,C_0,D_0]$

- GPU 1 持有： $[A_1,B_1,C_1,D_1]$

- GPU 2 持有： $[A_2,B_2,C_2,D_2]$

- GPU 3 持有： $[A_3,B_3,C_3,D_3]$

算法分两个阶段，每个阶段需要 $N-1$ 步，共 $2(N-1)$ 步。

阶段一：Scatter-Reduce（ $N-1$ 步）

这一阶段，各 GPU 向右侧邻居发送一个块，并把左侧邻居传来的块与本地对应块相加。目标是让每张 GPU 完成其中一个块的全局求和。

第 1 步：

- GPU 0 将 $A_0$ 发给 GPU 1。GPU 1 相加得到 $A_{0+1}=A_0+A_1$ 。

- GPU 1 将 $B_1$ 发给 GPU 2。GPU 2 相加得到 $B_{1+2}=B_1+B_2$ 。

- GPU 2 将 $C_2$ 发给 GPU 3。GPU 3 相加得到 $C_{2+3}=C_2+C_3$ 。

- GPU 3 将 $D_3$ 发给 GPU 0。GPU 0 相加得到 $D_{3+0}=D_3+D_0$ 。

第 2 步：

- GPU 0 将 $D_{3+0}$ 发给 GPU 1 → GPU 1 现在持有 $D_{3+0+1}$ 。

- GPU 1 将 $A_{0+1}$ 发给 GPU 2 → GPU 2 现在持有 $A_{0+1+2}$ 。

- GPU 2 将 $B_{1+2}$ 发给 GPU 3 → GPU 3 现在持有 $B_{1+2+3}$ 。

- GPU 3 将 $C_{2+3}$ 发给 GPU 0 → GPU 0 现在持有 $C_{2+3+0}$ 。

第 3 步（ $N-1=3$ ）：

第 3 步后，这一轮完成，每张 GPU 恰好持有一个块的完整求和结果：

- GPU 0 持有 $B_{\mathrm{total}}=B_0+B_1+B_2+B_3$ 。

- GPU 1 持有 $C_{\mathrm{total}}=C_0+C_1+C_2+C_3$ 。

- GPU 2 持有 $D_{\mathrm{total}}=D_0+D_1+D_2+D_3$ 。

- GPU 3 持有 $A_{\mathrm{total}}=A_0+A_1+A_2+A_3$ 。

阶段二：AllGather（ $N-1$ 步）

现在每张 GPU 都有一个完整归约的块。在第二阶段，GPU 沿环传递这些已经求和的块，让所有GPU 都拿到完整数组。此阶段不再做加法，只用完整求和结果覆盖本地对应块。

第 1 步：

- GPU 0 将 $B_{\mathrm{total}}$ 发给 GPU 1，GPU 1 保存它。

- GPU 1 将 $C_{\mathrm{total}}$ 发给 GPU 2，GPU 2 保存它。

- GPU 2 将 $D_{\mathrm{total}}$ 发给 GPU 3，GPU 3 保存它。

- GPU 3 将 $A_{\mathrm{total}}$ 发给 GPU 0，GPU 0 保存它。

第 2、3 步（ $N-1=3$ ）：

继续这一过程，直到每个块沿环传递到所有 GPU。

第二阶段结束后，每张 GPU 都持有 $[A_{\mathrm{total}},B_{\mathrm{total}},C_{\mathrm{total}},D_{\mathrm{total}}]$ 。除以 $N$ ，即得到最终平均值。

#### 全分片数据并行（FSDP）

DDP 通过在各 GPU 上放置独立模型副本消除了 CPU 瓶颈，但要求每张 GPU 保存完整的模型参数、梯度和优化器状态。

FSDP 突破了这一显存限制。它不在各 GPU 上复制模型状态，而是将状态分片到所有可用GPU，大幅降低每卡显存占用。

核心概念变化：复制与分片

DDP（复制）：每张 GPU 保存 100% 参数 + 100% 梯度 + 100% 优化器状态。

FSDP（分片）：每张 GPU 只保存 $1/N$ 参数 + $1/N$ 梯度 + $1/N$ 优化器状态，其中 N是 GPU 总数。

![FSDP 全分片数据并行](assets/figure-04.png)

由于每张 GPU 只保存 $1/N$ 的参数分片，训练时必须动态收集缺失参数。FSDP 通过包装各层或模块（如 Transformer block），并使用两个通信原语来实现：

```text
[ 本地分片 ] ── AllGather 第 L 层 ──▶ [ 计算前向 ] ──▶ [ 释放未分片权重 ]
                                                                │
                                                            反向传播
                                                                ↓
[ 释放未分片权重 ] ◀── ReduceScatter 梯度 ◀── [ 计算反向 ] ◀── AllGather 第 L 层
```

1. 前向传播（逐层按需获取）：

计算第 L 层前，所有 GPU 执行 AllGather ，从彼此处收集该层其余参数分片。重建第 L 层参数后，GPU 计算前向激活。计算结束立即释放未分片参数，仅保留原有 $1/N$ 本地分片。

2. 反向传播（逐层梯度分片）：

计算第 L 层梯度前，再次通过 AllGather 获取参数。该层反向产生本地梯度。FSDP 不使用让所有位置都保留完整梯度的 AllReduce ，而是执行 ReduceScatter ：梯度全局求和，但每张 GPU 只接收并保存自己负责的 $1/N$ 梯度分片。未分片参数和完整梯度随即释放。

3. 优化器更新：

每张 GPU 使用本地 $1/N$ 优化器状态和梯度，对自己的 $1/N$ 参数分片执行 optimizer.step() 。优化器更新不需要 GPU 间通信。

假设某层参数分成 $A$ 、 $B$ 两片，分别由 GPU 0 和 GPU 1 持有：

|  | GPU 0 | GPU 1 |
| --- | --- | --- |
| 本地反向后 | $g_{0,A},g_{0,B}$ | $g_{1,A},g_{1,B}$ |
| ReduceScatter 后 | $\bar g_A=(g_{0,A}+g_{1,A})/2$ | $\bar g_B=(g_{0,B}+g_{1,B})/2$ |
| 优化器更新 | 用 $\bar g_A$ 更新 A | 用 $\bar g_B$ 更新 B |

#### 混合分片数据并行（HSDP）

HSDP 解决的问题

标准 FULL_SHARD FSDP 的参数分片覆盖整个集群中的每张 GPU。

- 瓶颈：每次前向和反向的逐层计算都需要 AllGather 和 ReduceScatter 。跨物理服务器节点时，这些操作受节点间网络限制，例如 200–400 Gbps InfiniBand；其速度远低于节点内互连，例如 900+ GB/s NVLink/NVSwitch。

- 结果：GPU 空闲等待参数通过节点间网络到达，大规模训练时通信开销十分明显。

![HSDP 混合分片数据并行](assets/figure-05.png)

核心概念变化：混合策略

HSDP 引入与硬件实际情况对应的两层结构：

1. 节点内（FSDP / FULL_SHARD ）：

- 同一物理服务器内的 GPU（例如单个 HGX 节点上的 8 张 GPU）共同分片保存参数、梯度和优化器状态。

- 频繁的 AllGather 和 ReduceScatter 完全在节点内通过高速 NVLink 完成。

2. 节点间（DDP / NO_SHARD ）：

- 相对于其他节点，每台服务器节点维护一份完整模型副本。

- 跨节点通信只在每步反向传播时通过一次梯度 AllReduce 完成，与标准 DDP 类似。

### 三种并行方法

### 👉如果说 FSDP 是在对模型进行切分，那么下面几种并行方法就是对一个 batch 的数据进行切分，进一步缓解显存压力。

#### 上下文并行（Context parallelism）

假设输入形状为：

```text
[B, S, D]
```

其中：

- B 是 batch size。

- S 是序列长度。

- D 是模型宽度。

如果有 4 个 GPU 并行，则每个 rank 只存储：

```text
[B, S/4, D]
```

embedding、归一化、前馈网络、残差连接和 LM head 都能独立处理这些本地位置，因为本质上这些计算将序列每一个位置独立处理，不会产生交互。attention 更复杂，因为每个 query 都需要其他 rank 上更早位置的 key 和 value。attention 并行的一种解决方法是环形上下文并行。

环形上下文并行

每个 rank 保留本地 query，让 key/value 块沿环传递：

<details>
<summary>上下文并行中的 KV 块传递</summary>

```text
第 0 步：
rank 0 使用 KV0
rank 1 使用 KV1
rank 2 使用 KV2
rank 3 使用 KV3
第 1 步：
rank 0 收到 KV3
rank 1 收到 KV0
rank 2 收到 KV1
rank 3 收到 KV2
……
四步之后：
每个 rank 都已将本地 query 与所有需要的 KV 块进行比较
```

</details>

完整 attention 矩阵不会存储在某一张 GPU 上。每个 rank 维护局部 softmax 统计量，并随着KV 块到达而合并结果。

为什么可以增量计算 attention？

![分块累加 Attention](assets/figure-06.png)

只要为每个 query 维护以下三个运行统计量，softmax 就能增量计算：

- 到目前为止见过的最大分数。

- 相对于该最大值的指数和。

- 相对于该最大值的 value 向量加权和。

GPU 每次接收一个 KV 块，更新这些统计量，然后丢弃或转发该块。

对于一个 query 向量 q，attention 为：

```math
s_i=\frac{qk_i^\top}{\sqrt d},\qquad V=\begin{bmatrix}v_1\\\vdots\\v_n\end{bmatrix}\in\mathbb R^{n\times d},\qquad o=\mathrm{softmax}([s_1,\ldots,s_n])V
```

数值稳定的计算实现会减去最大分数：

$$
m=\max_i s_i,\quad p=[e^{s_1-m},\ldots,e^{s_n-m}],\quad o=\frac{pV}{p\mathbf1_n},\quad\mathbf1_n=[1,\ldots,1]^\top
$$

处理第一个 KV 块，假设第一个块产生分数：

$$
S_1=\frac{qK_1^\top}{\sqrt d}\in\mathbb R^{1\times n_1}
$$

计算三个量：

```math
\begin{aligned}m_1&=\max(S_1)\\p_1&=[e^{s_{1,1}-m_1},\ldots,e^{s_{1,n_1}-m_1}]\\l_1&=p_1\mathbf1_{n_1}\in\mathbb R\\A_1&=p_1 V_1\in\mathbb R^{1\times d}\end{aligned}
```

- $m_1$ 是运行最大值。

- $A_1$ 是尚未归一化的运行 attention 输出。

如果只有一个 KV 块，最终输出为：

$$
O_1=\frac{A_1}{l_1}
$$

合并第二个 KV 块，假设环上的下一步传来另一个块，产生：

$$
S_2=\frac{qK_2^\top}{\sqrt d}\in\mathbb R^{1\times n_2}
$$

新的全局最大值是：

$$
m_2=\max(m_1,\max(S_2))
$$

旧统计量以 $m_1$ 为基准，但合并后的统计量必须以 $m_2$ 为基准，因此需要重新缩放旧统计量：

```math
\begin{aligned}p_2&=[e^{s_{2,1}-m_2},\ldots,e^{s_{2,n_2}-m_2}]\\l_2&=e^{m_1-m_2}l_1+p_2\mathbf1_{n_2}\\A_2&=e^{m_1-m_2}A_1+p_2V_2\end{aligned}
```

所有 KV 块沿环传递完毕后：

$$
O=\frac{A_{\mathrm{final}}}{l_{\mathrm{final}}}
$$

在精确算术下，这与原来的 softmax 公式完全相同。

👉上述 online softmax 也是 FlashAttention 分块计算精确 attention 的核心机制。

FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness (NeurIPS 2022)

问题：并行的 4 个 GPUs 是否需要逐层同步结果？

仅 attention 需要。

FFN 等 S 维度互不影响的运算算完后不需要四张 GPUs 互相等待，但 attention 由于需要所有位置的 KV，所以需要四张 GPUs 的汇总结果。

上下文并行的前向和反向的激活计算都可以在本地完成，但权重梯度用 AllReduce 归约，所以在参数更新步骤时同步是必要的。

#### 张量并行（Tensor parallelism）

![张量并行](assets/figure-07.png)

张量并行拆分的是单次矩阵乘法，下面考虑线性层：

$$
Y=XW
$$

方案一：列并行线性层

沿输出列拆分 $W$ ：

$$
W=[W_0,W_1,\ldots,W_{T-1}]
$$

每个 rank 计算：

$$
Y_i=XW_i
$$

完整输出为：

$$
Y=[Y_0,Y_1,\ldots,Y_{T-1}]
$$

本地乘法不需要通信，但可能需要先在 TP rank 之间复制输入。

方案二：行并行线性层

沿输入行拆分 $W$ ：

```math
W=\begin{bmatrix}W_0\\W_1\\\vdots\\W_{T-1}\end{bmatrix},\qquad X=[X_0,X_1,\ldots,X_{T-1}]
```

每个 rank 计算部分结果：

$$
Y_i=X_iW_i
$$

完整结果是各部分之和：

$$
Y=\sum_i Y_i
$$

需要 AllReduce 或 ReduceScatter。

Attention 中的张量并行如何实现？

核心思想是：不让每张 GPU 都处理全部 attention head，而是在 TP 组内拆分这些头。

不使用 TP 时，一张 GPU 计算全部 32 个头；使用 TP 后，每张 GPU 只计算 8 个头。

Q/K/V 投影采用列并行

TP=4 时，沿输出维度拆分 $W_Q$ ：

$$
W_Q=[W_Q^{(0)},W_Q^{(1)},W_Q^{(2)},W_Q^{(3)}]
$$

每个分片形状为：

$$
W_Q^{(i)}\in\mathbb R^{4096\times1024}
$$

GPU i 计算：

$$
Q_i=XW_Q^{(i)}
$$

```text
GPU 0 → Q 头  0–7
GPU 1 → Q 头  8–15
GPU 2 → Q 头 16–23
GPU 3 → Q 头 24–31
```

$W_K$ 和 $W_V$ 同理。每个 rank 可以独立计算：

$$
A_i=\mathrm{softmax}\left(\frac{Q_iK_i^\top}{\sqrt{d_h}}\right)V_i
$$

输出投影采用行并行

对于普通多头注意力：

$$
\mathrm{MHA}(X)=\mathrm{Concat}(A_0,A_1,\ldots,A_{31})W_O
$$

本地 attention 计算后，每张 GPU 只持有拼接后的头输出中属于自己的那部分 $A_i$ 。

现在沿输入维度拆分 $W_O$ ：

```math
W_O=\begin{bmatrix}W_O^{(0)}\\W_O^{(1)}\\W_O^{(2)}\\W_O^{(3)}\end{bmatrix}
```

每张 GPU 持有与本地 attention head 对应的行。因此：

$$
AW_O=A^{(0)}W_O^{(0)}+A^{(1)}W_O^{(1)}+A^{(2)}W_O^{(2)}+A^{(3)}W_O^{(3)}
$$

每张 GPU 只计算：

$$
Y_i=A^{(i)}W_O^{(i)}
$$

再通过一次集合求和得到：

$$
Y=\sum_i Y_i
$$

FFN（SwiGLU-FFN为例）中的张量并行如何实现？

前馈运算为：

$$
\mathrm{FFN}(x)=W_2(\mathrm{SiLU}(W_1x)\odot W_3x)
$$

TP 对 w1 和 w3 做列切分：

```text
rank i:
    a_i = SiLU(x @ W1_i)
    b_i = x @ W3_i
    h_i = a_i * b_i
```

每个 rank 拥有 FFN 隐藏维度的一个子集。随后 w2 采用行并行：

```text
partial_i = h_i @ W2_i
output = sum(partial_i across TP ranks)
```

TP 和 FSDP 两者都把权重分片，二者有什么关系和不同？

做矩阵乘法时，FSDP 会临时拼回权重，TP 会直接用权重分片计算。在同一个并行组里，FSDP的各张卡处理不同样本，TP 的各张卡协作处理同一批样本。

假设有两张 GPU：

|  | 只用 FSDP | 只用列并行 TP |
| --- | --- | --- |
|计算前|两张卡通过 AllGather 各自重建完整的 $W$ |两张卡各持 $W_0$ 、 $W_1$ ，使用同一份输入 $X$ |
|本地乘法|GPU 0 算 $X^{(0)}W$ ，GPU 1 算 $X^{(1)}W$ 。上标代表不同样本|GPU 0 算 $XW_0$ ，GPU 1 算 $XW_1$ |
| 每张卡的输出 | 不同样本的全部输出特征 | 同一批样本的一部分输出特征，可直接交给兼容分片布局的下一层 |

两者可以叠加。 例如四张卡组成两个两卡 TP 组，GPU 0、1 协作处理一批样本，GPU 2、3 协作处理另一批样本。FSDP 再沿对应位置分片，GPU 0 和 2 分摊 $W_0$ ，GPU 1 和 3 分摊 $W_1$ 。计算前，FSDP 的 AllGather 只恢复各卡所需的 TP 分片 $W_0$ 或 $W_1$ ，随后每个 TP 组用这两片协作完成乘法。

张量并行 TP 和上下文并行 CP 可以叠加吗？

可以。CP 沿序列位置切分，TP 沿模型维度切分。 两者叠加后，每张 GPU 负责一段 token 上的一部分模型计算。以 4 张卡、CP=2 、TP=2 为例，假设标准多头 Attention 的 $H$ 个头均分给两个 TP rank：

|  | TP rank 0 · 前 H/2 个头 | TP rank 1 · 后 H/2 个头 |
| --- | --- | --- |
| CP rank 0 · 序列前半段 | GPU 0 | GPU 1 |
| CP rank 1 · 序列后半段 | GPU 2 | GPU 3 |

横向是 TP 组，即 GPU 0 ↔ 1、GPU 2 ↔ 3。同一行处理同一段 token，但持有不同的权重分片。比如 QKV 投影后，每张卡只得到自己那部分头的 Q、K、V。Attention 的输出投影采用行并行时，同一行的两张卡再归约部分结果，得到这一段 token 的输出。

纵向是 CP 组，即 GPU 0 ↔ 2、GPU 1 ↔ 3。同一列处理同一组头，但持有不同序列位置的KV。以因果 Attention 为例，GPU 2 用后半段 token 的本地 Q 计算 Attention，需要 GPU 0提供前半段的 KV。GPU 3 同理，从 GPU 1 获取它那组头的 KV。CP 通信只需在对应的 TP rank 之间进行。

#### 专家并行（Expert parallelism）

![MoE 专家并行](assets/figure-08.png)

假设有 8 个专家、4 张 GPU，且 top_k = 2 ：

```text
GPU 0 拥有专家 E0、E1
GPU 1 拥有专家 E2、E3
GPU 2 拥有专家 E4、E5
GPU 3 拥有专家 E6、E7
```

假设四张 GPU 最初各自拥有本地 token：

```text
GPU0: A B C
GPU1: D E F
GPU2: G H I
GPU3: J K L
```

每个 token 是一个 D 维向量。

EP 通信前，每个 token 都经过 router。router 基本上是一个小型线性层，为每个专家产生一个分数：

$$
r(x)=xW_r
$$

经过 softmax/top-k（这里为 top-2）后，假设 GPU 0 的结果为：

```text
A → E1，权重 0.7
    E6，权重 0.3
B → E2，权重 0.6
    E4，权重 0.4
C → E0，权重 0.8
    E3，权重 0.2
```

因此，一个原始 token 可能需要由多个专家处理。GPU 0 按 token 分配结果，重新整理为连续的发送缓冲区：

<details>
<summary>专家并行中的 Token 分发</summary>

```text
发送到 GPU 0：
    C → E0
    A → E1
发送到 GPU 1：
    B → E2
    C → E3
发送到 GPU 2：
    B → E4
发送到 GPU 3：
    A → E6
```

</details>

另外 3 个 rank 也有各自的分配结果。现在每个 EP rank 执行一次 all_to_all ，之后 GPU 0 收到整个 EP 组中所有被分配给 E0 或 E1 的 token。

例如，all-to-all 后 GPU 0 可能收到：

```text
来自 GPU0 的 C → E0
来自 GPU0 的 A → E1
来自 GPU1 的 D → E0
来自 GPU2 的 H → E1
来自 GPU3 的 J → E0
来自 GPU3 的 K → E1
```

再次重新排列：

```text
E0 batch:
    C
    D
    J
E1 batch:
    A
    H
    K
```

现在每个专家可以对一批 token 执行密集矩阵乘法：

$$
Y_e=E_e(X_e)
$$

GPU 0 计算出的输出对应最初来自多张 GPU 的 token。专家计算完成后，输出必须返回最初拥有这些 token 的 rank。因此 EP 再执行一次反向 all-to-all：

```text
专家所在 rank
      ↓
专家输出
      ↓
反向 all-to-all
      ↓
原始 token 所在 rank
```

#### 与 HSDP 组合

![HSDP、CP 与 TP 组合](assets/figure-09.png)

dense 配置会在一个 device mesh 中表示所有并行维度：

```text
[dp_replicate, dp_shard, cp, tp]
```

GPU 总数为：

$$
N_{\mathrm{GPU}}=N_{\mathrm{replicate}}\times N_{\mathrm{shard}}\times N_{\mathrm{CP}}\times N_{\mathrm{TP}}
$$

例如：

```text
dp_replicate = 2
dp_shard     = 4
cp           = 2
tp           = 4
GPU 总数    = 2 × 4 × 2 × 4 = 64
```

逻辑网格为：

```text
DeviceMesh(
    shape=(2, 4, 2, 4),
    names=("dp_replicate", "dp_shard", "cp", "tp"),
)
```

可以按以下顺序应用变换：

```text
上下文并行
        ↓
张量并行或专家并行
        ↓
HSDP/FSDP
```

HSDP 必须放在 TP、CP 和 EP 之后，因为它需要看到最终的参数布局。

是否可以实现 HSDP + TP + EP + CP ？

理论可以且结果在数学上等价，但

<img src="assets/figure-10.png" alt="混合精度训练" width="320">

### 混合精度训练

训练的不同部分使用不同浮点格式，目的是加速昂贵计算，同时让关键状态具有足够精度。

| 训练部分 | 精度 | 用途 |
| --- | --- | --- |
| 优化器持续更新的参数 | FP32 | 保留细小权重更新 |
| 常规计算中的参数表示与激活 | BF16 | 降低访存、加速计算 |
| 部分矩阵乘法 | 可选 FP8 | 在支持的硬件上进一步提速 |
| 以 FP32 张量为输入的部分矩阵乘法和卷积 | 可选 TF32 乘法，FP32 累加 | 在支持的 NVIDIA GPU 上用Tensor Core 加速，保留FP32 的动态范围，以较低的乘法输入精度换取吞吐量 |
| 优化器矩状态 | FP32 | 保留累计梯度统计 |
| 分布式梯度归约 | FP32 | 减少梯度合并时的舍入误差 |
| 数值敏感运算 | 内部常用 FP32 | 提高稳定性 |

#### BF16 的使用逻辑

基本逻辑是：参数用 FP32 保存，计算时转换为 BF16

```text
FP32 参数 ──类型转换──► BF16 表示
    ▲                      │
    │                  前向/反向
    │                      │
优化器更新    ◄──    FP32 参数梯度
```

<details>
<summary>MixedPrecisionLinear 实现</summary>

```python
class MixedPrecisionLinear(nn.Module):
    def __init__(self):
        super().__init__()
        # 注册的参数持续以 FP32 保存和更新。
        self.weight = nn.Parameter(
            torch.randn(2, 3, dtype=torch.float32)
        )

    def forward(self, x):
        # 临时转换为计算所需的表示。
        x_bf16 = x.to(torch.bfloat16)
        weight_bf16 = self.weight.to(torch.bfloat16)
        # dtype 转换不会切断 autograd 连接。
        return F.linear(x_bf16, weight_bf16)

# cast 的反向会把梯度转回源参数的 dtype
```

</details>

转为 FP32 无法恢复 BF16 计算中已经丢失的精度，但后续累积和更新可以使用 FP32。

为什么需要保留 FP32 参数？

浮点数可以粗略理解为：

$$
(-1)^{\mathrm{sign}}\times 2^{\mathrm{exponent}}\times\mathrm{significand}
$$

指数位决定范围，尾数位决定相邻数值的区分精度。

| 格式 | 符号位 | 指数位 | 尾数位 | 最大有限绝对值 | 最小正正规数 | 最小相邻间隔 |
| --- | --- | --- | --- | --- | --- | --- |
| FP32 | 1 | 8 | 23 |  $3.4\times10^{38}$  |  $1.175\times10^{-38}$  |  $1.19\times10^{-7}$  |
| FP16 | 1 | 5 | 10 | 65,504 |  $6.10\times10^{-5}$  | 0.000977 |
| BF16 | 1 | 8 | 7 |  $3.39\times10^{38}$  |  $1.175\times10^{-38}$  | 0.0078125 |
| FP8 E4M3 | 1 | 4 | 3 | 448 | 0.015625 | 0.125 |
| FP8 E5M2 | 1 | 5 | 2 | 57,344 |  $6.10\times10^{-5}$  | 0.25 |

假设权重为 1.0 ，每步更新 +0.0001 。若只用 FP16 保存，1.0 之上的下一个可表示值约为 1.0009766 ：

```text
第 1 步：1.0 + 0.0001 → 舍入为 FP16 → 1.0
第 2 步：1.0 + 0.0001 → 舍入为 FP16 → 1.0
第 3 步：1.0 + 0.0001 → 舍入为 FP16 → 1.0
```

每次微小更新都消失，无法积累。

FP32 则能逐步保存：

```text
1.0001 → 1.0002 → 1.0003 → 1.0004 → 1.0005
```

当 FP32 权重积累到约 1.0005 ，临时转成 FP16 的计算权重就可能变为 1.0009766 ，前向终于能看到变化。

#### 为部分层启用 FP8

结合缩放及高精度训练状态，部分矩阵乘法可以使用 FP8。例如，只在线性层使用 FP8，其余计算保留 BF16，梯度保存使用 FP32。

FP8 表示更粗，但支持的硬件可以用更小的操作数高效执行矩阵乘法。

线性层如何使用 FP8？

$$
Y=XW^\top+b
$$

取 $X=[1.0,0.3]$ 、 $W=[0.2,-0.7]$ ，忽略 bias，原始结果为：

$$
Y=1.0(0.2)+0.3(-0.7)=-0.01
$$

E4M3 最大有限值是 448。先求最大绝对值 $a_X=1.0$ 、 $a_W=0.7$ ，再选择不超过 $448/a$ 的最大 2 的幂作为乘法缩放系数： $s_X=256$ 、 $s_W=512$ 。这些系数在转换前相乘、计算后相除。

对于输入：

$$
s_X X=[1.0\times256,0.3\times256]=[256,76.8]
$$

舍入到 E4M3 可表示值后：

$$
Q_X=[256,80]
$$

对于权重：

$$
s_W W=[0.2\times512,-0.7\times512]=[102.4,-358.4]
$$

舍入后：

$$
Q_W=[104,-352]
$$

概念上计算：

$$
Q_X Q_W^\top=256(104)+80(-352)=-1536
$$

反缩放后：

$$
\widehat Y=\frac{-1536}{256\times512}=-0.01171875
$$

```text
原始结果：-0.01000000
FP8 结果：-0.01171875
```

FP8 得到的是近似结果。常见的数据流为：

<details>
<summary>BF16 前向计算与 FP32 参数更新</summary>

```text
BF16 激活 + 较高精度权重
                  ↓
         缩放并转换操作数
                  ↓
          FP8 矩阵乘法
                  ↓
           较高精度累加
                  ↓
             BF16 输出
                  ↓
           下一个模型操作
```

</details>

因此 FP8 转换发生在选定算子边界，整条数据流不必始终保存为 FP8。

### 激活重计算（Activation checkpointing）

激活检查点是一种通过在反向传播期间重新计算一些中间结果来减少 GPU 内存使用的技术。

在训练期间，前向传递会产生称为激活（Activation）的中间张量。例如：

输入→注意力→中间张量→前馈网络→输出

通常，PyTorch 会保存许多这样的激活，因为向后传递需要它们来计算梯度。对于大型模型或长序列，这些保存的张量可能会消耗大量 GPU 内存。

使用激活检查点：

1. 前向传递将输入保存到选定的模块，但丢弃其许多内部激活。

2. 当向后传递到达该模块时，PyTorch 重新运行其前向计算以重新创建丢失的激活。

3. 它使用这些重新创建的激活来计算梯度。

| 维度 | 普通训练 | 激活重计算 |
| --- | --- | --- |
| 保存的激活 | 多 | 少 |
| 显存占用 | 高 | 低 |
| 计算量 | 前向 + 反向 | 前向 + 部分重算 + 反向 |
| 速度 | 通常更快 | 通常更慢 |

为什么通常选择对前馈（FFN）模块进行检查点处理，而不是对注意力（attention）模块进行处理？

1. 前馈网络会产生巨大的中间张量，其维度通常是隐藏层维度的数倍，在多层网络中保存这些扩展后的张量会消耗大量内存。通过对前馈网络设置检查点，可以在反向传播过程中舍弃这些张量，并在需要时重新计算它们。

2. 当序列长度较长时，重新计算注意力机制的代价会变得非常高昂。在模型维度固定的情况下，注意力计算的开销大致随序列长度的平方增长，而前馈计算的开销仅随序列长度呈线性增长。

3. FlashAttention 机制本身已经避免了存储注意力计算中最大的中间张量。FlashAttention 采用分块（tile）方式进行注意力计算，无需将完整的权重矩阵（或中间矩阵）存储在 GPU 显存中。此外，其反向传播实现过程也包含对部分注意力相关数值的重新计算。

### 其他训练技巧

#### 滑动窗口注意力（Sliding-window Attention）

OLMo 3 每四层采用以下模式：

```text
第 1 层：最近 4,096 个 token 的因果 attention
第 2 层：最近 4,096 个 token 的因果 attention
第 3 层：最近 4,096 个 token 的因果 attention
第 4 层：完整因果 attention
```

这样不必每层都做完整的 $O(n^2)$ attention，同时仍保留全局信息传递路径。

例如 $x_{7000}$ 在完整因果 attention 中可直接看到 $x_0$ 到 $x_{7000}$ ；在窗口为 4096 的局部层中，只直接看到 $x_{2905}$ 到 $x_{7000}$ 。对应 mask 为：

```math
M_{ij}=\begin{cases}0,& j\le i\ \text{且}\ i-j<4096\\-\infty,&\text{其他情况}\end{cases}
```

关键是“直接”：更远的信息仍可能通过前面层的表示传过来。

#### 用 PyTorch 加速 attention

简单因果 attention 可以使用 PyTorch SDPA：

```text
import torch.nn.functional as F

out = F.scaled_dot_product_attention(
    q, k, v,
    is_causal=True,
)
```

这样写时，PyTorch 的 SDPA dispatcher 会自动在可用加速方法中选择。在 CUDA 上，这些方法可能包括 FlashAttention、memory-efficient attention、cuDNN attention 或回退的math 实现。根据当前 PyTorch 文档说明，所有加速方法默认启用，SDPA 会根据输入尝试选择最合适的方法。即：

```text
PyTorch dispatcher
       ↓
检查设备 / dtype / shape / mask 等
       ↓
选择符合条件的优化后端
       ↓
Flash / cuDNN / efficient / math
```

因此：

- 不要手动编写 attention 运算，使用 PyTorch SDPA。

- 如果只需要简单的因果 attention，一般不要手动创建 causal mask，而是传入：

```text
is_causal=True
```

这样 dispatcher 更有机会使用优化 kernel。

#### 理智选择 Norm 的位置

LLM 通常使用 RMSNorm。与 LayerNorm 不同，RMSNorm 不减去均值，而是主要控制均方根幅度：

$$
\mathrm{RMSNorm}(z)=g\odot\frac{z}{\sqrt{\frac1d\sum_i z_i^2+\epsilon}}
$$

向 Transformer 主干添加 Norm 有三种方式：

1. Post-Norm：

```text
h = RMSNorm(x + Attention(x))
y = RMSNorm(h + FFN(h))
```

优点：在深层中保留完整表达能力，避免信号稀释，通常用于较小的 Transformer 模型（少于12 层）。

2. Pre-Norm：

```text
h = x + Attention(RMSNorm(x))
y = h + FFN(RMSNorm(h))
```

优点：loss 曲线平滑，梯度稳定，不再需要激进的学习率 warmup。它是 LLaMA 和 GPT 变体等大模型（通常超过 24 层）的默认选择。

3. Reordered norm：

```text
h = x + RMSNorm(Attention(x))
y = h + RMSNorm(FFN(h))
```

优点：普通 Pre-Norm 控制 attention 的输入，但 attention 本身仍可根据学到的参数输出任意幅度的更新。Reordered norm 显式控制每次更新的幅度，可能更有助于训练稳定性。

#### 跳过异常参数更新

SkipStepAdamW 在普通 AdamW 上增加异常检测，根据近期 loss 和梯度范数判断是否跳过本次更新。按 OLMo 的默认设置，满足以下条件时跳过更新：

$$
L_t>\mu_L+6\sigma_L\quad\text{或}\quad G_t>\mu_G+6\sigma_G
$$

$L_t$ 是当前 loss， $G_t$ 是当前梯度范数。均值和标准差由最多 128 次历史观测计算，不包含当前观测。

```text
历史 loss 均值：2.0，标准差：0.1
阈值：2.0 + 6 × 0.1 = 2.6
当前 loss = 2.2 → loss 检查通过
当前 loss = 4.0 → 跳过本次更新
```

梯度范数也必须通过检查。初期收集历史时允许正常更新；按文中默认设置，记录 64 次 loss 后开始检查。

<a id="section-8"></a>

## 构建预训练 Pipeline

### 多阶段预训练

OLMo 3 和 Qwen3 恰好采用了相近的三阶段策略：

```text
大规模通用预训练
          ↓
高质量、能力导向的训练
          ↓
长上下文扩展
          ↓
最终 base model
```

这些都属于 base model 训练；SFT、DPO 和 RL 在之后进行。

| 阶段 | OLMo 3 7B Base | Qwen3-0.6B Base | 目标 |
| --- | --- | --- | --- |
| 通用预训练 | Dolma 3 Mix，5.93T tokens | 超过 30T tokens，119 种语言 | 获得广泛语言、知识和代码能力 |
| Midtraining | Dolma 3 Dolmino，100B tokens | 额外约 5T tokens | 强化数学、代码、STEM、QA 和推理 |
| 长上下文扩展 | Longmino，50Btokens，上下文扩展到约 65K | 高质量长文本，上下文扩展到 32K | 适应长距离attention 和位置关系 |

这里的重点不是所有 LLM 都必须分三阶段，而是：不同能力需要不同训练信号，可以相应调整数据分布和序列长度。

#### 阶段一：大规模通用预训练

第一阶段为模型建立通用语言与世界模型基础：

- 语法与句法。

- 词语和概念之间的关系。

- 通用事实知识。

- 基础代码模式。

- 常见推理模式。

- 多种写作风格。

- 初步 in-context learning 能力。

- 广泛的领域和语言覆盖。

通常大部分计算预算花在这里。数据规模大、类型多，但平均质量往往低于后续阶段。

OLMo 3 从更大的 9.3T-token Dolma 3 数据池中选择约 5.9T tokens，数据池包括：

- 网页。

- 源代码。

- 用 olmOCR 处理的科学 PDF。

- 数学。

- 百科文本。

- 书籍和其他文档。

Qwen3 同样使用网页和 PDF 类文档，也使用 Qwen2.5-VL 提取文档内容，并用 Qwen2.5 模型生成部分数学和代码内容。

典型记录如下：

```json
{
  "id": "web-001",
  "text": "Photosynthesis converts light energy into chemical energy.\nIn plants, this process occurs primarily in chloroplasts..."
}
```

<details>
<summary>代码语料样例</summary>

```json
{
  "id": "code-001",
  "text": "def binary_search(values, target):\n    low, high = 0, len(values) - 1\n    while low <= high:\n        mid = (low + high) // 2\n        if values[mid] == target:\n            return mid\n..."
}
```

</details>

```json
{
  "id": "forum-001",
  "text": "I replaced the damaged capacitor, but the power supply still shuts down under load. What other components should I test?"
}
```

#### 阶段二：Midtraining / 质量退火

第二阶段的重点从覆盖面转向能力密度。

它旨在提升：

- 数学。

- 编程。

- 科学推理。

- 阅读理解。

- 问答。

- 多步推理。

- 遵循结构化任务格式。

这一阶段通常采用：

- 更小的学习率。

- 更小、更干净的数据集。

- 更多合成样本。

- 更难的样本。

- 有意调整的领域配比。

- 继续使用 next-token loss。

这一阶段也称为 midtraining、annealing、知识密集训练、能力训练或高质量继续预训练。

OLMo 的 Dolmino 包含高质量网页、科学 PDF、代码、数学、QA、指令和推理轨迹。文中100B-token 配比包括：

- 22.5% 高质量 Common Crawl。

- 10% StackEdu fill-in-the-middle 代码。

- 10% 合成 CraneCode。

- 10.7% Dolmino Math。

- 此外还有合成 QA、阅读理解、数学与代码推理轨迹，以及少量指令数据。

Qwen3 的第二阶段同样提高 STEM、代码、推理和知识密集数据的占比。Qwen 报告使用Qwen2.5-Math 和 Qwen2.5-Coder 生成教材、问答对和代码片段，但没有公布像 OLMo 那样精确的数据配比。

<details>
<summary>合成数学样例</summary>

```json
{
  "source": "synthetic-math",
  "text": "Problem: A tank is initially 3/5 full. After 120 liters are removed, it is 1/3 full. What is the tank's capacity?\n\nSolution: Let the capacity be C liters. The change in the filled fraction is 3/5 - 1/3 = 4/15. Therefore, (4/15)C = 120, so C = 450 liters.\n\nAnswer: 450 liters."
}
```

</details>

<details>
<summary>阅读理解样例</summary>

```json
{
  "source": "reading-comprehension",
  "text": "Passage: The city introduced a congestion charge in 2022. Traffic volume fell by 12%, while public-transit ridership increased by 8%...\n\nQuestion: What evidence suggests that some commuters changed transportation modes?\n\nAnswer: Traffic decreased while public-transit use increased, suggesting that some drivers switched to transit."
}
```

</details>

<details>
<summary>代码填空样例</summary>

```json
{
  "source": "code-fim",
  "text": "<fim_prefix>def merge(left, right):\n    result = []\n    while left and right:\n<fim_suffix>    return result + left + right\n<fim_middle>        if left[0] <= right[0]:\n            result.append(left.pop(0))\n        else:\n            result.append(right.pop(0))\n"
}
```

</details>

#### 阶段三：长上下文扩展

推理程序允许输入 32K 或 65K tokens，并不意味着主要在 4K/8K 上训练的模型就能可靠使用这些上下文。

第三阶段教会模型：

- 使用超出原训练范围的位置编码。

- 检索文档远处的信息。

- 关联跨章节引用。

- 保持主题和实体的一致性。

- 理解长篇论证。

- 处理长代码文件、论文、报告和日志。

- 在扩展后的序列长度下保持数值稳定。

OLMo 3 用 YaRN 将上下文扩展到 65,536 tokens。Longmino 的候选池约 639B tokens，将PDF 按长度分组，从 8K–32K 到超过一百万 tokens；最终 7B 模型的这一阶段使用约 50B tokens。Qwen3 则用高质量长文本将上下文扩展到 32K。

长文档记录示例（省略部分用占位文本表示）：

<details>
<summary>长文档记录样例</summary>

```json
{
  "id": "scientific-report-001",
  "metadata": {
    "source": "science_pdf",
    "token_count": 48317
  },
  "text": "Title: Long-Term Effects of Coastal Erosion\n\nAbstract\n...\n\n1. Introduction\nThe monitoring program began in 1987...\n\n2. Measurement Method\n...\n\n[approximately 40,000 tokens of connected material]\n\n3. Discussion\nThe anomaly first reported in Section 2.4 can now be explained by...\n\nAppendix A: Measurement Stations\n..."
}
```

</details>

### 阶段之间的衔接

<details>
<summary>三阶段训练的检查点衔接</summary>

```text
阶段一
随机权重
+ 通用数据
+ 8K 上下文
        │
        │ 模型 checkpoint + 优化器状态
        ▼
阶段二
已训练权重
+ 高质量定向数据
+ 新学习率计划
+ 重置 trainer 进度
+ 8K 上下文
        │
        │ 模型 checkpoint + 优化器状态
        ▼
阶段三
已训练权重
+ 长文档数据
+ YaRN 位置缩放
+ 文档感知的 packed batch
+ 上下文并行
+ 64K 上下文
```

</details>

#### YaRN RoPE scaling

YaRN: Efficient Context Window Extension of Large Language Models（ICLR 2024）

YaRN 在复用预训练权重的基础上扩展上下文，文中 OLMo 的例子是从 8,192 扩到 65,536 tokens。

RoPE 对 query/key 向量中的成对维度进行旋转，角度由位置决定：

位置 $p$ 上的旋转角度 $=p\theta_i$ 。

不同维度使用不同频率 $\theta_i$ ，共同表达相对位置。在 8K 范围训练的模型直接面对 64K，会遇到训练中未见过的大相对距离，attention 可能退化。

一种简单缩放是将所有频率除以 8：

$$
\theta'_i=\theta_i/8
$$

这把 64K 的位置范围压缩到近似原来的 8K，但统一压缩也会让相邻位置更难区分。YaRN 根据频率区别处理：

| 频率范围 | 处理方式 |
| --- | --- |
| 有助于局部细粒度区分的高频 | 尽量保留 |
| 表达较大尺度位置的低频 | 缩放以适应长上下文 |
| 中间频率 | 在两种策略间平滑过渡 |

### 预训练流程图

[pretraining_flowchart.html](attachments/pretraining_flowchart.html?raw=true)

在代码中，使用统一训练框架支持三个阶段的训练，且该框架对下述方法做了基本实现：

- YaRN

- FP16/FP8 精度开关

- FSDP 及三种并行方法（CP/TP/EP）的结合

- 激活重计算

大家可以结合代码理解相关技术细节，后续如有需要，可作为参考样例使用。

<a id="section-9"></a>

## 后训练

后训练部分不是本篇的重点，且大家对后训练通常比较了解，所以本篇简单给出一种方法，不做深入分析。（代码里只实现到预训练，暂时也没有实现该部分）

### 有监督微调 (SFT)

#### 数据集.

Think 数据包含数学、代码、指令遵循，以及带推理轨迹的对话样本。Think 7B 混合了OpenThoughts 3 等现有来源和新生成、重新生成的回答。assistant 内容使用 `<think>... </think>` 包住推理过程，之后给出答案。

一个简化的 SFT 示例：

<details>
<summary>SFT 对话样例</summary>

```json
{
  "messages": [
    {
      "role": "user",
      "content": "A shop sells notebooks for $3 each. Alice buys 4 notebooks and pays with $20. How much change should she receive?"
    },
    {
      "role": "assistant",
      "content": "<think>\nFour notebooks cost 4 × $3 = $12. Subtracting the cost from the payment gives $20 − $12 = $8.\n</think>\nAlice should receive $8 in change."
    }
  ]
}
```

</details>

Think 样本的 assistant 内容也可以包含推理轨迹和最终答案。

#### 模型组件.

- 从已有 checkpoint 初始化的可训练语言模型。

- tokenizer 和 chat template，用于将 system、user、assistant、tool 消息序列化。

#### 训练目标.

SFT 仍然做 next-token prediction，只是监督目标集中在示范的 assistant 回答上：

$$
\mathcal{L}_{\mathrm{SFT}}=-\frac{1}{\lvert A\rvert}\sum_{t\in A}\log \pi_{\theta}\bigl(y_t\mid x,y_{\lt t}\bigr)
$$

$x$ 是 prompt 或对话历史， $A$ 是参与监督的 assistant token 位置集合。prompt 和 padding 不计入 loss。

### 强化学习

#### 偏好数据.

同一 prompt 对应较受偏好的 chosen 和较不受偏好的 rejected 。偏好不一定来自人工标注：已发布的 Think 数据集包含由不同规模 Qwen 模型生成的 “delta learning” 配对。

以下是归一化后的概念示例，不代表 Hub 上的精确 schema：

```json
{
  "prompt": "What is 12 × 13?",
  "chosen": "156",
  "rejected": "146"
}
```

RL 本身不要求人工反馈，要求的是奖励信号。 奖励可以来自人、程序检查或另一个模型。

| 方法 | 反馈来源 | 示例 |
| --- | --- | --- |
| RLHF：人类反馈强化学习 | 人工判断，通常用来训练reward model | 人给答案排序，奖励模型学习偏好 |
| RLAIF：AI 反馈强化学习 | AI 生成的评价或偏好 | LLM judge 给回答打分 |
| RLVR (RL with verifiable rewards)：可验证奖励强化学习 | 验证结果的 checker | 代码通过测试，数学答案正确 |

RLVR 的流程为：

```text
策略生成解答
 → checker 验证结果
 → 分配奖励
 → RL 更新策略
```

例如编程任务提供题目和测试，模型生成代码，测试结果提供奖励，不需要人工逐一排序。checker 通常是执行测试或应用任务规则的程序，不必是 LLM。

| 任务 | 常见 checker | 奖励示例 |
| --- | --- | --- |
| 数学 | 提取最终答案，与标准答案作数值或符号比较 | 正确 1，错误 0 |
| 编程 | 在隔离环境中运行单元测试 | 通过比例，或全部通过才得 1 |
| 指令遵循 | 用代码检查明确约束 | 包含指定词，恰好三个要点 |
| 结构化输出 | 解析并验证 schema | JSON 合法且字段完整得 1 |
| 游戏、形式化证明 | 环境或证明助手验证 | 获胜或证明通过得 1 |

当“解释是否有帮助”“故事是否吸引人”等质量难以用明确规则判断时，可以使用 LLM judge。这属于模型评价，不等同于严格可验证的反馈；两类信号也可以结合。

#### 模型组件.

- 一个可训练的策略模型，通常从 SFT 初始化。

- 一个冻结的参考模型，通常是起始 SFT checkpoint。

- 配对回答 loader 和回答 token mask。

- 比较策略与参考模型概率的 loss。

参考模型的 log probability 可以提前计算并缓存。DPO 不需要训练独立 reward model、value network，也不需要每个训练 step 都生成新回答。

#### 训练目标.

对 prompt $x$ 、偏好回答 $y^+$ 和非偏好回答 $y^-$ ：

$$
\mathcal L_{\mathrm{DPO}}=-\log\sigma\left(\beta\left[\log\frac{\pi_\theta(y^+\mid x)}{\pi_{\mathrm{ref}}(y^+\mid x)}-\log\frac{\pi_\theta(y^-\mid x)}{\pi_{\mathrm{ref}}(y^-\mid x)}\right]\right)
$$

回答的 log probability 由其 token log probability 累加得到。该目标鼓励相对于 reference，扩大 chosen 对 rejected 的偏好优势；它并不保证每一步都让 chosen 的绝对概率上升。

<a id="section-10"></a>

## Say something

个人认为的智能体构建 · 知识关系图如下：

![智能体构建知识关系图](assets/figure-11.png)

本篇内容为“1️⃣ 从零构建语言模型”，此外，我还分享过如下内容：

2️⃣ 构建多模态大模型：[从文生图到原生多模态 LLMs](https://github.com/Feaxure-fresh/From-T2I-to-Native-Multimodal-LLMs)

3️⃣ 基于现有框架构建智能体：[从零开始构建一个AI Agent](https://github.com/Feaxure-fresh/AI-Agent-with-LangGraph)

4️⃣ 从零实现智能体：[从零开始构建 Claude Code](https://github.com/Feaxure-fresh/Claude-Code-from-Scratch)

其中，1️⃣ 3️⃣ 4️⃣ 我都从代码角度做了一些理解分析和简单实现，从零构建多模态大模型还是有点太复杂了🥲

理论上，有了这些基础知识再加上一些或简单或复杂的技术细节，是可以从零开始构建一个完整智能体的。

但，学习这些也不是为了完整构建一个智能体，更多的是对技术细节有一个概念，没准之后哪天建模时想起来就能用上了。例如遇到显存溢出，不是一味地减小 batch size（大 batch size 有自己的优势），或许 FSDP 可解君忧，hh～
