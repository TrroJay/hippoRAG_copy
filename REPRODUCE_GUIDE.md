# HippoRAG Baseline 复现方案

## 1. 前置条件

| 项目 | 要求 | 说明 |
|---|---|---|
| GPU 显存 | **18-20 GB** | NV-Embed-v2 需要单卡 20GB 左右 |
| 备选 GPU | **1-2 GB** | 若显存不足，可换 `facebook/contriever-msmarco` |
| API Key | 灵积 (Qwen) | 用于 OpenIE（sample）+ Fact Reranking + QA |
| Python | 3.10 | 必须 |

## 2. 环境安装

```bash
conda create -n hipporag python=3.10 -y
conda activate hipporag
pip install -e .
```

设置环境变量：
```bash
export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false

# 代码底层用 openai 库调用 API，只需把 base_url 指向 Qwen 即可
export OPENAI_API_KEY="sk-your-qwen-api-key"
```

## 3. 准备预计算 OpenIE（关键步骤）

代码根据 `--llm_name` 查找对应的 OpenIE 文件：
- 你配置的是 `qwen-max`
- 代码会找 `outputs/musique/openie_results_ner_qwen-max.json`
- 但仓库自带的是 `openie_results_ner_gpt-4o-mini.json`

**解决办法**：复制一份匹配的文件名

```bash
cd outputs/musique
cp openie_results_ner_gpt-4o-mini.json openie_results_ner_qwen-max.json
cd ../..
```

> 这样 MuSiQue 全量运行时就会直接复用，**零 API 消耗**。

## 4. Sample 冒烟测试（在线 OpenIE）

验证整个 pipeline（OpenIE → 建图 → Embedding → 检索 → QA）是否能跑通：

```bash
python main.py \
  --dataset sample \
  --llm_base_url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --llm_name qwen-max \
  --embedding_name nvidia/NV-Embed-v2 \
  --force_index_from_scratch true \
  --force_openie_from_scratch true
```

**预期**：
- 3 篇文档会调用 Qwen API 做 NER + Triple Extraction（约 6 次调用）
- 然后建图、编码、检索、QA
- 最终看到 `Evaluation results for retrieval` 和 `Evaluation results for QA`

**如果显存不足**，先换轻量 embedding 验证流程：
```bash
# 把 --embedding_name 换成 contriever，显存降到 1GB
--embedding_name facebook/contriever-msmarco
```

## 5. MuSiQue 全量 — DPR Baseline

使用本方案提供的脚本（避开 `StandardRAG` 的 bug）：

```bash
python run_baseline_dpr.py
```

**原理**：
- 仍然用 `HippoRAG.index()` 做索引（会建图，但 DPR 检索时不使用图）
- 调用 `HippoRAG.rag_qa_dpr()` 执行纯 Dense Passage Retrieval + QA
- 评估指标自动计算并保存到 `outputs/musique_baseline_dpr/baseline_dpr_results.json`

## 6. MuSiQue 全量 — HippoRAG Baseline

```bash
python main.py \
  --dataset musique \
  --llm_base_url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --llm_name qwen-max \
  --embedding_name nvidia/NV-Embed-v2 \
  --force_index_from_scratch true \
  --force_openie_from_scratch false
```

**各阶段 API 消耗**：
- **OpenIE**：复用预计算结果，**0 次调用**
- **Fact Reranking**：1000 query × 1 次 = **~1000 次调用**（prompt 短，费用低）
- **QA**：1000 query × 1 次 = **~1000 次调用**
- **合计**：约 2000 次 Qwen API 调用

## 7. 结果对比

跑完两个 baseline 后，记录以下指标：

| 指标 | DPR Baseline | HippoRAG | 说明 |
|---|---|---|---|
| `recall@1` | | | 检索 top-1 召回 |
| `recall@5` | | | 检索 top-5 召回 |
| `recall@10` | | | 检索 top-10 召回 |
| `recall@20` | | | 多跳问题关键指标 |
| `recall@50` | | | |
| `em` | | | QA Exact Match |
| `f1` | | | QA F1 Score |

HippoRAG 论文的典型表现：在多跳数据集上，`recall@20` 相比 DPR 通常有 **10-30% 的绝对提升**。

## 8. 常见问题

### Q1: 显存 OOM 怎么办？
方案 A（换轻量 embedding）：
```python
# run_baseline_dpr.py 中修改
EMBEDDING_NAME = "facebook/contriever-msmarco"
```

方案 B（减小 batch size）：
```python
embedding_batch_size=1  # 默认 8，改为 1
```

方案 C（用 int8，需改代码）：
在 `BaseConfig` 中设置 `embedding_model_dtype="float16"`（已是默认）。代码暂无内置 INT8 支持。

### Q2: 可以跳过 Fact Reranking 省 API 吗？
可以。修改 `src/hipporag/HippoRAG.py` 的 `rerank_facts()` 方法，直接返回 embedding top-k 结果而不调用 `self.rerank_filter()`。但会牺牲少量精度。

### Q3: 为什么不用 `main_dpr.py`？
`main_dpr.py` 使用 `StandardRAG` 类，该类存在两个 bug：
1. 第 94-95 行有 `ipdb.set_trace()` 断点
2. `rag_qa()` 调用了不存在的 `retrieve_dpr()` 方法

因此使用 `HippoRAG.rag_qa_dpr()` 更稳妥。

### Q4: 后续做算法改进时，需要重新跑 DPR 吗？
不需要。你的三个优化方向（Seed Node 加权、Dense+PPR 混合、Query-aware Edge Weighting）都是在 HippoRAG 检索侧做改进。跑完 DPR baseline 后，只需不断修改 HippoRAG 的检索逻辑，和固定的 DPR 结果对比即可。
