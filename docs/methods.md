# 方法方案说明

本项目围绕“小学数学应用题自动解题”实现两条方案：LoRA/PEFT 微调作为主干能力，检索增强 Few-shot 作为推理阶段增强。两种方案都遵守课程规则：只使用 `train.json` 训练、验证和调参，`test.json` 只用于最终生成提交文件。

## 总体流程

推荐按下面顺序完成实验和提交：

1. 用 `check_rocm_env.py` 确认 WSL/ROCm/PyTorch 能看到 AMD GPU。
2. 用小样本命令跑通 `qwen_ft.py`，确认模型下载、LoRA 训练、验证和 adapter 保存都正常。
3. 跑主训练，得到 `output/qwen-lora-main/best_adapter`。
4. 用 `eval_fewshot.py` 在 `train.json` 的固定验证切分上比较 `few-shot-k=0/1/3/5`。
5. 用验证集 `accuracy` 最高的 `k` 作为最终推理参数。
6. 用 `infer.py` 读取 `test.json` 并生成每行 `id,ret` 的提交 CSV。
7. 用 `head` 和 `wc -l` 检查 CSV 内容和行数，确认没有表头后上传比赛平台。

关键原则：`test.json` 只用于最终推理，不能用来选择 `k`、调 prompt、人工修答案。

## 方案一：LoRA/PEFT 微调

### 核心思路

将题目视为输入 `x`，将数字答案视为输出 `y`，对 `Qwen/Qwen2.5-0.5B-Instruct` 进行有监督微调。为了符合 0.5B 模型限制并降低训练成本，训练时不更新基座模型全部参数，而是在 attention 和 MLP 线性层上挂载 LoRA adapter。

### 实现内容

- 训练脚本：`qwen_ft.py`
- 基座模型：`Qwen/Qwen2.5-0.5B-Instruct`
- 默认 LoRA 配置：`r=16`、`alpha=32`、`dropout=0.05`
- 默认训练配置：`epochs=6`、`learning_rate=2e-4`、`batch_size=2`、`grad_accum=8`
- 固定 seed 从 `train.json` 切分训练集和验证集，默认验证比例为 `0.1`
- 每轮验证 exact match，并保存当前最佳 adapter 到 `output/qwen-lora-main/best_adapter`
- 使用 `answer_utils.py` 对整数、小数、分数、带分数、百分数做统一后处理

### 训练命令

先做小样本冒烟：

```bash
python qwen_ft.py \
  --output-dir output/smoke \
  --train-max-samples 64 \
  --validation-max-samples 32 \
  --eval-max-samples 32 \
  --epochs 1 \
  --batch-size 1 \
  --grad-accum 1 \
  --save-steps 20 \
  --no-swanlab
```

主实验：

```bash
python qwen_ft.py \
  --output-dir output/qwen-lora-main \
  --lora-r 16 \
  --lora-alpha 32 \
  --lora-dropout 0.05 \
  --learning-rate 2e-4 \
  --epochs 6 \
  --batch-size 2 \
  --grad-accum 8
```

训练完成后重点保留这些信息用于报告：

- `output/qwen-lora-main/best_metrics.json`
- `output/qwen-lora-main/final_metrics.json`
- `output/qwen-lora-main/eval_metrics.jsonl`
- 线上提交分数截图

### 报告记录点

- LoRA 微调前后验证集 exact match 对比
- 不同 `r`、学习率、训练轮数的消融
- 错误样例类型：小数、分数、百分数、多步长题、题干歧义
- 最佳 adapter 的验证指标和最终线上提交分数

## 方案二：检索增强 Few-shot

### 核心思路

小学数学题具有较强题型重复性。推理时先从 `train.json` 中检索与当前题目相似的训练题，把这些“题目-答案”作为 few-shot 示例放入 prompt，再让 LoRA 微调后的模型回答当前题。这样可以帮助模型识别题型、模仿相近题的答案格式，并减少自由生成带来的格式错误。

Few-shot 体现在推理 prompt 中，而不是训练阶段。结构如下：

```text
system: 直接输出数字答案
user: 相似训练题 1
assistant: 答案 1
user: 相似训练题 2
assistant: 答案 2
user: 当前测试题
assistant: 模型生成答案
```

### 实现内容

- 检索模块：`retrieval_fewshot.py`
- 推理入口：`infer.py`
- 验证入口：`eval_fewshot.py`
- 检索算法：无外部依赖 BM25
- 分词策略：中文单字、中文二元字符、数字、英文 token
- 推理参数：`--few-shot-k` 控制示例数量，默认 `0` 表示关闭检索增强
- 检索库只来自训练集；验证时只用 train split 建库，在 eval split 上评估，避免验证样本检索到自己

### 如何选择最佳 k

先固定同一个 LoRA adapter，比较不同 `k` 的验证集准确率。`k=0` 是不用 Few-shot 的 baseline。

快速扫 200 条验证样本：

```bash
python eval_fewshot.py --adapter-path output/qwen-lora-main/best_adapter --few-shot-k 0 --limit 200 --output-path output/fewshot_eval_k0_200.json
python eval_fewshot.py --adapter-path output/qwen-lora-main/best_adapter --few-shot-k 1 --limit 200 --output-path output/fewshot_eval_k1_200.json
python eval_fewshot.py --adapter-path output/qwen-lora-main/best_adapter --few-shot-k 3 --limit 200 --output-path output/fewshot_eval_k3_200.json
python eval_fewshot.py --adapter-path output/qwen-lora-main/best_adapter --few-shot-k 5 --limit 200 --output-path output/fewshot_eval_k5_200.json
```

查看准确率：

```bash
grep -H '"accuracy"' output/fewshot_eval_k*_200.json
```

如果 `k=3` 最好，就去掉 `--limit` 跑完整验证集确认：

```bash
python eval_fewshot.py \
  --adapter-path output/qwen-lora-main/best_adapter \
  --few-shot-k 3 \
  --output-path output/fewshot_eval_k3_full.json
```

选择原则：

- `k=0`：不用 Few-shot，是基线。
- `k=1`：最稳，示例少，不容易干扰模型。
- `k=3`：通常信息量和 prompt 长度比较平衡。
- `k=5`：可能更强，也可能因示例太多干扰输出。

最终只用完整验证集 `accuracy` 最高的 `k` 生成测试集提交。

### 生成可提交 CSV

如果最终不用 Few-shot：

```bash
python infer.py \
  --adapter-path output/qwen-lora-main/best_adapter \
  --input-path test.json \
  --output-path submit.csv
```

如果最终选择 `k=3`：

```bash
python infer.py \
  --adapter-path output/qwen-lora-main/best_adapter \
  --input-path test.json \
  --output-path submit_fewshot_k3.csv \
  --few-shot-k 3 \
  --few-shot-train-path train.json \
  --few-shot-max-question-chars 120
```

检查 CSV：

```bash
head -5 submit_fewshot_k3.csv
wc -l submit_fewshot_k3.csv
```

提交文件每行必须包含 `id,ret` 两列，`id` 是 `test.json` 中的题目 id，`ret` 是预测答案；不要在第一行写 `id,ret` 表头。`test.json` 有 8000 条数据，所以 CSV 应为 8000 行。

### 报告记录点

- `k=0/1/3/5` 的验证集 exact match 对比
- 展示 2 到 3 个检索示例，说明检索到的相似题为何有帮助
- 分析失败样例：词面相似但题型不同、示例过长干扰模型、模型照搬示例答案
- 与方案一的关系：方案二不重新训练模型，是对方案一最佳 adapter 的推理增强

## 两种方案对比

| 维度 | LoRA/PEFT 微调 | 检索增强 Few-shot |
| --- | --- | --- |
| 阶段 | 训练阶段 | 推理阶段 |
| 主要文件 | `qwen_ft.py` | `retrieval_fewshot.py`、`infer.py`、`eval_fewshot.py` |
| 数据使用 | 只用 `train.json` 训练和验证 | 只从 `train.json` 检索示例 |
| 是否更新模型参数 | 更新 LoRA adapter | 不更新参数 |
| 成本 | 需要 GPU 训练 | 主要增加检索和更长 prompt |
| 适合解决的问题 | 提升整体数学题回答能力 | 利用相似题型，稳定输出格式 |
| 风险 | 过拟合、高频答案偏置 | 检索样例不匹配、prompt 过长 |

推荐最终流程：先训练并选择验证集最佳 LoRA adapter，再在同一验证切分上比较 `few-shot-k`，最后只用验证集最优配置生成 `submit.csv`。
