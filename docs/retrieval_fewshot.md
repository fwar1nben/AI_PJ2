# 检索增强 Few-shot 方案说明

## 方法动机

小学数学应用题存在大量相似题型，例如行程、工程、倍数、比例、百分数和“至少需要几条船”这类向上取整题。直接让模型零样本回答时，模型需要同时判断题型、选择公式并保持答案格式；检索增强 Few-shot 先从训练集中找出相似题，把“题目-答案”示例放进 prompt，让模型模仿同类题的输出格式和解题模式。

## 实现方式

- `retrieval_fewshot.py` 实现无外部依赖的 BM25 检索器。
- 分词策略同时使用中文单字、中文二元字符、数字和英文 token，适合短中文题干。
- `infer.py` 增加 `--few-shot-k`、`--few-shot-train-path`、`--few-shot-max-question-chars`。
- few-shot prompt 结构为：system 指令、若干训练集相似题 user/assistant 示例、当前测试题 user、assistant 生成位置。
- 示例答案会经过 `answer_utils.normalize_answer` 规范化，保持整数、小数、分数、带分数、百分数等合法格式。

## 防止数据泄漏

- 推理时检索库只来自 `train.json`。
- `test.json` 只用于生成最终 `submit.csv`，不参与调参。
- `eval_fewshot.py` 会先把 `train.json` 固定 seed 切成 train/eval 两部分，只用 train split 建检索库，再在 eval split 上评估 exact match。

## 推荐实验

先训练 LoRA adapter，然后比较不同 `k`：

```bash
python eval_fewshot.py --adapter-path output/qwen-lora-main/best_adapter --few-shot-k 0 --limit 200 --output-path output/fewshot_eval_k0.json
python eval_fewshot.py --adapter-path output/qwen-lora-main/best_adapter --few-shot-k 1 --limit 200 --output-path output/fewshot_eval_k1.json
python eval_fewshot.py --adapter-path output/qwen-lora-main/best_adapter --few-shot-k 3 --limit 200 --output-path output/fewshot_eval_k3.json
python eval_fewshot.py --adapter-path output/qwen-lora-main/best_adapter --few-shot-k 5 --limit 200 --output-path output/fewshot_eval_k5.json
```

如果 `limit=200` 的结果稳定，再去掉 `--limit` 跑完整验证集。最终只选择验证集最优参数生成测试集提交：

```bash
python infer.py \
  --adapter-path output/qwen-lora-main/best_adapter \
  --few-shot-k 3 \
  --output-path submit_fewshot_k3.csv
```

## 报告记录点

- 对比 zero-shot/LoRA 直接推理与 retrieval few-shot 的验证集 exact match。
- 记录 `k=0/1/3/5` 的消融结果。
- 展示 2 到 3 个检索示例，说明相似题如何帮助模型保持题型和答案格式。
- 分析失败样例：检索到相似词但题型不同、示例过长导致 prompt 干扰、模型照搬示例答案等。
