# 小学数学应用题自动解题

本项目面向课程实践“小学数学应用题自动解题”，目标是让 0.5B 或更小模型读入小学 1-6 年级数学应用题，并输出不带单位的答案。当前实现包含两种方案：

- **方案一：LoRA/PEFT 微调**：对 `Qwen/Qwen2.5-0.5B-Instruct` 做参数高效微调，得到适配数学题的 LoRA adapter。
- **方案二：检索增强 Few-shot**：推理时从 `train.json` 检索相似题作为 few-shot 示例，增强题型识别和答案格式稳定性。

详细方法介绍见 [docs/methods.md](docs/methods.md)。

## 规则约束

- 只允许使用 `train.json` 做训练、验证、增强和调参。
- `test.json` 只用于最终推理生成提交文件，不能用于调参或人工处理。
- 推理模型限制为 0.5B 或更小，本仓库默认使用 Qwen2.5-0.5B。
- 模型权重、checkpoint、SwanLab 日志和 `submit.csv` 不提交进 git。

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `qwen_ft.py` | LoRA/PEFT 微调训练脚本 |
| `infer.py` | 生成 DataFountain 提交 CSV，支持检索增强 Few-shot |
| `eval_fewshot.py` | 在训练集固定切分上评估 Few-shot 检索增强 |
| `answer_utils.py` | 答案规范化和 exact match 计算 |
| `retrieval_fewshot.py` | BM25 相似题检索 |
| `check_rocm_env.py` | WSL/ROCm/PyTorch GPU 可用性检查 |
| `requirements-rocm.txt` | ROCm 环境下除 PyTorch 外的 Python 依赖 |
| `docs/methods.md` | 两种方案的详细说明和实验建议 |

## 端到端提交流程

完整流程是：检查环境、训练 LoRA adapter、选择是否启用 Few-shot、用验证集选择最佳 `k`、生成 CSV、检查 CSV 后上传比赛平台。

1. 检查 WSL/ROCm 环境：

```bash
python check_rocm_env.py
```

2. 跑小样本训练冒烟：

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

3. 跑主训练，得到最佳 adapter：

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

最佳 adapter 默认保存在：

```text
output/qwen-lora-main/best_adapter
```

4. 在验证集上选择 Few-shot 的最佳 `k`。不要用 `test.json` 选 `k`：

```bash
python eval_fewshot.py --adapter-path output/qwen-lora-main/best_adapter --few-shot-k 0 --limit 200 --output-path output/fewshot_eval_k0_200.json
python eval_fewshot.py --adapter-path output/qwen-lora-main/best_adapter --few-shot-k 1 --limit 200 --output-path output/fewshot_eval_k1_200.json
python eval_fewshot.py --adapter-path output/qwen-lora-main/best_adapter --few-shot-k 3 --limit 200 --output-path output/fewshot_eval_k3_200.json
python eval_fewshot.py --adapter-path output/qwen-lora-main/best_adapter --few-shot-k 5 --limit 200 --output-path output/fewshot_eval_k5_200.json
```

查看各个 `k` 的验证准确率：

```bash
grep -H '"accuracy"' output/fewshot_eval_k*_200.json
```

如果某个 `k` 最好，再去掉 `--limit` 跑完整验证集确认：

```bash
python eval_fewshot.py \
  --adapter-path output/qwen-lora-main/best_adapter \
  --few-shot-k 3 \
  --output-path output/fewshot_eval_k3_full.json
```

5. 生成比赛可提交 CSV。若最佳方案是不启用 Few-shot：

```bash
python infer.py \
  --adapter-path output/qwen-lora-main/best_adapter \
  --input-path test.json \
  --output-path submit.csv
```

若最佳方案是 `k=3`：

```bash
python infer.py \
  --adapter-path output/qwen-lora-main/best_adapter \
  --input-path test.json \
  --output-path submit_fewshot_k3.csv \
  --few-shot-k 3 \
  --few-shot-train-path train.json
```

6. 检查 CSV 格式。比赛要求每行两列：第一列是 `test.json` 中的题目 `id`，第二列是预测结果 `ret`。提交文件不要写表头：

```bash
head -5 submit_fewshot_k3.csv
wc -l submit_fewshot_k3.csv
```

`test.json` 有 8000 条数据，所以 CSV 应为 8000 行，开头类似：

```csv
0,xxx
1,xxx
```

确认无误后，将 `submit.csv` 或 `submit_fewshot_k3.csv` 上传到比赛平台。

## WSL + ROCm 环境

目标环境：Windows + WSL2 + Ubuntu 24.04 + AMD Radeon RX 9070 系列 + ROCm 7.2。

1. 安装兼容的 Windows Adrenalin WSL2 驱动，并重启 Windows。

2. 在 WSL Ubuntu 24.04 中安装 ROCm：

```bash
sudo apt update
wget https://repo.radeon.com/amdgpu-install/7.2/ubuntu/noble/amdgpu-install_7.2.70200-1_all.deb
sudo apt install ./amdgpu-install_7.2.70200-1_all.deb
amdgpu-install -y --usecase=wsl,rocm --no-dkms
rocminfo
```

Ubuntu 22.04 请使用 AMD 官方文档中的 `jammy` 包。

3. 创建 Python 环境并安装 PyTorch ROCm wheel。下面是 Ubuntu 24.04 / Python 3.12 的 ROCm 7.2 示例；其他 Python/Ubuntu 版本请以 AMD 官方 PyTorch ROCm 页面为准。

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel
pip install numpy==1.26.4

wget https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/torch-2.9.1%2Brocm7.2.0.lw.git7e1940d4-cp312-cp312-linux_x86_64.whl
wget https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/torchvision-0.24.0%2Brocm7.2.0.gitb919bd0c-cp312-cp312-linux_x86_64.whl
wget https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/torchaudio-2.9.0%2Brocm7.2.0.gite3c6ee2b-cp312-cp312-linux_x86_64.whl
wget https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2/triton-3.5.1%2Brocm7.2.0.gita272dfa8-cp312-cp312-linux_x86_64.whl
pip install torch-2.9.1+rocm7.2.0.lw.git7e1940d4-cp312-cp312-linux_x86_64.whl torchvision-0.24.0+rocm7.2.0.gitb919bd0c-cp312-cp312-linux_x86_64.whl torchaudio-2.9.0+rocm7.2.0.gite3c6ee2b-cp312-cp312-linux_x86_64.whl triton-3.5.1+rocm7.2.0.gita272dfa8-cp312-cp312-linux_x86_64.whl

location=$(pip show torch | grep Location | awk -F ": " '{print $2}')
rm "${location}"/torch/lib/libhsa-runtime64.so*
pip install -r requirements-rocm.txt
```

4. 验证 GPU 可用：

```bash
python check_rocm_env.py
```

期望看到 `cuda_available: True` 和 RX 9070 系列设备名。PyTorch ROCm 仍通过 `torch.cuda` 接口暴露 AMD GPU。

参考：

- [ROCm WSL compatibility](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityrad/wsl/wsl_compatibility.html)
- [Install Radeon software for WSL](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/install-radeon.html)
- [Install PyTorch for ROCm on WSL](https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/wsl/install-pytorch.html)

## 方案一：LoRA/PEFT 微调

先跑小样本冒烟：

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

训练脚本会固定 seed 从 `train.json` 切出验证集，按验证 exact match 记录 `eval_metrics.jsonl`，并保存最佳 adapter：

```text
output/qwen-lora-main/best_adapter
```

## 方案二：检索增强 Few-shot

先在训练集固定切分上评估不同示例数：

```bash
python eval_fewshot.py --adapter-path output/qwen-lora-main/best_adapter --few-shot-k 0 --limit 200 --output-path output/fewshot_eval_k0.json
python eval_fewshot.py --adapter-path output/qwen-lora-main/best_adapter --few-shot-k 3 --limit 200 --output-path output/fewshot_eval_k3.json
```

选择验证集最优的 `k` 后生成测试集提交：

```bash
python infer.py \
  --adapter-path output/qwen-lora-main/best_adapter \
  --input-path test.json \
  --output-path submit_fewshot_k3.csv \
  --few-shot-k 3 \
  --few-shot-train-path train.json \
  --few-shot-max-question-chars 120
```

如果不使用 Few-shot，保持 `--few-shot-k 0` 或省略该参数即可：

```bash
python infer.py \
  --adapter-path output/qwen-lora-main/best_adapter \
  --input-path test.json \
  --output-path submit.csv
```

输出 CSV 不包含表头，每行格式为 `id,ret`，答案会统一后处理为整数、小数、分数、带分数或百分数格式。

## Git 工作流

建议每完成一个可验证改动就提交一次：

```bash
git status --short
python -m py_compile qwen_ft.py infer.py eval_fewshot.py answer_utils.py retrieval_fewshot.py check_rocm_env.py
git add <changed-files>
git commit -m "简短说明"
```

不要提交 `Qwen/`、`output/`、`swanlog/`、`.venv/`、adapter 权重或 `submit*.csv`。
