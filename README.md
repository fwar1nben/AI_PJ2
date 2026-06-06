# 小学数学应用题 LoRA/PEFT 微调

本项目使用 `Qwen/Qwen2.5-0.5B-Instruct` 做 LoRA/PEFT 微调，输入小学数学应用题，输出不带单位的答案，并生成 DataFountain 可提交的 `submit.csv`。

## 规则约束

- 只允许使用 `train.json` 做训练、验证、增强和调参。
- `test.json` 只用于最终推理生成提交文件，不能用于调参或人工处理。
- 推理模型限制为 0.5B 或更小，本仓库默认使用 Qwen2.5-0.5B。
- 模型权重、checkpoint、SwanLab 日志和 `submit.csv` 不提交进 git。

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

## 训练

先跑一个小样本冒烟：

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

训练脚本会固定 seed 从 `train.json` 切出验证集，按验证 exact match 记录 `eval_metrics.jsonl`，并把当前最佳 adapter 保存到：

```text
output/qwen-lora-main/best_adapter
```

如需关闭 SwanLab，追加 `--no-swanlab`。

## 推理与提交

用最佳 adapter 生成正式提交：

```bash
python infer.py \
  --adapter-path output/qwen-lora-main/best_adapter \
  --input-path test.json \
  --output-path submit.csv \
  --max-new-tokens 32
```

推理冒烟：

```bash
python infer.py \
  --adapter-path output/qwen-lora-main/best_adapter \
  --input-path test.json \
  --output-path submit_smoke.csv \
  --limit 5
```

如果验证集显示自一致性有提升，可以尝试：

```bash
python infer.py \
  --adapter-path output/qwen-lora-main/best_adapter \
  --output-path submit_sc5.csv \
  --self-consistency 5 \
  --temperature 0.7 \
  --top-p 0.9
```

输出 CSV 包含 `id,ret` 表头，答案会统一后处理为整数、小数、分数、带分数或百分数格式。

## 检索增强 Few-shot

本路线只从 `train.json` 检索相似题作为 few-shot 示例，不使用测试集答案，也不处理测试集调参。默认推理不启用检索；通过 `--few-shot-k` 显式开启。

先在训练集固定切分上评估：

```bash
python eval_fewshot.py \
  --adapter-path output/qwen-lora-main/best_adapter \
  --few-shot-k 3 \
  --limit 200 \
  --output-path output/fewshot_eval_k3.json
```

对比 `--few-shot-k 0`、`1`、`3`、`5` 的验证集 exact match，选择验证集最优的 `k` 再生成测试集提交。

正式 few-shot 提交示例：

```bash
python infer.py \
  --adapter-path output/qwen-lora-main/best_adapter \
  --input-path test.json \
  --output-path submit_fewshot_k3.csv \
  --few-shot-k 3 \
  --few-shot-train-path train.json \
  --few-shot-max-question-chars 120
```

更详细的方法说明见 [docs/retrieval_fewshot.md](docs/retrieval_fewshot.md)。

## Git 工作流

建议每完成一个可验证改动就提交一次：

```bash
git status --short
python -m py_compile qwen_ft.py infer.py answer_utils.py check_rocm_env.py
git add <changed-files>
git commit -m "简短说明"
```

不要提交 `Qwen/`、`output/`、`swanlog/`、`.venv/`、adapter 权重或 `submit*.csv`。
