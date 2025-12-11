## Overview / 概览
- Classify whether a random draw comes from Uniform(0, 1) or Normal(0, 1) using small PyTorch MLPs.  
- 识别单个随机数来自均匀分布 U(0,1) 还是标准正态分布 N(0,1)。

## Environment / 环境
- Python 3.10+  
- NumPy, PyTorch（核心依赖）  
- Matplotlib（可选，用于绘制训练曲线，如果未安装会提示）

## Setup with uv / 使用 uv 进行环境配置
```bash
# Install uv if not available / 如未安装 uv：
pip install uv

# Create and activate venv / 创建并激活虚拟环境
uv venv .venv
.".venv\\Scripts\\activate"   # PowerShell on Windows

# Install project in editable mode / 可编辑方式安装依赖
uv pip install -e .

# (Optional) install matplotlib for plots / （可选）安装 matplotlib 绘图
uv pip install matplotlib
```

## Training / 训练
- Baseline 1D (defaults already set) / 基线 1D（默认参数已配置）：
  ```bash
  uv run train.py
  ```
- 2D variant / 2D 变体：
  ```bash
  uv run train.py --input-dim 2
  ```
- Outputs / 输出：
  - `model.pth` 保存的模型权重
  - `training_curves.png` 训练 loss/accuracy 曲线（需 matplotlib）

## Inference / 推理
Evaluate a saved model on fresh samples / 使用新采样数据评估模型：
```bash
uv run inference.py --model-path model.pth --input-dim 1
```
The script prints test accuracy. / 脚本会输出测试集精度。
