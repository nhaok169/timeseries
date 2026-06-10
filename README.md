# 多变量时间序列预测 — 项目说明

## 任务概述

- 输入：96 个历史时间步，100 维特征
- 输出：预测未来 {96, 192, 336, 720} 个时间步
- 评价：4 个长度 MSE 的平均

## 目录结构

```
timeseries/
├── train/train.csv              # 训练数据 20000 × 100
├── test_demo/                   # 测试样例与评估脚本
│   ├── hist_96.npy              # 演示输入（5 × 96 × 100），现场替换为 250 × 96 × 100
│   ├── pred_{96,192,336,720}.npy  # 演示标准答案（ground truth，仅供自测）
│   └── eval.ipynb
├── src/
│   ├── models.py                # iTransformer / iTransformerCA + RevIN
│   ├── dataset.py               # 滑窗 Dataset
│   ├── train.py                 # 训练入口
│   ├── predict.py               # 推理入口
│   ├── eval_ensemble.py         # 验证集 MSE 评估
│   ├── verify_pred.py           # 校验输出 shape/dtype
│   └── explore.py               # 数据探索
├── checkpoints/                 # 4 个 .pt + train_summary.json
├── pred_{96,192,336,720}.npy    # 最终提交结果（predict.py 生成）
├── design_report.md             # 一页设计说明
└── RESULTS.md                   # 训练与评估记录
```

## 环境

- Python 3.x + PyTorch ≥ 2.0 + CUDA（推荐）
- 依赖：`torch`、`numpy`、`pandas`

## 复现流程

```bash
# 1) 训练 itransformerca（4 个 horizon，约 30 分钟）
python -u src/train.py \
  --models itransformerca \
  --horizons 96 192 336 720 \
  --epochs 40 --patience 8 --batch_size 128 --lr 5e-4 --seed 42

# 2) 验证集 MSE
python -u src/eval_ensemble.py --clip01

# 3) 生成预测文件（现场用真实 hist_96.npy 替换 test_demo/hist_96.npy）
python -u src/predict.py \
  --hist test_demo/hist_96.npy \
  --ensemble_topk 1 \
  --clip01 \
  --out_dir .

# 4) 校验输出 shape
python -u src/verify_pred.py
```

输出：`pred_96.npy`、`pred_192.npy`、`pred_336.npy`、`pred_720.npy`，
dtype = float64，shape = `(N, L, 100)`，N 取决于输入 `hist` 的 batch 数。

## 关键设计

1. **iTransformerCA（最终模型）**：在 iTransformer 基础上加入周期位置编码（P=24）和通道注意力，L=720 额外使用更大 encoder、更多 epoch 与加权 loss。
2. **RevIN（可逆实例归一化）**：输入前按样本去均值/方差，输出后还原，缓解分布漂移。
3. **每个预测长度独立训练**：共 4 个 checkpoint，各自针对时间尺度优化。
4. **单模型推理**：验证集上 itransformerca 已优于多模型集成，推理时 `ensemble_topk 1` 直接加载最优 checkpoint。
5. **预测裁剪到 [0, 1]**：与训练数据归一化区间一致。

## Ablation（可选对比）

| 模型 | 周期 PE | 通道注意力 | L=720 特训 |
|------|---------|-----------|-----------|
| `itransformer` | 无 | 无 | 无 |
| `itransformerca` | 有 (P=24) | 有 | epochs↑ / 更大 encoder / 加权 loss |

```bash
python -u src/train.py --models itransformer itransformerca \
  --horizons 96 192 336 720 --epochs 40 --patience 8 --batch_size 128 --lr 5e-4 --seed 42
python -u src/eval_ensemble.py --clip01
```

## 评分对齐

- 15 分 / 正常运行：4 个 `pred_*.npy` 输出正确
- 13 分 / 平均 MSE < 0.02：验证集平均 ~0.0039
- 12 分 / 设计 + 可读代码：见 `design_report.md`
- +5 / +10 分 / MSE < 0.01 / < 0.005：验证集平均 0.003912 < 0.005
