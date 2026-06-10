# 多变量时间序列预测 —— 设计说明（一页）

## 1. 任务与数据

- 训练：长度 20000、特征 100 的多变量序列（CSV，已归一化到 [0, 1]）
- 推理：250 个独立的 96 步历史窗口，分别预测 96 / 192 / 336 / 720 步
- 评价：4 个长度的 MSE 平均，越低越好

数据探索结论（`src/explore.py`）：

- 各通道 lag=1 自相关 ≥ 0.84，FFT 主峰位于 **period ≈ 24**，存在明显日级周期
- 通道方差差异大（std ∈ [0.038, 0.261]），需要 RevIN 处理非平稳
- 朴素基线：复制末值 MSE ≈ 0.042，预测均值 MSE ≈ 0.023

## 2. 模型设计

基线为 **iTransformer**（通道作 token 的 Transformer + RevIN）。最终模型 **iTransformerCA** 在其上增加：

| 模块 | 作用 |
|------|------|
| **PeriodicPositionalEncoding (P=24)** | 注入 24 步周期先验，对齐数据 FFT 主峰 |
| **ChannelAttention (SE-style)** | 对 encoder 输出的 100 个通道 token 做重加权，强化跨变量依赖 |
| **L=720 长程特训** | d_model 320 / 4 层 encoder；55 epoch、patience 12、lr 3e-4；未来步加权 MSE（1.0→1.5 线性 ramp） |

输入 `[B, 96, 100]`，输出 `[B, L, 100]`，每个 L 独立训练一个 checkpoint。

## 3. 训练策略

- 数据按时间顺序 9:1 划分训练/验证；验证集前缀保留完整 96 历史
- AdamW (lr=5e-4, wd=1e-4) + CosineAnnealing，梯度裁剪 1.0
- AMP 半精度，batch=128，40 epoch，早停 patience=8
- 损失：标准 MSE（L=720 使用加权 MSE）

## 4. 推理

- 输入 `250 × 96 × 100`，对每个 L 加载对应 `itransformerca_L{L}.pt`
- 单模型推理（`ensemble_topk 1`），输出 clip 到 [0, 1]
- 保存为 `pred_{96,192,336,720}.npy`

## 5. Ablation 与最终选择

| 模型 | L=96 | L=192 | L=336 | L=720 | 平均 |
|------|------|-------|-------|-------|------|
| iTransformer | 0.00327 | 0.00382 | 0.00423 | 0.00468 | 0.00400 |
| **iTransformerCA** | **0.00325** | 0.00385 | **0.00420** | **0.00434** | **0.00391** |

iTransformerCA 在 L=720 上相对下降 7.2%，四 L 平均下降 2.2%。曾尝试 PatchTST / DLinear 三模型集成，验证集平均 0.00407，短 horizon 被弱模型拖累，故最终采用 **iTransformerCA 单模型**。

## 6. 复现命令

```bash
python -u src/train.py --models itransformerca \
  --horizons 96 192 336 720 --epochs 40 --patience 8 --batch_size 128 --lr 5e-4 --seed 42
python -u src/eval_ensemble.py --clip01
python -u src/predict.py --hist test_demo/hist_96.npy --ensemble_topk 1 --clip01 --out_dir .
```
