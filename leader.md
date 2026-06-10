# Leader Guide（队友快速接手版）

## 1. 这项目在做什么（30 秒理解）

- 任务：给定 **96 步历史** 的多变量序列 `hist`（形状 `[N, 96, 100]`），预测未来 `L∈{96,192,336,720}` 步（输出形状 `[N, L, 100]`），评分是四个 L 的 **平均 MSE**。
- 方法：对每个 `L` **独立训练**一个 **iTransformerCA** 模型；推理时加载对应 checkpoint，单模型输出（`ensemble_topk 1`）。
- 产物：`checkpoints/itransformerca_L{L}.pt` + `checkpoints/train_summary.json` + 项目根目录 `pred_{L}.npy`（验收提交用）。

入口脚本：

- 训练：`src/train.py`
- 推理：`src/predict.py`
- 验证集评估：`src/eval_ensemble.py`
- 输出格式自检：`src/verify_pred.py`

## 2. 目录结构

- `src/`：核心代码
  - `dataset.py`：把 `train/train.csv` 切成滑窗样本（`x=[96,100]`，`y=[L,100]`）
  - `models.py`：iTransformer / iTransformerCA + RevIN（代码中仍保留 PatchTST / DLinear 供 ablation）
  - `train.py`：训练 `(model, L)` 并保存最佳 checkpoint + `train_summary.json`
  - `predict.py`：加载 `hist_96.npy`，按 `train_summary.json` 选 Top-K（当前用 1），输出 `pred_{L}.npy`
  - `eval_ensemble.py`：在 val split 上复算 MSE
  - `explore.py`：数据探索（基线、周期、方差）
- `checkpoints/`：`itransformerca_L{96,192,336,720}.pt` + `train_summary.json`
- `logs/`：训练日志
- `test_demo/`：演示输入与标准答案
  - `hist_96.npy`：演示测试**输入**（现场换为 250×96×100）
  - `pred_{L}.npy`：演示**标准答案**（ground truth，不是模型输出）
- 项目根目录 `pred_{L}.npy`：`predict.py` 生成的**模型预测**，验收提交用

## 3. 数据流

### Dataset

- 原始数据 `data[T, C]`，T≈20000，C=100
- 滑窗：`x = data[s:s+96]`，`y = data[s+96:s+96+L]`
- 按时间 90/10 切 train/val；val 起点回退 96 步保证完整历史

### Model（iTransformerCA）

- 输入 `[B, 96, 100]` → RevIN → 周期 PE (P=24) → 通道 embed → Transformer encoder → ChannelAttention → 线性投影 → RevIN 反归一化 → 输出 `[B, L, 100]`
- L=720 使用更大 encoder（d_model=320, 4 layers）和加权 loss

### Train

- 每个 `(model, L)` 保存 val MSE 最优 checkpoint
- L=720 自动触发：`epochs≥55`、`patience≥12`、`lr≤3e-4`、加权 loss

### Predict

| 路径 | 是什么 |
|------|--------|
| `test_demo/pred_{L}.npy` | 演示标准答案 |
| `./pred_{L}.npy` | 模型预测（提交用） |

推理：`ensemble_topk 1` → 直接加载 val MSE 最低的 checkpoint（当前即 itransformerca）。

## 4. MSE 怎么看

| 来源 | 含义 |
|------|------|
| `eval.ipynb` 默认 ~0.12 | 随机预测演示公式，**忽略** |
| `eval_ensemble.py` ~0.0039 | 验证集上模型真实表现 |
| 根目录 `pred_*.npy` vs `test_demo/pred_*.npy` | 演示测试集自测 MSE |

## 5. 常用命令

```bash
# 数据探索
python -u src/explore.py

# 训练（约 30 分钟）
python -u src/train.py --models itransformerca \
  --horizons 96 192 336 720 --epochs 40 --patience 8 --batch_size 128 --lr 5e-4 --seed 42

# 验证集 MSE
python -u src/eval_ensemble.py --clip01

# 生成预测
python -u src/predict.py --hist test_demo/hist_96.npy --ensemble_topk 1 --clip01 --out_dir .

# 检查输出
python -u src/verify_pred.py
```

## 6. Ablation（可选）

对比基线 iTransformer 与改进版 iTransformerCA：

```bash
python -u src/train.py --models itransformer itransformerca \
  --horizons 96 192 336 720 --epochs 40 --patience 8 --batch_size 128 --lr 5e-4 --seed 42
python -u src/eval_ensemble.py --clip01
```

重点看 L=720 和四 L 平均是否下降。详见 `RESULTS.md`。

## 7. 常见改动

- **换模型**：在 `models.py:build_model` 加分支，保证输入 `[B,96,100]`、输出 `[B,L,100]`
- **调参**：`train.py` 的 `--epochs / --patience / --lr / --batch_size`
- **输出 dtype**：`predict.py` 当前保存 float64；若验收要求 float32，改 `astype(np.float32)` 后重新推理
