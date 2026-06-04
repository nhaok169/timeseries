# Leader Guide（队友快速接手版）

## 1. 这项目在做什么（30 秒理解）

- 任务：给定 **96 步历史** 的多变量序列 `hist`（形状 `[N, 96, 100]`），预测未来 `L∈{96,192,336,720}` 步（输出形状 `[N, L, 100]`），评分是四个 L 的 **平均 MSE**。
- 方法：对每个 `L` **分别训练**一个（或多个）模型；推理时按验证集 MSE 排名，取每个 L 的 **Top-K checkpoint** 做加权平均（权重 ∝ `1/val_mse`）。
- 产物：`checkpoints/*.pt`（模型权重）+ `checkpoints/train_summary.json`（每个模型每个 L 的验证 MSE 汇总）+ `pred_{L}.npy`（最终提交/验收输出）。

入口脚本：
- 训练入口：[train.py](file:///c:/Users/25019/Desktop/timeseries/src/train.py)
- 推理入口：[predict.py](file:///c:/Users/25019/Desktop/timeseries/src/predict.py)
- 验证集集成评估：[eval_ensemble.py](file:///c:/Users/25019/Desktop/timeseries/src/eval_ensemble.py)
- 输出格式自检：[verify_pred.py](file:///c:/Users/25019/Desktop/timeseries/src/verify_pred.py)

## 2. 目录结构（对照你在 tree 里看到的）

- `src/`：核心代码
  - [dataset.py](file:///c:/Users/25019/Desktop/timeseries/src/dataset.py)：把 `train/train.csv` 这条长序列切成滑窗样本（`x=[96,100]`，`y=[L,100]`）
  - [models.py](file:///c:/Users/25019/Desktop/timeseries/src/models.py)：模型实现（PatchTST / DLinear / iTransformer）+ RevIN
  - [train.py](file:///c:/Users/25019/Desktop/timeseries/src/train.py)：训练所有 `(model, L)` 并保存最佳 checkpoint + `train_summary.json`
  - [predict.py](file:///c:/Users/25019/Desktop/timeseries/src/predict.py)：加载 `hist_96.npy`，按 `train_summary.json` 选择 Top-K，输出 `pred_{L}.npy`
  - [eval_ensemble.py](file:///c:/Users/25019/Desktop/timeseries/src/eval_ensemble.py)：用同样的 val split 复算各模型 MSE，并给出加权集成 MSE
  - [explore.py](file:///c:/Users/25019/Desktop/timeseries/src/explore.py)：数据探索（基线、方差分布、自相关、FFT 周期）
  - [verify_pred.py](file:///c:/Users/25019/Desktop/timeseries/src/verify_pred.py)：检查输出文件是否存在、shape 是否正确
- `checkpoints/`：训练结果
  - `*_L{96|192|336|720}.pt`：每个模型每个 horizon 的最佳权重
  - `train_summary.json`：列表，每行一个 checkpoint 的 `best_val_mse` 与路径
- `logs/`：训练与集成评估日志（给人读，不被代码硬依赖）
- `test_demo/`：验收演示用输入与 notebook
  - `hist_96.npy`：演示输入（现场会换成 `250×96×100`）
  - `eval.ipynb`：演示/对齐输出格式的 notebook
- `README.md / RESULTS.md / design_report.md`：说明与实验记录（帮助你理解“为什么这么做”）

## 3. 一条“训练 → 推理”的数据流（建议按这个顺序读代码）

### 3.1 Dataset：把 20000×100 的 CSV 切成 (x,y)

核心在 [TimeSeriesWindowDataset](file:///c:/Users/25019/Desktop/timeseries/src/dataset.py#L11-L43)：
- 原始训练数据：二维数组 `data`，形状 `[T, C]`，这里 `T≈20000, C=100`
- 输入窗口：`x = data[s : s+seq_len]` → `[96,100]`
- 目标窗口：`y = data[s+seq_len : s+seq_len+pred_len]` → `[L,100]`
- stride：训练可设置 `stride>1` 降低样本数（当前默认 `train_stride=1`）

切分在 [make_splits](file:///c:/Users/25019/Desktop/timeseries/src/dataset.py#L51-L72)：
- 按时间顺序 90% 训练 / 10% 验证（默认 `val_ratio=0.1`）
- 验证集起点会向前“回退” `seq_len`，确保验证第一段也有完整 96 步历史（见 `val_start = train_end - seq_len`）

### 3.2 Model：统一输入输出约定（非常关键）

整个项目模型统一约定：
- 输入 `x`：`[B, T, C]` = `[batch, 96, 100]`
- 输出 `pred`：`[B, L, C]`

模型定义在 [models.py](file:///c:/Users/25019/Desktop/timeseries/src/models.py)：
- [RevIN](file:///c:/Users/25019/Desktop/timeseries/src/models.py#L13-L43)：对每个样本、每个通道按时间维做标准化（缓解分布漂移），预测后再反归一化
- [PatchTST](file:///c:/Users/25019/Desktop/timeseries/src/models.py#L49-L122)：把时间切成 patch，再做 Transformer 编码（通道独立）
- [DLinear](file:///c:/Users/25019/Desktop/timeseries/src/models.py#L156-L183)：移动平均分解（季节/趋势）+ 线性投影（稳健 baseline）
- [iTransformer](file:///c:/Users/25019/Desktop/timeseries/src/models.py#L188-L229)：把“通道”当 token，用 Transformer 建模跨变量依赖

构造入口 [build_model](file:///c:/Users/25019/Desktop/timeseries/src/models.py#L235-L246) 决定了：
- `--models` 传进来的字符串如何映射到具体类
- PatchTST 用了一套较小的默认超参，保证训练速度

### 3.3 Train：每个 (model, L) 保存最优 checkpoint

训练主循环在 [train_one](file:///c:/Users/25019/Desktop/timeseries/src/train.py#L43-L131)：
- 读取 `train/train.csv` → `data=[T,100]`
- 切窗 → `DataLoader` 输出 batch 的 `x=[B,96,100]`、`y=[B,L,100]`
- 前向：`pred = model(x)`
- 损失：MSE（见 [evaluate](file:///c:/Users/25019/Desktop/timeseries/src/train.py#L28-L40)）
- 早停：连续 `patience` 次验证不提升就停
- 保存：只保存验证集最优那一版到 `checkpoints/{model}_L{L}.pt`

训练完会把所有结果写到：
- [train_summary.json](file:///c:/Users/25019/Desktop/timeseries/src/train.py#L167-L172)（路径固定：`checkpoints/train_summary.json`）

### 3.4 Predict：按 val_mse 选 Top-K，并做加权平均

推理逻辑在 [predict.py](file:///c:/Users/25019/Desktop/timeseries/src/predict.py)：
- 读 `hist_96.npy`（默认 `test_demo/hist_96.npy`）
- 读 `train_summary.json`，按 `pred_len` 分组并按 `best_val_mse` 排序（见 [by_L 构建](file:///c:/Users/25019/Desktop/timeseries/src/predict.py#L60-L67)）
- 对每个 L：
  - 取 `top = rows[:ensemble_topk]`（见 [Top-K 选择](file:///c:/Users/25019/Desktop/timeseries/src/predict.py#L71-L76)）
  - 对每个 checkpoint：加载模型、批量预测、收集 `preds`
  - 权重：`w_i ∝ 1 / best_val_mse_i`（见 [weights](file:///c:/Users/25019/Desktop/timeseries/src/predict.py#L87-L93)）
  - 得到 `pred_{L}.npy`

## 4. 我应该怎么“深入理解项目干了什么”

推荐你按下面 4 个问题驱动阅读（每个问题都有明确落点）：

### Q1：训练样本到底长什么样？val 是怎么切出来的？

- 看 [TimeSeriesWindowDataset.__getitem__](file:///c:/Users/25019/Desktop/timeseries/src/dataset.py#L39-L43) 的两行切片。
- 看 [make_splits](file:///c:/Users/25019/Desktop/timeseries/src/dataset.py#L58-L71) 的 `train_end/val_start`：这决定了 val 的“时间段”。
- 你想更直观：运行 `python src/explore.py` 看数据统计和基线 MSE（脚本已给出 24 步周期等结论）。

### Q2：模型输入输出对齐了吗？为什么加 RevIN 有用？

- 先确认模型 forward 的 shape 流程：
  - PatchTST 的通道独立 reshape（[PatchTST.forward](file:///c:/Users/25019/Desktop/timeseries/src/models.py#L94-L121)）
  - iTransformer 的通道作 token（[iTransformer.forward](file:///c:/Users/25019/Desktop/timeseries/src/models.py#L219-L229)）
  - DLinear 的分解+线性（[DLinear.forward](file:///c:/Users/25019/Desktop/timeseries/src/models.py#L172-L182)）
- RevIN 的核心就是“每个样本用自己的 mean/std”，减少非平稳导致的尺度偏移（[RevIN.norm/denorm](file:///c:/Users/25019/Desktop/timeseries/src/models.py#L30-L43)）。

### Q3：0.004 这个 MSE 是怎么来的？为什么能这么低？

- 训练过程里输出的是验证集 MSE（[evaluate](file:///c:/Users/25019/Desktop/timeseries/src/train.py#L28-L40)），它是全验证窗口、全通道、全时间步的均方误差。
- `RESULTS.md` 里记录了单模型与集成结果，解释了为什么 iTransformer 单模型已经到 ~0.004，集成进一步稳定提升。
- 从代码角度，低 MSE 主要来自：
  - 输出空间本身在 `[0,1]`（归一化数据 + 推理 clip 可进一步贴合分布）
  - 强 baseline（DLinear）+ 强表征模型（Transformer 系）+ RevIN
  - 每个 horizon 独立训练，使得模型对各尺度更“专用”

### Q4：推理时到底用的是哪些 checkpoint？权重是多少？

- `predict.py` 每个 L 都会打印：
  - 选了哪些模型、它们的 `val_mse`、参数量、预测 shape
  - 最终保存时会打印 `weights=[...]`（见 [保存输出](file:///c:/Users/25019/Desktop/timeseries/src/predict.py#L95-L100)）
- 想复核“集成在 val 上到底多少”：跑 `python src/eval_ensemble.py --clip01`，它会重新在 val 上算每个 checkpoint 的 mse 并打印 ensemble mse（[eval_ensemble.py](file:///c:/Users/25019/Desktop/timeseries/src/eval_ensemble.py#L68-L99)）。

## 5. 常用命令（你接手后最常跑的 4 条）

```bash
# 1) 数据探索（快速理解数据分布/周期/基线）
python -u src/explore.py

# 2) 训练（会生成 3×4 个 ckpt + train_summary.json）
python -u src/train.py --models itransformer dlinear patchtst --horizons 96 192 336 720 --epochs 30 --patience 6 --batch_size 128 --lr 5e-4 --seed 42

# 3) 生成最终预测（现场只需要把 hist 指到新文件）
python -u src/predict.py --hist test_demo/hist_96.npy --ckpt_dir checkpoints --summary checkpoints/train_summary.json --out_dir . --ensemble_topk 3 --clip01

# 4) 检查输出文件是否齐全、shape 是否对
python -u src/verify_pred.py
```

## 6. 你要改哪里（常见改动的“最短路径”）

### 6.1 想换/加模型

- 在 [models.py:build_model](file:///c:/Users/25019/Desktop/timeseries/src/models.py#L235-L246) 加一个分支，返回一个 `nn.Module`，并保证：
  - 输入 `[B,96,100]`，输出 `[B,L,100]`
  - 在 forward 内自己处理好所有 reshape / permute
- 然后训练时 `--models 新模型名` 即可跑进全流程。

### 6.2 想调整训练策略（更快/更稳/更准）

- 训练超参入口都在 [train.py:argparse](file:///c:/Users/25019/Desktop/timeseries/src/train.py#L133-L145)：
  - `--batch_size / --epochs / --patience / --lr / --seed`
- 数据切窗/验证切分在 [dataset.py](file:///c:/Users/25019/Desktop/timeseries/src/dataset.py)：
  - 想减少训练样本：把 `train_stride` 暴露成参数（当前 `train_one(..., train_stride=1)`）
  - 想更严格的验证：改 `val_ratio` 或者实现滚动验证

### 6.3 想对齐验收输出格式

- `verify_pred.py` 只检查 shape/dtype 打印；最终以验收脚本要求为准。
- 当前 `predict.py` 保存的是 `float64`（见 [out = avg.astype(np.float64)](file:///c:/Users/25019/Desktop/timeseries/src/predict.py#L91-L97)），如果验收强制 `float32`，需要把这里改成 `np.float32` 并重新生成输出。

