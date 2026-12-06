# AWQ / GPTQ 量化核心笔记

## 1. GPTQ（Accurate Post-Training Quantization for GPT, Frantar et al. 2023, arXiv:2210.17323）

### 核心思想

逐层（layer-wise）误差补偿：量化一层后，把量化误差传播到该层剩余权重，最小化层输出重建误差。

**直觉理解（误差接力棒）**：逐列量化，先量化的列算误差 `err = w − wq`，再按 `H⁻¹` 的比例把这个误差「丢」给组内尚未量化的后列（`w_row[k+1:] -= err · H⁻¹[k, k+1:]`）。后面的列是拿「已被补偿过」的值去量化，所以误差从前往后接力传递，最终只剩最后一列的量化误差，总误差被抹平。`H⁻¹[k, j]` 越大 = 输入第 k 列与第 j 列越相关 = 误差搬过去越划算，故按「亲疏关系」分、不平均分。

### 核心公式

- 目标：`min_Ŵ ||W X − Ŵ X||_F²`，X 为校准集激活，W 为权重（shape `[d_row, d_col]`）。
- Hessian：`H = 2 X Xᵀ`（`d_col × d_col`，量化沿输出通道维度逐列做）。
- 贪心逐列量化 + 误差重分配：
  1. 选误差最小的列 q：`Δ = (w_q − ŵ_q)² / (H⁻¹)[q,q]`
  2. 量化该列：`ŵ_q = round(w_q / s) · s`（s 为 per-channel scale）
  3. 更新剩余列：`W ← W − ((w_q − ŵ_q) / (H⁻¹)[q,q]) · (H⁻¹)[:,q]`
- Cholesky 分解增量更新 `H⁻¹`，总复杂度 `O(d_col³)`。

### 关键参数

- `group_size`：分组量化（`-1` 整层，`128` 每 128 列一组）。
- `desc_act`（act_order）：按激活幅度排序量化顺序，减少大激活通道误差。
- `damp_percent`：H 对角线加阻尼，保证 Cholesky 数值稳定。

### 代码结构（optimum/gptq → gptqmodel）

- `GPTQQuantizer.quantize_model()`：遍历 `model.modules()`，对每个 Linear/Conv 调 `quantize_layer`。
- `quantize_layer`：收集该层校准输入 X → `H = 2 X Xᵀ + damp` → `torch.linalg.cholesky(H)` → 逐组逐列量化 + 误差更新。
- 推理：权重 pack 成 4-bit int + scale/zero，由 gptqmodel 的 CUDA kernel 解包计算。

## 2. AWQ（Activation-aware Weight Quantization, Lin et al. 2023, arXiv:2306.00978）

### 核心思想

权重并非同等重要，约 1% 的「显著通道」（对应大激活幅度的通道）影响最大。先用激活导出的 per-channel scale 缩放权重，让显著通道的量化相对误差更小。

### 核心公式

- 激活感知 scale：`s = mean(|X|)^α`（X 沿输出通道维度取均值；α 经验取 0.5，可 grid search）。
- 缩放后量化：`Ŵ = W ⊘ s` → `q = round(Ŵ / Δ)` → 反量化 `W_q = q · Δ · s`。
- 可选反向传播更新 s：`min_s ||W X − (Q(W ⊘ s) ⊙ s) X||`，梯度只作用于 s，进一步优化。

### 关键参数

- `q_group_size`：分组量化，默认 128。
- `zero_point`：对称（True）或非对称（False）量化。
- 通道 scale 折叠进量化 scale，推理无额外开销。

### 代码结构（gptqmodel 的 AWQ 实现）

- `auto_scale_block(module, inputs, q_config)`：算激活幅度的 per-channel scale，`apply_scale` 执行 `W ⊘ s` 写入 `module.weight`。
- 量化沿用 GPTQ 的 group-wise int4 pack。
- `apply_clip`（可选）：先裁剪离群权重再量化，进一步降误差。

## 3. 对比

| 维度 | GPTQ | AWQ |
| ------ | ------ | ----- |
| 误差模型 | 层输出重建（二阶 Hessian） | 通道重要性缩放（一阶激活统计） |
| 校准数据 | 需要（求 X Xᵀ） | 需要（求 \|X\| 均值） |
| 计算量 | O(d_col³)（Cholesky） | O(校准集 × 参数)，轻量 |
| 是否改权重 | 量化 + 误差重分配 | 缩放 → 量化 → 反缩放 |
| 依赖 | gptqmodel / optimum | gptqmodel |

## 4. 算法选择如何反推 kernel 设计

**实测（`quant-algo/exp1_rtn_awq_gptq.py`，W 256×512、X 64×512、group=128、int4，显著通道激活幅度 ×12）**：

| 方案 | 相对误差 |
| ------ | ------ |
| RTN | 11.54% |
| AWQ（alpha=0.25） | **8.61%** |
| GPTQ | 10.15% |

**判据一：AWQ 的 scale 折进前一层，kernel 零改动**
AWQ 的 per-channel scale `s` 沿 **K（输入通道）** 维，与 GEMM 的 K 维一致。推理时可把它折进前一个算子（LayerNorm 的 weight、residual 的缩放），或对激活 A 做一次 per-K 乘法。两种做法都**不改权重布局**，v2 的 `uint32` 连续解包、v3 的 fragment 映射全部照常工作。

**判据二：GPTQ 的 `desc_act` 会破坏连续读**
`desc_act`（act_order）按激活幅度对 K 维**重排**后再逐列量化。推理时必须对 A 做同样的 gather 才能对齐 K 顺序。后果是：

- v2 的 `float4` 连续读 A 失效，退化为 gather（每次一个元素）；
- v3 的 `mma.s4` 要求 A 的 8 个连续 nibble 打包，重排后需在加载时按 permutation 索引取，无法向量化。

**判据三：不要在小规模 GEMM 上测 desc_act 的开销**
1024³ 下 gather 基本命中 L2，开销被掩盖，容易得出「没差别」的错误结论。真实代价只在 decode 形态（M=1、K=4096、带宽受限）才显现。本地无该形态，故本阶段不做实测，留到阶段 4 有真模型时验证。

**结论一句话**：AWQ 是「算法换精度、系统零代价」，GPTQ 是「算法换精度、系统付 gather 代价」——选谁取决于你的 kernel 能否承受 A 的随机访问。

## 5. 本地代码入口（transformers 集成层）

- `quantizers/quantizer_awq.py`：`AwqQuantizer(HfQuantizer)`，`requires_calibration=True`；加载时 `replace_with_awq_linear` 把 `nn.Linear` 换成 `QuantLinear`，scale 合并进量化配置。
- `quantizers/quantizer_gptq.py`：`GptqHfQuantizer`，`requires_calibration=False`；委托 optimum 的 `GPTQQuantizer.quantize_model`。

> 注：AWQ/GPTQ 的核心量化内核在 `gptqmodel`（原 GPTQ-for-LLaMA）与 `optimum` 包内，当前 `.venv` 未安装，以上代码结构基于 transformers 集成层 + 官方实现结构整理。