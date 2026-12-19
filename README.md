![Original Work](https://img.shields.io/badge/Original-Wei%20Luo-brightgreen)
![GPG Signed](https://img.shields.io/badge/GPG-Signed-brightgreen)
![Quant](https://img.shields.io/badge/Quant-INT4%20AWQ%20%7C%20GPTQ-orange)
![License Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue)

---

<!--
@Author: Wei Luo (brookdach86-stack@users.noreply.github.com)
@GitHub: https://github.com/brookdach86-stack
@Note: All original work, for citation please include source. Learning path: CSAPP Lab -> CUDA Kernel -> Triton -> LLM Inference
-->


# quant-algo：AWQ vs GPTQ 量化对比（阶段 2）

![architecture](./figures/fig0_architecture.png)

## 是什么

阶段 2 的算法侧实验：在同一份含 outlier 的合成数据上，对比三种 INT4 量化方案的精度——RTN（直接舍入）、AWQ（激活感知缩放）、GPTQ（Hessian 误差补偿）。

数据口径：`W[256,512] ~ N(0, 0.02)`，`X[64,512] ~ N(0, 0.5)`，其中 10 个通道放大 12 倍当 outlier，`group=128`、4bit（对称 ±7）。

## 文件

- `exp1_rtn_awq_gptq.py`：三种方案实现 + AWQ alpha sweep，主实验
- `exp2_quant_impl.py`：把 AWQ/GPTQ 抽成独立函数，带 assert 达标检查
- `plot_quant.py`：绘图脚本，数据硬编码自 exp1 实测结果

## 跑

```bash
python exp1_rtn_awq_gptq.py
python exp2_quant_impl.py
```

## 结果

![quant comparison](./figures/fig1_quant_comparison.png)

AWQ alpha sweep（exp1 实测）：

| alpha | rel_err vs fp32 |
| --- | --- |
| 0.00 | 11.54% |
| 0.25 | 8.61% |
| 0.50 | 10.97% |
| 0.75 | 18.62% |
| 1.00 | 30.66% |

三种方案（AWQ 取最优 alpha=0.25）：

| scheme | rel_err vs fp32 |
| --- | --- |
| RTN | 11.54% |
| AWQ (a=0.25) | 8.61% |
| GPTQ | 10.15% |

量化后零值比例：RTN 16.11%、AWQ 17.57%、GPTQ 16.05%。

## 结论

- AWQ 最优（8.61%），比 RTN 好 2.9pp；GPTQ 次之（10.15%）。在 outlier 主导的数据下，激活感知缩放比 Hessian 补偿更对症。
- alpha 有最优值 0.25：太小（0）等于没缩放，太大（1.0）把正常通道也放大了，误差反而 30.66%。alpha 本质是「outlier 保留力度」的旋钮。
- 跟阶段 1 精度笔记对上了：outlier 是精度头号杀手，AWQ 就是直接冲 outlier 去的。

## 算法怎么反推 kernel

这段是本仓库和阶段 1/3 的接口，详见 [AWQ-GPTQ-量化笔记.md](./AWQ-GPTQ-量化笔记.md) 第 4 节。

- AWQ 的 per-channel scale 可以折进前一层权重，kernel 零改动——算法换精度，系统不付代价
- GPTQ 的 desc_act 打乱列顺序，连续读变成 gather，v2 的 float4 向量化直接退化，v3 的 mma.s4 也没法向量化——算法换精度，系统要付 gather 代价

INT4 GEMM 的 kernel 实现落在 [cuda-kernels](https://github.com/brookdach86-stack/cuda-kernels) 的矩阵乘法目录，本仓库只做算法选型，不重复实现。
