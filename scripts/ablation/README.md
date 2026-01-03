# 消融实验设计与执行指南 (Ablation Study)

本文件详细记录了 `MSTFN` (Multi-Scale Temporal Fusion Network) 的消融实验设计思路、模型变体实现方式以及实验执行步骤。

---

## 1. 实验目的

消融实验的核心目的是**验证 MSTFN 模型中各个关键组件的有效性**。具体来说，我们希望回答以下问题：
1.  **Local-Global 架构的必要性**：局部卷积流和全局统计流是否缺一不可？
2.  **动态门控 (Dynamic Gating) 的作用**：自适应融合是否优于简单的加法融合？
3.  **变量独立头 (Variable-Specific Head) 的贡献**：为每个变量定制输出路径是否比共享头更好？

---

## 2. 变体模型设计

为了回答上述问题，我们设计了以下四个变体模型。所有变体均基于 `MSTFN_LGD_VarHead` (完整版) 进行修改。

### 2.1 变体 A: `MSTFN_Ablation_NoGlobal`
-   **设计思路**: 验证全局流的重要性。
-   **实现方式**:
    -   移除 `UnifiedLGMixer` 中的全局分支（即 `global_proj` 和统计量计算）。
    -   移除门控机制。
    -   前向传播时，直接使用局部分支的输出进行残差连接：`x = norm(x + local_out)`。
-   **预期结果**: 性能应显著下降，特别是在长预测窗口下（丢失了全局趋势信息）。

### 2.2 变体 B: `MSTFN_Ablation_NoLocal`
-   **设计思路**: 验证局部流的重要性。
-   **实现方式**:
    -   移除 `UnifiedLGMixer` 中的局部分支（即 `local_conv` 和 `local_proj`）。
    -   移除门控机制。
    -   前向传播时，直接使用全局分支的输出进行残差连接：`x = norm(x + global_out)`。
-   **预期结果**: 性能应下降，特别是在短期预测或波动剧烈的序列上（丢失了局部细节）。

### 2.3 变体 C: `MSTFN_Ablation_NoGate`
-   **设计思路**: 验证动态门控机制的有效性。
-   **实现方式**:
    -   保留局部和全局分支。
    -   移除 `gate` 网络。
    -   融合方式改为简单相加：`fused = local_out + global_out`。
-   **预期结果**: 性能略有下降，因为模型失去了根据输入动态调整局部/全局权重的能力。

### 2.4 变体 D: `MSTFN_Ablation_CommonHead`
-   **设计思路**: 验证变量独立输出头（Flatten Head）的优势。
-   **实现方式**:
    -   将 `FlattenHead` (针对每个变量展平) 替换为通用的 `GAP + Linear` 头。
    -   具体做法：先对 Patch 维度进行全局平均池化 (`mean(dim=1)`)，然后通过一个共享的线性层投影到预测长度。
-   **预期结果**: 性能下降，因为丢失了不同变量间的异质性建模能力。

---

## 3. 实验脚本与参数

所有消融实验统一在 **ETTh1** 数据集上进行，覆盖 96, 192, 336, 720 四个预测长度。

### 3.1 脚本位置
-   脚本路径: `scripts/ablation/run_ablation_ETTh1.sh`
-   该脚本会自动按顺序运行上述 4 个变体模型。

### 3.2 超参数设置
为了保证公平性，消融实验使用了在 MSTFN 主模型上搜索得到的最优超参数：

| Pred Len | d_model | layers | patch_len | dropout | batch_size |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **96** | 512 | 2 | 32 | 0.1 | 4 |
| **192** | 256 | 2 | 24 | 0.1 | 4 |
| **336** | 512 | 4 | 24 | 0.15 | 4 |
| **720** | 256 | 4 | 32 | 0.1 | 4 |

---

## 4. 运行方式

在项目根目录下执行：

```bash
# 后台运行并记录日志
sh scripts/ablation/run_ablation_ETTh1.sh > logs/ablation_run.log 2>&1 &
```

实验结果将自动保存在 `logs/ablation/` 下的对应子目录中：
-   `logs/ablation/MSTFN_Ablation_NoGlobal/`
-   `logs/ablation/MSTFN_Ablation_NoLocal/`
-   `logs/ablation/MSTFN_Ablation_NoGate/`
-   `logs/ablation/MSTFN_Ablation_CommonHead/`

每个目录下会有 `pred96.log`, `pred192.log` 等文件，记录了详细的训练过程和测试指标（MSE/MAE）。
