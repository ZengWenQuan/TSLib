# Multi-Scale Temporal Fusion Network (MSTFN)

## 🎯 模型概述

MSTFN (Multi-Scale Temporal Fusion Network) 是一个基于多尺度时间融合的时间序列预测模型，借鉴了SRS的双视图思想，并在多尺度处理和动态选择方面进行了重大创新。

## 🧠 核心思想

### 三重视图设计

**1. 原始时序视图 (Original Temporal View)**
- 按固定stride提取补丁，保持时间顺序
- 捕获标准的时间依赖关系
- 作为其他视图的基准参考

**2. 多尺度重构视图 (Multi-Scale Reconstruction View)**
- **短尺度**: 小补丁(`patch_len//2`)，捕获高频细节
- **长尺度**: 大补丁(`patch_len*2`)，捕获低频趋势  
- **中尺度**: 标准补丁(`patch_len`)，捕获中频模式
- 三个尺度并行处理，全面覆盖时间频谱

**3. 动态选择视图 (Dynamic Selection View)**
- 基于注意力权重动态选择重要时间片段
- 不固定补丁边界，自适应分割序列
- 智能识别关键时间模式

### 🔀 分层交叉注意力融合

```
Level 1: 原始视图 ↔ 短尺度视图  (细节增强)
Level 2: 原始视图 ↔ 长尺度视图  (趋势引导) 
Level 3: 原始视图 ↔ 动态选择视图 (关键模式)
Level 4: 三个增强视图的自注意力融合
```

## 🏗️ 模型架构

### 主要组件

1. **MultiScalePatchExtractor**: 多尺度补丁提取器
2. **DynamicSelector**: 动态选择器
3. **HierarchicalCrossAttention**: 分层交叉注意力
4. **ScaleAdaptiveFusion**: 尺度自适应融合器
5. **TemporalPredictor**: 时间预测头

### 数据流

```
输入序列 → 三重视图提取 → 分层交叉注意力 → 尺度自适应融合 → 预测输出
```

## 🎯 关键创新

### 1. 多尺度并行处理
- 同时处理短、中、长三个时间尺度
- 全面捕获不同频率的时间模式
- 避免单一尺度的局限性

### 2. 动态边界分割
- 突破固定补丁的限制
- 基于内容自适应确定分割点
- 更灵活的模式识别

### 3. 分层注意力融合
- 渐进式特征增强
- 多层次的信息交互
- 更强的表示学习能力

### 4. 尺度自适应权重
- 根据预测任务自动调整尺度重要性
- 长期预测偏重趋势，短期预测偏重细节
- 提高模型泛化能力

## 📊 模型优势

| 特性 | SRS | MSTFN | 改进 |
|------|-----|-------|------|
| 视图数量 | 2个 | 3个 | +50% |
| 尺度处理 | 单一尺度 | 多尺度并行 | 全频谱覆盖 |
| 选择机制 | 固定选择 | 动态自适应 | 更智能 |
| 融合方式 | 简单加权 | 分层交叉注意力 | 更强表达力 |
| 边界处理 | 固定补丁 | 动态分割 | 更灵活 |

## 🔧 超参数配置

### 核心参数
- `patch_len`: 基础补丁长度 (默认: 16)
- `stride`: 补丁步长 (默认: 8)
- `d_model`: 模型维度 (默认: 128)
- `n_heads`: 注意力头数 (默认: 8)
- `scale_factors`: 多尺度因子 [0.5, 1.0, 2.0]

### 模型特定参数
- `dynamic_segments`: 动态分割数量 (默认: 12)
- `fusion_layers`: 融合层数 (默认: 3)
- `scale_dropout`: 尺度dropout率 (默认: 0.1)
- `adaptive_weight`: 自适应权重学习率 (默认: 0.01)

## 🚀 使用方法

### 快速开始
```bash
# 基础训练
bash ./scripts/long_term_forecast/ETT_script/MSTFN_ETTh1.sh

# 超参数搜索
bash ./scripts/long_term_forecast/ETT_script/MSTFN_hyperparam_search.sh

# 模型测试
python test_mstfn.py
```

### 自定义配置
```bash
python -u run.py \
  --model MSTFN \
  --patch_len 16 \
  --stride 8 \
  --d_model 128 \
  --dynamic_segments 12 \
  --scale_dropout 0.1
```

## 📈 预期性能

基于设计理念，MSTFN预期在以下方面表现优异：

- **长期预测**: 多尺度信息提供更好的趋势捕获
- **短期预测**: 细节视图增强局部模式识别  
- **多变量预测**: 动态选择适应不同变量特性
- **噪声鲁棒性**: 多视图融合提高抗噪能力

## 🔬 实验建议

### 消融实验
1. 单尺度 vs 多尺度效果对比
2. 固定分割 vs 动态分割对比
3. 不同融合策略效果对比
4. 尺度权重自适应效果验证

### 对比实验
- 与SRS模型的直接对比
- 与主流Transformer模型对比
- 与其他多尺度模型对比

## 📝 引用

如果使用MSTFN模型，请引用：
```bibtex
@article{mstfn2024,
  title={Multi-Scale Temporal Fusion Network for Time Series Forecasting},
  author={Your Name},
  journal={arXiv preprint},
  year={2024}
}
```

## 🤝 贡献

欢迎提交Issue和Pull Request来改进MSTFN模型！

---

*MSTFN: 让时间序列预测更智能、更全面、更准确*
