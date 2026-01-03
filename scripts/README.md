# Scripts 目录说明

本目录包含TSLib支持的所有时间序列分析任务的训练脚本。

## 任务类型概览

| 任务 | 目录 | 说明 |
|------|------|------|
| 长期预测 | `long_term_forecast/` | 预测较长时间范围的未来值 |
| 短期预测 | `short_term_forecast/` | 预测较短时间范围的未来值 |
| 外生变量预测 | `exogenous_forecast/` | 利用外部变量辅助预测 |
| 缺失值填补 | `imputation/` | 填补时间序列中的缺失值 |
| 异常检测 | `anomaly_detection/` | 检测时间序列中的异常点 |
| 分类 | `classification/` | 对时间序列进行分类 |

---

## 1. 长期预测 (Long-term Forecast)

**目录**: `long_term_forecast/`

**任务描述**: 给定历史时间序列，预测较长时间范围（如96、192、336、720步）的未来值。

**典型应用**:
- 电力负荷预测
- 天气预报
- 交通流量预测
- 金融市场趋势预测

**数据集**:
| 数据集 | 目录 | 说明 |
|--------|------|------|
| ETT | `ETT_script/` | 电力变压器温度数据 (ETTh1, ETTh2, ETTm1, ETTm2) |
| Weather | `Weather_script/` | 气象数据 (21个变量) |
| ECL | `ECL_script/` | 电力消耗数据 (321个客户) |
| Traffic | `Traffic_script/` | 交通流量数据 (862个传感器) |
| Exchange | `Exchange_script/` | 汇率数据 (8种货币) |
| ILI | `ILI_script/` | 流感样病例数据 |

**评估指标**: MSE (均方误差), MAE (平均绝对误差)

**运行示例**:
```bash
bash scripts/long_term_forecast/ETT_script/TimeXer_ETTh1.sh
```

---

## 2. 短期预测 (Short-term Forecast)

**目录**: `short_term_forecast/`

**任务描述**: 预测较短时间范围的未来值，主要使用M4竞赛数据集。

**典型应用**:
- 销售预测
- 库存管理
- 短期需求预测

**数据集**:
- M4: 包含100,000个时间序列，涵盖年度、季度、月度、周度、日度、小时级数据

**评估指标**: SMAPE (对称平均绝对百分比误差), MASE, OWA

**运行示例**:
```bash
bash scripts/short_term_forecast/TimesNet_M4.sh
```

---

## 3. 外生变量预测 (Exogenous Forecast)

**目录**: `exogenous_forecast/`

**任务描述**: 利用外部变量（外生变量）来辅助目标变量的预测。与普通预测不同，这里明确区分内生变量和外生变量。

**典型应用**:
- 利用天气数据预测电力需求
- 利用经济指标预测销售额
- 利用节假日信息预测客流量

**数据集**: ETT, Weather, ECL, Traffic, EPF (电价预测)

**特点**: 
- 使用TimeXer等支持外生变量的模型
- 外生变量提供额外的上下文信息

**运行示例**:
```bash
bash scripts/exogenous_forecast/ETTh1/TimeXer.sh
```


---

## 4. 缺失值填补 (Imputation)

**目录**: `imputation/`

**任务描述**: 填补时间序列中的缺失值。模型需要根据已知的观测值，推断缺失位置的值。

**典型应用**:
- 传感器数据修复
- 医疗记录补全
- 金融数据清洗

**数据集**: ETT, Weather, ECL

**评估指标**: MSE, MAE

**关键参数**:
- `mask_rate`: 缺失率，如0.125, 0.25, 0.375, 0.5

**运行示例**:
```bash
bash scripts/imputation/ETT_script/TimesNet_ETTh1.sh
```

---

## 5. 异常检测 (Anomaly Detection)

**目录**: `anomaly_detection/`

**任务描述**: 检测时间序列中的异常点或异常模式。通常采用重构误差的方式，重构误差大的点被判定为异常。

**典型应用**:
- 设备故障检测
- 网络入侵检测
- 金融欺诈检测
- 工业过程监控

**数据集**:
| 数据集 | 目录 | 说明 |
|--------|------|------|
| MSL | `MSL/` | 火星科学实验室数据 |
| SMAP | `SMAP/` | 土壤湿度主动被动卫星数据 |
| SMD | `SMD/` | 服务器机器数据 |
| PSM | `PSM/` | 池化服务器指标 |
| SWAT | `SWAT/` | 安全水处理数据 |

**评估指标**: Precision, Recall, F1-Score

**关键参数**:
- `anomaly_ratio`: 先验异常比例

**运行示例**:
```bash
bash scripts/anomaly_detection/PSM/TimesNet.sh
```

---

## 6. 分类 (Classification)

**目录**: `classification/`

**任务描述**: 对整个时间序列进行分类，判断其属于哪个类别。

**典型应用**:
- 心电图分类
- 手势识别
- 活动识别
- 设备状态分类

**数据集**: UEA时间序列分类档案 (30个数据集)

**评估指标**: Accuracy (准确率)

**运行示例**:
```bash
bash scripts/classification/TimesNet.sh
```

---

## 目录结构

```
scripts/
├── long_term_forecast/          # 长期预测
│   ├── ETT_script/              # ETT数据集脚本
│   ├── Weather_script/          # Weather数据集脚本
│   ├── ECL_script/              # ECL数据集脚本
│   ├── Traffic_script/          # Traffic数据集脚本
│   ├── Exchange_script/         # Exchange数据集脚本
│   └── ILI_script/              # ILI数据集脚本
│
├── short_term_forecast/         # 短期预测 (M4数据集)
│   └── {Model}_M4.sh
│
├── exogenous_forecast/          # 外生变量预测
│   ├── ETTh1/
│   ├── Weather/
│   └── ...
│
├── imputation/                  # 缺失值填补
│   ├── ETT_script/
│   ├── Weather_script/
│   └── ECL_script/
│
├── anomaly_detection/           # 异常检测
│   ├── MSL/
│   ├── SMAP/
│   ├── SMD/
│   ├── PSM/
│   └── SWAT/
│
└── classification/              # 分类
    └── {Model}.sh
```

---

## 脚本命名规范

- `{Model}_{Dataset}.sh`: 特定模型在特定数据集上的脚本
- 例如: `TimeXer_ETTh1.sh`, `TimesNet_Weather.sh`

## 通用参数说明

| 参数 | 说明 |
|------|------|
| `--task_name` | 任务类型 |
| `--model` | 模型名称 |
| `--data` | 数据集名称 |
| `--seq_len` | 输入序列长度 |
| `--pred_len` | 预测长度 |
| `--d_model` | 模型维度 |
| `--e_layers` | 编码器层数 |
| `--batch_size` | 批次大小 |
