
import re

# 手动维护的创新点数据库 (基于刚刚的搜索和内部知识)
innovations = {
    # == 2024-2025 SOTA Models ==
    "wang2024timemixer": "提出多尺度混合架构 (Multiscale Mixing)，利用 PDM 和 FMM 模块分别处理微观季节性和宏观趋势，解决了复杂模式解耦的难题。",
    "luo2024moderntcn": "由 ModernTCN 提出，通过大卷积核和深度可分离卷积（DWConv）复兴了 CNN 在时序领域的地位，实现了比 Transformer 更高的效率和可比的性能。",
    "hu2025timefilter": "提出补丁级图滤波机制 (Patch-Specific Graph Filtration)，利用图结构捕捉局部特征的空间依赖性，增强了模型对局部动态的感知能力。",
    "liu2024timer": "基于生成式预训练 Transformer (GPT) 的大时序模型，通过大规模数据集预训练实现零样本预测能力，将时序任务统一为生成任务。",
    "liu2025timecma": "利用跨模态对齐 (Cross-Modality Alignment) 技术，结合 LLM 的推理能力和时序编码器的特征提取能力，解决了 LLM 嵌入与时序特征解耦的问题。",
    "goswami2024moment": "推出了首个开源时序基础模型家族 (MOMENT)，基于 T5 架构，通过掩码预训练在 13M 条时序数据上学习通用表征。",
    "gao2024units": "提出 UniTS，一个统一的任务通用模型，通过统一的提示和数据编码，可以用同一套权重解决预测、分类、异常检测等任务。",
    "liu2024autotimes": "反思 LLM 在时序中的作用，提出将时序数据视为 Prompt 进行 'In-Context Forecasting'，证明了无需微调 LLM 也能实现高效预测。",
    "xu2024fits": "提出 FITS，一种基于频域插值的超轻量级模型 (10k 参数)，通过复数线性层和低通滤波在频域操作，实现了极高的参数效率。",
    "wan2024msgnet": "提出 MSGNet (Multi-Scale Graph Neural Network)，利用多尺度图结构捕捉复杂的跨变量依赖关系，适用于高维多变量预测。",

    # == Transformers & Variants ==
    "vaswani2017attention": "开创性地提出了 Transformer 架构和自注意力机制，彻底改变了序列建模范式，解决了 RNN 无法并行训练的问题。",
    "zhou2021informer": "针对 Transformer 的 O(L^2) 复杂度，提出了 ProbSparse Attention (概率稀疏注意力)，将复杂度降低到 O(L log L)，适用于长序列预测。",
    "wu2021autoformer": "引入了对于时序分解的深度整合，提出了 Auto-Correlation (自相关) 机制代替传统注意力，实现了序列级的连接。",
    "zhou2022fedformer": "结合频域分析，提出了 Frequency Enhanced Block 和 Fourier/Wavelet 变换，利用频域稀疏性进一步提升长序列预测效果。",
    "nie2022patchtst": "提出了 Patching (分块) 策略和 Channel Independence (通道独立) 设计，显著降低了计算量并提升了对局部语义的捕捉能力。",
    "liu2024itransformer": "提出了 iTransformer (倒置 Transformer)，对变量维度进行注意力计算而非时间维度，有效捕捉了多变量间的相关性。",
    "zhang2023crossformer": "通过 Two-stage Attention (TSA) 机制，同时捕捉时间和维度间的依赖关系，尤其适用于多变量强相关场景。",
    "wu2023timesnet": "将一维时序转换为二维张量，利用 2D 卷积 (Inception block) 捕捉多周期性，实现了通用的时序分析骨干网络。",
    "wang2023timexer": "针对带有外生变量的预测任务，提出了能够有效利用外部协变量的 Transformer 架构。",
    
    # == Lightweight / MLP / CNN ==
    "zeng2023dlinear": "通过极简的线性模型 (Linear) 击败了复杂的 Transformer，强调了 Trend-Seasonal 分解和防止过拟合的重要性。",
    "liu2022scinet": "提出了 SCINet，基于二叉树结构的下采样-交互卷积网络，通过多分辨率分析提升预测精度。",
    "tolstikhin2021mlp": "提出了 MLP-Mixer，证明了全 MLP 架构在视觉领域的有效性，为时序领域的 Mixer 类模型提供了灵感。",

    # == Astro / Domain Applications ==
    "li2024lrpayne": "LRPayne: 针对 LAMOST 低分辨率光谱，利用深度学习实现精确的恒星标签 (Stellar Labels) 估计，解决了传统方法效率低的问题。",
    "wang2025specte": "SpecTE: 基于去噪预训练 (Denoising Pretraining) 的光谱参数估计模型，提升了在低信噪比光谱数据上的鲁棒性。",
    "li2023stargru": "StarGRU: 利用 GRU (门控循环单元) 处理光谱序列，有效提取了恒星大气参数和元素丰度。",
    "wang2025jointpgm": "JointPGM (Robust Multivariate...): 提出联合建模方法，解决时序预测中的序列间和序列内分布漂移问题。",
    "wang2023cnn": "利用卷积神经网络 (CNN) 处理低分辨率光谱，专门用于识别极贫金属星 (Very Metal-Poor Stars)。",
    "ren2023catalog": "发布了基于 LAMOST DR8 的碳增强贫金属星 (CEMP) 目录，为银河系考古提供了重要数据基础。",
    "fabbro2018starnet": "StarNet: 早期利用深度卷积网络分析恒星光谱的先驱工作之一。",
    "zhang2019label": "利用深度学习从 LAMOST 光谱中推导恒星有效温度、质量和年龄。",
    
    # == Foundations ==
    "he2016deep": "ResNet: 提出了残差连接 (Residual Connection)，解决了深层网络梯度消失问题，是现代深度学习的基石。",
    "ba2016layer": "Layer Normalization: 提出了层归一化，这对 Transformer 等序列模型的训练稳定性至关重要。",
    "loshchilov2017decoupled": "AdamW: 提出了权重衰减解耦的 Adam 优化器，是目前训练 Transformer 的标准优化器。",
    "srivastava2014dropout": "Dropout: 防止神经网络过拟合的经典正则化技术。",
    "howard2017mobilenets": "MobileNets: 提出了深度可分离卷积 (Depthwise Separable Conv)，在保持性能的同时极大降低了计算量 (ChronoMixer 的灵感来源之一)。",
    
    # == Others ==
    "kim2022revin": "RevIN (Reversible Instance Normalization): 解决了时序预测中的分布偏移 (Distribution Shift) 问题，是目前几乎所有 SOTA 模型的标配。",
    "hannun2019cardiologist": "展示了深度学习在单导联 ECG 心律失常检测中达到心脏病专家级水平，证明了单变量分析的有效性。",
}

bib_file = "TNNLS_attn/refs.bib"
output_file = "references_summary.md"

def parse_bib(filename):
    refs = []
    with open(filename, 'r') as f:
        content = f.read()
        entries = re.findall(r'@(\w+)\{([^,]+),', content)
        for type_, key in entries:
            # 简单提取 Title 和 Year (这里只做 Key 匹配，不需要太复杂的解析)
            refs.append(key)
    return refs

keys = parse_bib(bib_file)


keys_written = set()

with open(output_file, 'w') as f:
    f.write("# 参考文献创新贡献总结\n\n")
    f.write(f"共统计到 {len(keys)} 篇参考文献。以下是核心创新点摘要：\n\n")
    
    # 1. 2024-2025 最新前沿模型
    f.write("## 1. 2024-2025 最新前沿模型 (SOTA / Foundation Models)\n")
    f.write("| Key | Innovation Summary |\n")
    f.write("| --- | --- |\n")
    for key in keys:
        if key in innovations and ("2024" in key or "2025" in key) and "astro" not in innovations[key].lower() and "lamost" not in innovations[key].lower():
             f.write(f"| `{key}` | {innovations[key]} |\n")
             keys_written.add(key)
    
    # 2. Transformer 变体与经典时序模型
    f.write("\n## 2. Transformer 变体与经典时序模型\n")
    f.write("| Key | Innovation Summary |\n")
    f.write("| --- | --- |\n")
    for key in keys:
        if key in innovations and key not in keys_written and ("transformer" in innovations[key].lower() or "former" in key or "timesnet" in key or "dlinear" in key or "mix" in key.lower()):
             f.write(f"| `{key}` | {innovations[key]} |\n")
             keys_written.add(key)

    # 3. 天文与领域应用 (AI for Science)
    f.write("\n## 3. 天文与领域应用 (AI for Science)\n")
    f.write("| Key | Innovation Summary |\n")
    f.write("| --- | --- |\n")
    for key in keys:
         if key in innovations and key not in keys_written and ("lamost" in innovations[key].lower() or "star" in innovations[key].lower() or "specte" in key or "astro" in innovations[key].lower() or "cardiologist" in key or "joint" in key):
             f.write(f"| `{key}` | {innovations[key]} |\n")
             keys_written.add(key)

    # 4. 深度学习基础组件
    f.write("\n## 4. 深度学习基础组件\n")
    f.write("| Key | Innovation Summary |\n")
    f.write("| --- | --- |\n")
    for key in keys:
         if key in innovations and key not in keys_written:
             f.write(f"| `{key}` | {innovations[key]} |\n")
             keys_written.add(key)

    f.write("\n---\n*注：此文档由 AI 助手基于参考文献列表及在线检索整理生成。*\n")

print(f"Summary generated at {output_file}")
