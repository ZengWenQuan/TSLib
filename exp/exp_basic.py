import os
import torch
from models import Autoformer, Transformer, TimesNet, Nonstationary_Transformer, DLinear, FEDformer, \
    Informer, LightTS, Reformer, ETSformer, Pyraformer, PatchTST, MICN, Crossformer, FiLM, iTransformer, \
    Koopa, TiDE, FreTS, TSMixer, SegRNN, MambaSimple, TemporalFusionTransformer, SCINet, PAttn, TimeXer, \
    WPMixer, MultiPatchFormer, KANAD, MSGNet, TimeFilter, AdaptiveTimeXer, HCAPTimeXer, SimilarityAdaptiveTimeXer, \
    EntropyAdaptiveTimeXer, SparseGatedPatch, DynamicFreqSelector, TwinFormer, TwinFormerPlus, hdf_tsr_lite, HDFTSR, \
    DenoisingTimeFormer, HDFTSR_DualFlowDenoising, HDFTSR_FreqDenoising, TwinConv, \
    CrossAttentionTwinFormer, CausalTimeNet, MultiScaleTwinFormer, SmoothCrossFormer,\
    PyramidTimeNet, CrossAttentionSRS, OverlapCrossAttentionSRS, MSTFN, MSTFN_MLP, H_MSTFN, \
    UniCrossAttentionSRS_A, UniCrossAttentionSRS_B,\
    MSTFN_MLP_Sparse, MSTFN_MLP_Residual, MSTFN_PatchResidual, MSTFN_MLP_Adaptive, MSTFN_PVR, MSTFN_SDT, MSTFN_ESP, MSTFN_CSA, MSTFN_RPE, MSTFN_DPE, MSTFN_TAH, MSTFN_LGD, MSTFN_LGD_V2, MSTFN_LGD_V3, MSTFN_LGD_Lite, MSTFN_LGD_Lite_V2, MSTFN_LGD_FD, MSTFN_LGD_Simple, MSTFN_LGD_Enhanced, MSTFN_LGD_Adaptive, MSTFN_LGD_Pro, MSTFN_LGD_Decomp, MSTFN_LGD_MultiGate, MSTFN_LGD_VarHead,\
        MSTFN_Ablation_CommonHead, MSTFN_Ablation_NoGate, MSTFN_Ablation_NoGlobal, MSTFN_Ablation_NoLocal, MSTFN_Ablation_GlobalMLP, MSTFN_Ablation_ChannelMix,TimeMixerPP

class Exp_Basic(object):
    def __init__(self, args):
        self.args = args
        self.model_dict = {
            'TimesNet': TimesNet,
            'Autoformer': Autoformer,
            'Transformer': Transformer,
            'Nonstationary_Transformer': Nonstationary_Transformer,
            'DLinear': DLinear,
            'FEDformer': FEDformer,
            'Informer': Informer,
            'LightTS': LightTS,
            'Reformer': Reformer,
            'ETSformer': ETSformer,
            'PatchTST': PatchTST,
            'Pyraformer': Pyraformer,
            'MICN': MICN,
            'Crossformer': Crossformer,
            'FiLM': FiLM,
            'iTransformer': iTransformer,
            'Koopa': Koopa,
            'TiDE': TiDE,
            'FreTS': FreTS,
            'MambaSimple': MambaSimple,
            # 'TimeMixer_old': TimeMixer,
            'TSMixer': TSMixer,
            'SegRNN': SegRNN,
            'TemporalFusionTransformer': TemporalFusionTransformer,
            "SCINet": SCINet,
            'PAttn': PAttn,
            'TimeXer': TimeXer,
            'WPMixer': WPMixer,
            'MultiPatchFormer': MultiPatchFormer,
            'KANAD': KANAD,
            'MSGNet': MSGNet,
            'TimeFilter': TimeFilter,
            'AdaptiveTimeXer': AdaptiveTimeXer,
            'HCAPTimeXer': HCAPTimeXer,
            'SimilarityAdaptiveTimeXer': SimilarityAdaptiveTimeXer,
            'EntropyAdaptiveTimeXer': EntropyAdaptiveTimeXer,
            'SparseGatedPatch': SparseGatedPatch,
            'DynamicFreqSelector': DynamicFreqSelector,
            'TwinFormer': TwinFormer,
            'TwinFormerPlus': TwinFormerPlus,
            'hdf_tsr_lite': hdf_tsr_lite,
            'HDFTSR': HDFTSR,
            'DenoisingTimeFormer': DenoisingTimeFormer,
            # 'HDFTSR_LiteDenoising': HDFTSR_LiteDenoising,
            'HDFTSR_DualFlowDenoising': HDFTSR_DualFlowDenoising,
            'HDFTSR_FreqDenoising': HDFTSR_FreqDenoising,
            'TwinConv': TwinConv,
            'CrossAttentionTwinFormer': CrossAttentionTwinFormer,
            'CausalTimeNet': CausalTimeNet,
            'MultiScaleTwinFormer': MultiScaleTwinFormer,
            'SmoothCrossFormer': SmoothCrossFormer,
            'PyramidTimeNet': PyramidTimeNet,
            'CrossAttentionSRS': CrossAttentionSRS,
            'OverlapCrossAttentionSRS': OverlapCrossAttentionSRS,
            'MSTFN': MSTFN,
            'MSTFN_MLP': MSTFN_MLP,
            'H_MSTFN': H_MSTFN,
            'UniCrossAttentionSRS_A': UniCrossAttentionSRS_A,
            'UniCrossAttentionSRS_B': UniCrossAttentionSRS_B,
            'MSTFN_MLP_Sparse': MSTFN_MLP_Sparse,
            'MSTFN_MLP_Residual': MSTFN_MLP_Residual,
            'MSTFN_PatchResidual': MSTFN_PatchResidual,
            'MSTFN_MLP_Adaptive': MSTFN_MLP_Adaptive,
            'MSTFN_PVR': MSTFN_PVR,
            'MSTFN_SDT': MSTFN_SDT,
            'MSTFN_ESP': MSTFN_ESP,
            'MSTFN_CSA': MSTFN_CSA,
            'MSTFN_RPE': MSTFN_RPE,
            'MSTFN_DPE': MSTFN_DPE,
            'MSTFN_TAH': MSTFN_TAH,
            'MSTFN_LGD': MSTFN_LGD,
            'MSTFN_LGD_V2': MSTFN_LGD_V2,
            'MSTFN_LGD_V3': MSTFN_LGD_V3,
            'MSTFN_LGD_Lite': MSTFN_LGD_Lite,
            'MSTFN_LGD_Lite_V2': MSTFN_LGD_Lite_V2,
            'MSTFN_LGD_FD': MSTFN_LGD_FD,
            'MSTFN_LGD_Simple': MSTFN_LGD_Simple,
            'MSTFN_LGD_Enhanced': MSTFN_LGD_Enhanced,
            'MSTFN_LGD_Adaptive': MSTFN_LGD_Adaptive,
            'MSTFN_LGD_Pro': MSTFN_LGD_Pro,
            'MSTFN_LGD_Decomp': MSTFN_LGD_Decomp,
            'MSTFN_LGD_MultiGate': MSTFN_LGD_MultiGate,
            'MSTFN_LGD_VarHead': MSTFN_LGD_VarHead,
            'MSTFN_Ablation_NoLocal':MSTFN_Ablation_NoLocal,
            'MSTFN_Ablation_CommonHead':MSTFN_Ablation_CommonHead,
            'MSTFN_Ablation_NoGate':MSTFN_Ablation_NoGate,
            'MSTFN_Ablation_NoGlobal':MSTFN_Ablation_NoGlobal,
            'MSTFN_Ablation_GlobalMLP': MSTFN_Ablation_GlobalMLP,
            'TimeMixer': TimeMixerPP,
            'MSTFN_Ablation_ChannelMix': MSTFN_Ablation_ChannelMix,
        }
        if args.model == 'Mamba':
            print('Please make sure you have successfully installed mamba_ssm')
            from models import Mamba
            self.model_dict['Mamba'] = Mamba

        self.device = self._acquire_device()
        self.model = self._build_model().to(self.device)

    def _build_model(self):
        raise NotImplementedError
        return None

    def _acquire_device(self):
        if self.args.use_gpu and self.args.gpu_type == 'cuda':
            os.environ["CUDA_VISIBLE_DEVICES"] = str(
                self.args.gpu) if not self.args.use_multi_gpu else self.args.devices
            device = torch.device('cuda:{}'.format(self.args.gpu))
            print('Use GPU: cuda:{}'.format(self.args.gpu))
        elif self.args.use_gpu and self.args.gpu_type == 'mps':
            device = torch.device('mps')
            print('Use GPU: mps')
        else:
            device = torch.device('cpu')
            print('Use CPU')
        return device

    def _get_data(self):
        pass

    def vali(self):
        pass

    def train(self):
        pass

    def test(self):
        pass