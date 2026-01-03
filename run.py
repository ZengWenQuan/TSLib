import argparse
import os
import torch
import torch.backends
from exp.exp_long_term_forecasting import Exp_Long_Term_Forecast
from exp.exp_imputation import Exp_Imputation
from exp.exp_short_term_forecasting import Exp_Short_Term_Forecast
from exp.exp_anomaly_detection import Exp_Anomaly_Detection
from exp.exp_classification import Exp_Classification
from exp.exp_external_regression import Exp_External_Regression
from utils.print_args import print_args
import random
import numpy as np

if __name__ == '__main__':
    fix_seed = 2021
    random.seed(fix_seed)
    torch.manual_seed(fix_seed)
    np.random.seed(fix_seed)

    parser = argparse.ArgumentParser(description='TimesNet')

    # basic config
    parser.add_argument('--task_name', type=str, required=True, default='long_term_forecast',
                        help='task name, options:[long_term_forecast, short_term_forecast, imputation, classification, anomaly_detection, external_regression]')
    parser.add_argument('--is_training', type=int, required=True, default=1, help='status')
    parser.add_argument('--model_id', type=str, required=True, default='test', help='model id')
    parser.add_argument('--model', type=str, required=True, default='Autoformer',
                        help='model name, options: [Autoformer, Transformer, TimesNet]')

    # data loader
    parser.add_argument('--data', type=str, required=True, default='ETTh1', help='dataset type')
    parser.add_argument('--root_path', type=str, default='./data/ETT/', help='root path of the data file')
    parser.add_argument('--data_path', type=str, default='ETTh1.csv', help='data file')
    parser.add_argument('--features', type=str, default='M',
                        help='forecasting task, options:[M, S, MS]; M:multivariate predict multivariate, S:univariate predict univariate, MS:multivariate predict univariate')
    parser.add_argument('--target', type=str, default='OT', help='target feature in S or MS task')
    parser.add_argument('--freq', type=str, default='h',
                        help='freq for time features encoding, options:[s:secondly, t:minutely, h:hourly, d:daily, b:business days, w:weekly, m:monthly], you can also use more detailed freq like 15min or 3h')
    parser.add_argument('--checkpoints', type=str, default='./checkpoints/', help='location of model checkpoints')

    # forecasting task
    parser.add_argument('--seq_len', type=int, default=96, help='input sequence length')
    parser.add_argument('--label_len', type=int, default=48, help='start token length')
    parser.add_argument('--pred_len', type=int, default=96, help='prediction sequence length')
    parser.add_argument('--seasonal_patterns', type=str, default='Monthly', help='subset for M4')
    parser.add_argument('--inverse', action='store_true', help='inverse output data', default=False)

    # inputation task
    parser.add_argument('--mask_rate', type=float, default=0.25, help='mask ratio')

    # anomaly detection task
    parser.add_argument('--anomaly_ratio', type=float, default=0.25, help='prior anomaly ratio (%%)')

    # model define
    parser.add_argument('--expand', type=int, default=2, help='expansion factor for Mamba')
    parser.add_argument('--d_conv', type=int, default=4, help='conv kernel size for Mamba')
    parser.add_argument('--top_k', type=int, default=5, help='for TimesBlock')
    parser.add_argument('--num_kernels', type=int, default=6, help='for Inception')
    parser.add_argument('--enc_in', type=int, default=7, help='encoder input size')
    parser.add_argument('--dec_in', type=int, default=7, help='decoder input size')
    parser.add_argument('--c_out', type=int, default=7, help='output size')
    parser.add_argument('--d_model', type=int, default=512, help='dimension of model')
    parser.add_argument('--n_heads', type=int, default=8, help='num of heads')
    parser.add_argument('--e_layers', type=int, default=2, help='num of encoder layers')
    parser.add_argument('--d_layers', type=int, default=1, help='num of decoder layers')
    parser.add_argument('--d_ff', type=int, default=2048, help='dimension of fcn')
    parser.add_argument('--moving_avg', type=int, default=25, help='window size of moving average')
    parser.add_argument('--factor', type=int, default=1, help='attn factor')
    parser.add_argument('--distil', action='store_false',
                        help='whether to use distilling in encoder, using this argument means not using distilling',
                        default=True)
    parser.add_argument('--dropout', type=float, default=0.3, help='dropout')
    parser.add_argument('--embed', type=str, default='timeF',
                        help='time features encoding, options:[timeF, fixed, learned]')
    parser.add_argument('--activation', type=str, default='gelu', help='activation')
    parser.add_argument('--channel_independence', type=int, default=1,
                        help='0: channel dependence 1: channel independence for FreTS model')
    parser.add_argument('--decomp_method', type=str, default='moving_avg',
                        help='method of series decompsition, only support moving_avg or dft_decomp')
    parser.add_argument('--use_norm', type=int, default=1, help='whether to use normalize; True 1 False 0')
    parser.add_argument('--down_sampling_layers', type=int, default=0, help='num of down sampling layers')
    parser.add_argument('--down_sampling_window', type=int, default=1, help='down sampling window size')
    parser.add_argument('--down_sampling_method', type=str, default=None,
                        help='down sampling method, only support avg, max, conv')
    parser.add_argument('--seg_len', type=int, default=96,
                        help='the length of segmen-wise iteration of SegRNN')

    # optimization
    parser.add_argument('--num_workers', type=int, default=10, help='data loader num workers')
    parser.add_argument('--itr', type=int, default=1, help='experiments times')
    parser.add_argument('--train_epochs', type=int, default=10, help='train epochs')
    parser.add_argument('--batch_size', type=int, default=32, help='batch size of train input data')
    parser.add_argument('--patience', type=int, default=3, help='early stopping patience')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='optimizer learning rate')
    parser.add_argument('--des', type=str, default='test', help='exp description')
    parser.add_argument('--loss', type=str, default='MSE', help='loss function')
    parser.add_argument('--lradj', type=str, default='type1', help='adjust learning rate')
    parser.add_argument('--use_amp', action='store_true', help='use automatic mixed precision training', default=False)

    # GPU
    parser.add_argument('--use_gpu', type=bool, default=True, help='use gpu')
    parser.add_argument('--gpu', type=int, default=0, help='gpu')
    parser.add_argument('--gpu_type', type=str, default='cuda', help='gpu type')  # cuda or mps
    parser.add_argument('--use_multi_gpu', action='store_true', help='use multiple gpus', default=False)
    parser.add_argument('--devices', type=str, default='0,1,2,3', help='device ids of multile gpus')

    # de-stationary projector params
    parser.add_argument('--p_hidden_dims', type=int, nargs='+', default=[128, 128],
                        help='hidden layer dimensions of projector (List)')
    parser.add_argument('--p_hidden_layers', type=int, default=2, help='number of hidden layers in projector')

    # metrics (dtw)
    parser.add_argument('--use_dtw', type=bool, default=False,
                        help='the controller of using dtw metric (dtw is time consuming, not suggested unless necessary)')

    # Augmentation
    parser.add_argument('--augmentation_ratio', type=int, default=0, help="How many times to augment")
    parser.add_argument('--seed', type=int, default=2, help="Randomization seed")
    parser.add_argument('--jitter', default=False, action="store_true", help="Jitter preset augmentation")
    parser.add_argument('--scaling', default=False, action="store_true", help="Scaling preset augmentation")
    parser.add_argument('--permutation', default=False, action="store_true",
                        help="Equal Length Permutation preset augmentation")
    parser.add_argument('--randompermutation', default=False, action="store_true",
                        help="Random Length Permutation preset augmentation")
    parser.add_argument('--magwarp', default=False, action="store_true", help="Magnitude warp preset augmentation")
    parser.add_argument('--timewarp', default=False, action="store_true", help="Time warp preset augmentation")
    parser.add_argument('--windowslice', default=False, action="store_true", help="Window slice preset augmentation")
    parser.add_argument('--windowwarp', default=False, action="store_true", help="Window warp preset augmentation")
    parser.add_argument('--rotation', default=False, action="store_true", help="Rotation preset augmentation")
    parser.add_argument('--spawner', default=False, action="store_true", help="SPAWNER preset augmentation")
    parser.add_argument('--dtwwarp', default=False, action="store_true", help="DTW warp preset augmentation")
    parser.add_argument('--shapedtwwarp', default=False, action="store_true", help="Shape DTW warp preset augmentation")
    parser.add_argument('--wdba', default=False, action="store_true", help="Weighted DBA preset augmentation")
    parser.add_argument('--discdtw', default=False, action="store_true",
                        help="Discrimitive DTW warp preset augmentation")
    parser.add_argument('--discsdtw', default=False, action="store_true",
                        help="Discrimitive shapeDTW warp preset augmentation")
    parser.add_argument('--extra_tag', type=str, default="", help="Anything extra")

    # TimeXer
    parser.add_argument('--patch_len', type=int, default=16, help='patch length')
    
    # AdaptiveTimeXer - Adaptive Patching with CNN
    parser.add_argument('--sub_patch_len', type=int, default=1, help='sub-patch length (base unit for adaptive patching)')
    parser.add_argument('--adaptive_stride', type=int, default=None, help='stride for adaptive patching (in sub-patch units), default=patch_len')
    parser.add_argument('--adaptive_conv_kernel', type=int, default=3, help='CNN kernel size for offset predictor')
    parser.add_argument('--adaptive_conv_channels', type=int, default=None, help='CNN channels for offset predictor, default=d_model//2')
    parser.add_argument('--adaptive_pool_size', type=int, default=2, help='pooling size for offset predictor')
    parser.add_argument('--adaptive_num_layers', type=int, default=3, help='number of CNN layers for offset predictor (with downsampling)')
    parser.add_argument('--adaptive_sampling_method', type=str, default='interpolation', choices=['interpolation', 'onehot'], 
                        help='soft sampling method: interpolation (faster) or onehot (theoretically optimal)')
    
    # HCAPTimeXer (Hierarchical Correlation-Guided Adaptive Patching)
    parser.add_argument('--max_merge', type=int, default=4, help='maximum merge number for adaptive patching')
    parser.add_argument('--correlation_percentile', type=float, default=70.0, help='correlation percentile threshold')
    parser.add_argument('--correlation_type', type=str, default='learnable', choices=['learnable', 'cosine'], 
                        help='correlation computation type')
    
    # SimilarityAdaptiveTimeXer (Similarity-based Adaptive Patching with GSTE)
    parser.add_argument('--small_patch_len', type=int, default=8, help='small patch length for fine-grained splitting')
    parser.add_argument('--overlap_rate', type=float, default=0.5, help='overlap rate between adjacent big patches [0,1]')
    parser.add_argument('--similarity_threshold', type=float, default=0.5, help='similarity threshold for expansion [0,1]')
    parser.add_argument('--sim_hidden_dim', type=int, default=64, help='hidden dimension for similarity module')
    parser.add_argument('--sim_num_layers', type=int, default=2, help='number of layers in similarity projection')
    parser.add_argument('--agg_method', type=str, default='weighted_sum', choices=['weighted_sum', 'mean', 'attention'],
                        help='aggregation method for small patches')
    parser.add_argument('--use_gste', type=int, default=1, help='use GSTE for differentiable selection (1=True, 0=False)')
    parser.add_argument('--gste_temperature', type=float, default=1.0, help='initial temperature for GSTE')
    parser.add_argument('--gste_min_temp', type=float, default=0.1, help='minimum temperature for GSTE')
    parser.add_argument('--gste_anneal_rate', type=float, default=0.99, help='temperature annealing rate per epoch')
    parser.add_argument('--force_right_bias', type=float, default=0.1, help='bias for right expansion when below threshold')

    # EntropyAdaptiveTimeXer (Entropy-based Adaptive Patching)
    parser.add_argument('--init_patch_len', type=int, default=12, help='initial small patch length for entropy calculation')
    parser.add_argument('--min_patch_len', type=int, default=8, help='minimum patch length constraint')
    parser.add_argument('--max_patch_len', type=int, default=64, help='maximum patch length constraint (for padding)')
    parser.add_argument('--max_num_patches', type=int, default=16, help='maximum number of patches (for fixed output)')
    parser.add_argument('--entropy_percentile', type=float, default=0.3, help='entropy percentile threshold for merging (0-1)')

    # SparseGatedPatch
    parser.add_argument('--stride', type=int, default=16, help='stride for patch embedding (non-overlap when stride=patch_len)')
    parser.add_argument('--kernel_short', type=int, default=3, help='short kernel size for depthwise conv in SparseGatedBlock')
    parser.add_argument('--kernel_long', type=int, default=11, help='long kernel size for depthwise conv in SparseGatedBlock')
    parser.add_argument('--gate_scale', type=float, default=5.0, help='scale factor for gating (HardSigmoid * gate_scale)')
    parser.add_argument('--gate_threshold', type=float, default=0.5, help='threshold for binarizing gate during inference')

    # DynamicFreqSelector
    parser.add_argument('--num_freqs', type=int, default=32, help='number of frequency components to select')
    parser.add_argument('--freq_kernel', type=int, default=5, help='kernel size for FreqAwareBlock depthwise conv')

    # TwinFormer (Dual-Branch Multi-Scale Feature Distillation, ~3.8M params)
    parser.add_argument('--teacher_patch', type=int, default=8, help='patch length for teacher branch (fine-grained)')
    parser.add_argument('--student_patch', type=int, default=32, help='patch length for student branch (coarse-grained)')
    parser.add_argument('--teacher_d_model', type=int, default=192, help='model dimension for teacher branch')
    parser.add_argument('--student_d_model', type=int, default=128, help='model dimension for student branch')
    parser.add_argument('--teacher_layers', type=int, default=4, help='number of layers in teacher branch')
    parser.add_argument('--student_layers', type=int, default=6, help='number of layers in student branch')
    parser.add_argument('--router_hidden', type=int, default=64, help='hidden dimension for dynamic scale router')
    parser.add_argument('--router_dropout', type=float, default=0.3, help='dropout rate for dynamic scale router MLP')
    parser.add_argument('--drop_path_rate', type=float, default=0.1, help='stochastic depth rate for TwinFormerPlus')
    parser.add_argument('--lambda_distill', type=float, default=1.0, help='weight for distillation loss')
    parser.add_argument('--lambda_entropy', type=float, default=0.01, help='weight for entropy regularization loss')
    parser.add_argument('--lambda_router_tv', type=float, default=0.05, help='weight for router temporal smoothness loss')
    parser.add_argument('--lambda_feat_align', type=float, default=0.1, help='weight for feature alignment loss')
    parser.add_argument('--lambda_amplitude', type=float, default=0.1, help='weight for amplitude loss')

    # CausalTimeNet (Simplified Causal-Constrained Time Series Model)
    parser.add_argument('--lambda_causal', type=float, default=0.01, help='weight for causal sparsity loss')


    
    # HDF-TSR-Lite
    parser.add_argument('--use_local_attn', type=int, default=0, choices=[0, 1],
                        help='enable sparse local attention in FastBlock (0/1)')
    parser.add_argument('--local_window', type=int, default=16,
                        help='local window size for sparse attention')
    parser.add_argument('--use_freq', type=int, default=0, choices=[0, 1],
                        help='enable low-frequency FFT auxiliary branch (0/1)')
    
    # GCN
    parser.add_argument('--node_dim', type=int, default=10, help='each node embbed to dim dimentions')
    parser.add_argument('--gcn_depth', type=int, default=2, help='')
    parser.add_argument('--gcn_dropout', type=float, default=0.3, help='')
    parser.add_argument('--propalpha', type=float, default=0.3, help='')
    parser.add_argument('--conv_channel', type=int, default=32, help='')
    parser.add_argument('--skip_channel', type=int, default=32, help='')

    parser.add_argument('--individual', action='store_true', default=False,
                        help='DLinear: a linear layer for each variate(channel) individually')

    # TimeFilter
    parser.add_argument('--alpha', type=float, default=0.1, help='KNN for Graph Construction')
    parser.add_argument('--top_p', type=float, default=0.5, help='Dynamic Routing in MoE')
    parser.add_argument('--pos', type=int, choices=[0, 1], default=1, help='Positional Embedding. Set pos to 0 or 1')

    # DenoisingTimeFormer
    parser.add_argument('--enable_denoising', type=int, default=1, choices=[0, 1],
                        help='enable denoising module (0/1)')
    parser.add_argument('--denoising_layers', type=int, default=3,
                        help='number of denoising layers')
    parser.add_argument('--noise_window', type=int, default=16,
                        help='window size for noise detection')
    parser.add_argument('--denoising_strength', type=float, default=1.0,
                        help='denoising strength multiplier')
    parser.add_argument('--feature_enhancement', type=int, default=1, choices=[0, 1],
                        help='enable feature enhancement module (0/1)')
    parser.add_argument('--denoising_loss_weight', type=float, default=0.1,
                        help='weight for denoising reconstruction loss')
    parser.add_argument('--feature_loss_weight', type=float, default=0.05,
                        help='weight for feature preservation loss')
    parser.add_argument('--smoothness_loss_weight', type=float, default=0.01,
                        help='weight for smoothness regularization loss')
    parser.add_argument('--noise_type_classes', type=int, default=4,
                        help='number of noise type classes')
    parser.add_argument('--wavelet_levels', type=int, default=3,
                        help='number of wavelet decomposition levels')
    parser.add_argument('--seasonal_periods', type=int, nargs='+', default=[12, 24, 48],
                        help='seasonal periods for enhancement (list of integers)')
    parser.add_argument('--trend_window', type=int, default=24,
                        help='window size for trend enhancement')

    # HDFTSR Lite Denoising Variants
    parser.add_argument('--enable_lite_denoising', type=int, default=0, choices=[0, 1],
                        help='enable lightweight denoising in HDFTSR variants (0/1)')
    parser.add_argument('--denoising_type', type=str, default='freq', choices=['freq', 'temporal', 'both'],
                        help='type of denoising: freq, temporal, or both')
    parser.add_argument('--fast_denoising_strength', type=float, default=0.5,
                        help='denoising strength for fast flow (0.0-1.0)')
    parser.add_argument('--slow_denoising_strength', type=float, default=0.3,
                        help='denoising strength for slow flow (0.0-1.0)')
    parser.add_argument('--freq_enhancement_k', type=int, default=16,
                        help='number of low frequency components for enhancement')

    # TwinConv (Inception-based TwinFormer)
    parser.add_argument('--conv_kernel_sizes', type=int, nargs='+', default=[1, 3, 5],
                        help='kernel sizes for inception convolution branches')
    parser.add_argument('--conv_reduction_ratio', type=int, default=4,
                        help='channel reduction ratio in inception blocks')
    parser.add_argument('--multi_scale_dilations', type=int, nargs='+', default=[1, 2, 4],
                        help='dilation rates for multi-scale convolution')
    parser.add_argument('--use_depthwise_conv', type=int, default=1, choices=[0, 1],
                        help='use depthwise separable convolution (0/1)')
    parser.add_argument('--conv_dropout', type=float, default=0.1,
                        help='dropout rate for convolution layers')

    # MultiScaleTwinFormer specific parameters
    parser.add_argument('--patch_sizes', type=str, default='[4,8,16,32]', help='patch sizes for multi-scale branches')
    parser.add_argument('--d_models', type=str, default='[128,128,128,128]', help='model dimensions for each branch')
    parser.add_argument('--branch_layers', type=str, default='[3,3,4,4]', help='number of layers for each branch')

    # SmoothCrossFormer specific parameters
    parser.add_argument('--smooth_window', type=int, default=7, help='moving average window size for smoothing')
    parser.add_argument('--smooth_iterations', type=int, default=3, help='number of smoothing iterations')
    parser.add_argument('--smooth_patch_size', type=int, default=32, help='patch size for smooth branch')
    parser.add_argument('--residual_patch_size', type=int, default=8, help='patch size for residual branch')
    parser.add_argument('--smooth_layers', type=int, default=4, help='number of layers in smooth branch')
    parser.add_argument('--residual_layers', type=int, default=6, help='number of layers in residual branch')

    # PyramidTimeNet specific parameters
    parser.add_argument('--pyramid_levels', type=int, default=4, help='number of pyramid levels')
    parser.add_argument('--feature_dims', type=str, default='[128,256,512,1024]', help='feature dimensions for each pyramid level')
    parser.add_argument('--downsample_ratios', type=str, default='[2,2,2,2]', help='downsample ratios for each level')
    parser.add_argument('--level_weights', type=str, default='[1.0,0.8,0.6,0.4]', help='loss weights for each prediction level')
    parser.add_argument('--head_hidden_dim', type=int, default=256, help='hidden dimension of prediction heads')
    parser.add_argument('--head_dropout', type=float, default=0.1, help='dropout rate in prediction heads')
    parser.add_argument('--consistency_weight', type=float, default=0.2, help='weight for consistency loss')

    # MSTFN (Multi-Scale Temporal Fusion Network) specific parameters
    parser.add_argument('--dynamic_segments', type=int, default=12, help='number of dynamic segments for MSTFN')
    parser.add_argument('--scale_factors', type=str, default='[0.5,1.0,2.0]', help='scale factors for multi-scale patches in MSTFN')
    parser.add_argument('--fusion_layers', type=int, default=3, help='number of fusion layers in MSTFN')
    parser.add_argument('--scale_dropout', type=float, default=0.1, help='dropout rate for scale-specific layers in MSTFN')
    
    # MSTFN_MLP specific parameters
    parser.add_argument('--mlp_ratio', type=int, default=2, help='MLP expansion ratio for MSTFN_MLP')
    parser.add_argument('--num_layers', type=int, default=2, help='number of MLP-Mixer layers for MSTFN_MLP')
    
    # MSTFN_MLP_Sparse specific parameters
    parser.add_argument('--top_k_ratio', type=float, default=0.5, help='Top-K patch selection ratio')
    parser.add_argument('--top_k_scales', type=int, default=2, help='number of scales to select')
    
    # MSTFN_MLP_Residual specific parameters
    parser.add_argument('--num_decompose', type=int, default=3, help='number of decomposition layers')
    
    # MSTFN_MLP_Adaptive specific parameters
    parser.add_argument('--num_scales', type=int, default=3, help='number of adaptive scales')

    # MSTFN_PVR specific parameters
    parser.add_argument('--num_refinements', type=int, default=2, help='number of recursive refinement steps')
    
    
    parser.add_argument('--num_conv_layers',type=int,default=2,help='number of local branch conv layer')
    parser.add_argument('--num_mlp_layers',type=int,default=3,help='number of global branch mlp layer')
    parser.add_argument('--num_gate_layers',type=int,default=2,help='number of gate branch mlp layer')
    parser.add_argument('--num_gate_heads',type=int,default=4,help='number of gate branch mlp layer')
    
    
    parser.add_argument('--use_future_temporal_feature', type=int, default=0,
                    help='whether to use future_temporal_feature; True 1 False 0')
    args = parser.parse_args()
    if torch.cuda.is_available() and args.use_gpu:
        args.device = torch.device('cuda:{}'.format(args.gpu))
        print('Using GPU')
    else:
        if hasattr(torch.backends, "mps"):
            args.device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        else:
            args.device = torch.device("cpu")
        print('Using cpu or mps')

    if args.use_gpu and args.use_multi_gpu:
        args.devices = args.devices.replace(' ', '')
        device_ids = args.devices.split(',')
        args.device_ids = [int(id_) for id_ in device_ids]
        args.gpu = args.device_ids[0]

    print('Args in experiment:')
    print_args(args)

    if args.task_name == 'long_term_forecast':
        Exp = Exp_Long_Term_Forecast
    elif args.task_name == 'short_term_forecast':
        Exp = Exp_Short_Term_Forecast
    elif args.task_name == 'imputation':
        Exp = Exp_Imputation
    elif args.task_name == 'anomaly_detection':
        Exp = Exp_Anomaly_Detection
    elif args.task_name == 'classification':
        Exp = Exp_Classification
    elif args.task_name == 'external_regression':
        Exp = Exp_External_Regression
    else:
        Exp = Exp_Long_Term_Forecast

    if args.is_training:
        for ii in range(args.itr):
            # setting record of experiments
            exp = Exp(args)  # set experiments
            setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
                args.task_name,
                args.model_id,
                args.model,
                args.data,
                args.features,
                args.seq_len,
                args.label_len,
                args.pred_len,
                args.d_model,
                args.n_heads,
                args.e_layers,
                args.d_layers,
                args.d_ff,
                args.expand,
                args.d_conv,
                args.factor,
                args.embed,
                args.distil,
                args.des, ii)

            print('>>>>>>>start training : {}>>>>>>>>>>>>>>>>>>>>>>>>>>'.format(setting))
            exp.train(setting)

            print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
            exp.test(setting)
            if args.gpu_type == 'mps':
                torch.backends.mps.empty_cache()
            elif args.gpu_type == 'cuda':
                torch.cuda.empty_cache()
    else:
        exp = Exp(args)  # set experiments
        ii = 0
        setting = '{}_{}_{}_{}_ft{}_sl{}_ll{}_pl{}_dm{}_nh{}_el{}_dl{}_df{}_expand{}_dc{}_fc{}_eb{}_dt{}_{}_{}'.format(
            args.task_name,
            args.model_id,
            args.model,
            args.data,
            args.features,
            args.seq_len,
            args.label_len,
            args.pred_len,
            args.d_model,
            args.n_heads,
            args.e_layers,
            args.d_layers,
            args.d_ff,
            args.expand,
            args.d_conv,
            args.factor,
            args.embed,
            args.distil,
            args.des, ii)

        print('>>>>>>>testing : {}<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<<'.format(setting))
        exp.test(setting, test=1)
        if args.gpu_type == 'mps':
            torch.backends.mps.empty_cache()
        elif args.gpu_type == 'cuda':
            torch.cuda.empty_cache()
