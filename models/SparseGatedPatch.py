import torch
import torch.nn as nn
import torch.nn.functional as F


class RevIN(nn.Module):
    """Reversible Instance Normalization with learnable affine parameters"""
    def __init__(self, num_features, eps=1e-5, affine=True):
        super(RevIN, self).__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(1, 1, num_features))
            self.affine_bias = nn.Parameter(torch.zeros(1, 1, num_features))

    def forward(self, x, mode='norm'):
        if mode == 'norm':
            self.mean = x.mean(dim=1, keepdim=True).detach()
            self.stdev = (x.var(dim=1, keepdim=True, unbiased=False) + self.eps).sqrt().detach()
            x = (x - self.mean) / self.stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
            return x
        elif mode == 'denorm':
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + self.eps)
            x = x * self.stdev + self.mean
            return x


class SparseGatedBlock(nn.Module):
    """Sparse Gated Block with Depthwise Separable Convolutions"""
    def __init__(self, d_model, kernel_short=3, kernel_long=11, layer_scale_init=1e-5):
        super(SparseGatedBlock, self).__init__()
        # Depthwise Conv (short kernel)
        self.dw_conv_short = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_short, 
            padding=kernel_short // 2, groups=d_model
        )
        # Depthwise Conv (long kernel for long-range dependencies)
        self.dw_conv_long = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_long,
            padding=kernel_long // 2, groups=d_model
        )
        # Pointwise Conv 1x1
        self.pw_conv = nn.Conv1d(d_model, d_model, kernel_size=1)
        # Layer Scale
        self.layer_scale = nn.Parameter(torch.ones(1, d_model, 1) * layer_scale_init)
        # LayerNorm
        self.norm = nn.LayerNorm(d_model)
        
    def channel_shuffle(self, x, groups=4):
        """Channel shuffle operation"""
        B, C, N = x.shape
        if C % groups != 0:
            return x
        x = x.view(B, groups, C // groups, N)
        x = x.transpose(1, 2).contiguous()
        x = x.view(B, C, N)
        return x

    def forward(self, x):
        # x: [B, N, d_model]
        residual = x
        x = self.norm(x)
        x = x.transpose(1, 2)  # [B, d_model, N]
        
        # Depthwise convolutions
        x_short = self.dw_conv_short(x)
        x_long = self.dw_conv_long(x)
        x = x_short + x_long
        
        # Pointwise conv
        x = F.gelu(x)
        x = self.pw_conv(x)
        
        # Channel shuffle
        x = self.channel_shuffle(x)
        
        # Layer scale
        x = x * self.layer_scale
        x = x.transpose(1, 2)  # [B, N, d_model]
        
        return x + residual


class Model(nn.Module):
    """
    Sparse Gated Patch Model
    - RevIN normalization
    - Non-overlap patch embedding
    - Learnable gating vector (core innovation)
    - Sparse Gated Blocks with depthwise separable convolutions
    - Global average pooling
    """
    def __init__(self, configs):
        super(Model, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = getattr(configs, 'pred_len', 96)
        self.enc_in = configs.enc_in
        self.c_out = getattr(configs, 'c_out', configs.enc_in)
        
        # Hyperparameters
        self.patch_len = getattr(configs, 'patch_len', 16)
        self.stride = getattr(configs, 'stride', 16)  # non-overlap
        self.d_model = getattr(configs, 'd_model', 64)
        self.n_blocks = getattr(configs, 'e_layers', 3)
        self.kernel_short = getattr(configs, 'kernel_short', 3)
        self.kernel_long = getattr(configs, 'kernel_long', 11)
        self.gate_scale = getattr(configs, 'gate_scale', 5.0)
        self.gate_threshold = getattr(configs, 'gate_threshold', 0.5)
        
        # Calculate number of patches
        self.num_patches = (self.seq_len - self.patch_len) // self.stride + 1
        
        # 1. RevIN (learnable)
        self.revin = RevIN(self.enc_in, affine=True)
        
        # 2. Patch Embedding
        self.patch_embedding = nn.Linear(self.patch_len * self.enc_in, self.d_model)
        
        # 3. Learnable Gating Vector G ∈ ℝ^{1 × N × 1}
        self.gate_vector = nn.Parameter(torch.zeros(1, self.num_patches, 1))
        nn.init.normal_(self.gate_vector, mean=0.0, std=0.02)
        
        # 4. Sparse Gated Blocks
        self.blocks = nn.ModuleList([
            SparseGatedBlock(
                self.d_model, 
                kernel_short=self.kernel_short,
                kernel_long=self.kernel_long
            ) for _ in range(self.n_blocks)
        ])
        
        # 5 & 6. Task-specific heads
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            self.head = nn.Linear(self.d_model, self.pred_len * self.c_out)
        elif self.task_name == 'imputation' or self.task_name == 'anomaly_detection':
            self.head = nn.Linear(self.d_model, self.seq_len * self.c_out)
        elif self.task_name == 'classification':
            self.num_class = configs.num_class
            self.head = nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.GELU(),
                nn.Dropout(getattr(configs, 'dropout', 0.1)),
                nn.Linear(self.d_model, self.num_class)
            )

    def _create_patches(self, x):
        """Create non-overlapping patches from input"""
        # x: [B, T, C]
        B, T, C = x.shape
        
        # Pad if necessary
        if T % self.patch_len != 0:
            pad_len = self.patch_len - (T % self.patch_len)
            x = F.pad(x, (0, 0, 0, pad_len), mode='replicate')
        
        # Unfold to create patches: [B, num_patches, patch_len, C]
        patches = x.unfold(1, self.patch_len, self.stride)  # [B, N, C, patch_len]
        patches = patches.permute(0, 1, 3, 2)  # [B, N, patch_len, C]
        
        # Flatten patch: [B, N, patch_len * C]
        patches = patches.reshape(B, -1, self.patch_len * C)
        
        return patches

    def _apply_gate(self, x, training=True):
        """Apply learnable gating with HardSigmoid"""
        # gate = HardSigmoid(G) * scale
        if training:
            gate = F.hardsigmoid(self.gate_vector) * self.gate_scale
        else:
            # During inference, use threshold to binarize
            gate = (torch.sigmoid(self.gate_vector) > self.gate_threshold).float()
        
        return x * gate

    def _encode(self, x):
        """Encode input through patch embedding and sparse gated blocks"""
        B = x.shape[0]
        
        # 1. RevIN normalization
        x = self.revin(x, mode='norm')
        
        # 2. Create patches and embed
        patches = self._create_patches(x)  # [B, N, patch_len * C]
        
        # Adjust num_patches if different from expected
        actual_num_patches = patches.shape[1]
        
        x = self.patch_embedding(patches)  # [B, N, d_model]
        
        # 3. Apply gating
        if actual_num_patches == self.num_patches:
            x = self._apply_gate(x, training=self.training)
        else:
            # Handle variable length sequences
            gate = F.hardsigmoid(self.gate_vector) * self.gate_scale
            if actual_num_patches < self.num_patches:
                gate = gate[:, :actual_num_patches, :]
            else:
                # Interpolate gate for longer sequences
                gate = F.interpolate(
                    gate.transpose(1, 2), 
                    size=actual_num_patches, 
                    mode='linear'
                ).transpose(1, 2)
            x = x * gate
        
        # 4. Sparse Gated Blocks
        for block in self.blocks:
            x = block(x)
        
        # 5. Global Average Pooling
        x = x.mean(dim=1)  # [B, d_model]
        
        return x

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        """Long-term and short-term forecasting"""
        B = x_enc.shape[0]
        
        # Encode
        x = self._encode(x_enc)  # [B, d_model]
        
        # Project to prediction
        out = self.head(x)  # [B, pred_len * c_out]
        out = out.view(B, self.pred_len, self.c_out)
        
        # Denormalize
        out = self.revin(out, mode='denorm')
        
        return out

    def imputation(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask):
        """Missing value imputation"""
        B = x_enc.shape[0]
        
        # Encode
        x = self._encode(x_enc)  # [B, d_model]
        
        # Project to full sequence
        out = self.head(x)  # [B, seq_len * c_out]
        out = out.view(B, self.seq_len, self.c_out)
        
        # Denormalize
        out = self.revin(out, mode='denorm')
        
        return out

    def anomaly_detection(self, x_enc):
        """Anomaly detection"""
        B = x_enc.shape[0]
        
        # Encode
        x = self._encode(x_enc)  # [B, d_model]
        
        # Project to full sequence
        out = self.head(x)  # [B, seq_len * c_out]
        out = out.view(B, self.seq_len, self.c_out)
        
        # Denormalize
        out = self.revin(out, mode='denorm')
        
        return out

    def classification(self, x_enc, x_mark_enc):
        """Time series classification"""
        # Encode
        x = self._encode(x_enc)  # [B, d_model]
        
        # Classification head
        out = self.head(x)  # [B, num_class]
        
        return out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        if self.task_name == 'long_term_forecast' or self.task_name == 'short_term_forecast':
            dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
            return dec_out[:, -self.pred_len:, :]
        if self.task_name == 'imputation':
            dec_out = self.imputation(x_enc, x_mark_enc, x_dec, x_mark_dec, mask)
            return dec_out
        if self.task_name == 'anomaly_detection':
            dec_out = self.anomaly_detection(x_enc)
            return dec_out
        if self.task_name == 'classification':
            dec_out = self.classification(x_enc, x_mark_enc)
            return dec_out
        return None
