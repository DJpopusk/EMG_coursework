import math
import torch
import torch.nn as nn


class EMGConvBlock(nn.Module):
    """Multi-scale temporal convolutional block for EMG envelope extraction."""

    def __init__(
        self,
        n_channels: int,
        k1: int = 21,
        k2: int = 51,
        k3: int = 71,
        env_size: int = 101,
    ):
        super().__init__()

        assert k1 % 2 == 1 and k2 % 2 == 1 and k3 % 2 == 1

        C = n_channels

        self.conv1 = nn.Conv1d(C, C, kernel_size=k1, padding=k1 // 2, stride=1, groups=C, bias=False)
        self.conv2 = nn.Conv1d(C, C, kernel_size=k2, padding=k2 // 2, stride=1, groups=C, bias=False)
        self.conv3 = nn.Conv1d(C, C, kernel_size=k3, padding=k3 // 2, stride=1, groups=C, bias=False)
        self.env_lp = nn.Conv1d(C, C, kernel_size=env_size, padding=env_size // 2, groups=C, bias=False)

        for m in (self.conv1, self.conv2, self.conv3, self.env_lp):
            nn.init.normal_(m.weight, mean=0.0, std=1e-3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y1 = self.conv1(x)
        y2 = self.conv2(x)
        y3 = self.conv3(x)
        y = (y1 + y2 + y3) / 3
        env = torch.abs(y)
        return self.env_lp(env)


class ChannelCNN(nn.Module):
    """Pointwise mixing (C->D) + depthwise temporal conv with optional downsampling."""

    def __init__(self, in_ch: int, d_model: int, k: int = 7, stride: int = 2, dropout: float = 0.0):
        super().__init__()

        assert k % 2 == 1

        self.pw = nn.Conv1d(in_ch, d_model, kernel_size=1, bias=False)
        self.dw = nn.Conv1d(
            d_model, d_model,
            kernel_size=k, padding=k // 2, stride=stride,
            groups=d_model, bias=False,
        )
        self.norm = nn.GroupNorm(1, d_model)
        self.act = nn.ELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.pw(x)
        z = self.dw(z)
        z = self.drop(self.act(self.norm(z)))
        return z


class EMGAugment(nn.Module):
    """EMG augmentation for x: (B,C,T). Applied only during training."""

    def __init__(
        self,
        p_noise=0.5,
        noise_rms_frac=0.03,
        p_gain=0.5,
        gain_log_std=0.08,
        p_shift=0.5,
        max_shift=80,
        p_ch_drop=0.2,
        ch_drop_rate=0.125,
        p_tmask=0.2,
        tmask=40,
        p_twarp=0.0,
        twarp_strength=0.15,
    ):
        super().__init__()

        self.p_noise = p_noise
        self.noise_rms_frac = noise_rms_frac

        self.p_gain = p_gain
        self.gain_log_std = gain_log_std

        self.p_shift = p_shift
        self.max_shift = int(max_shift)

        self.p_ch_drop = p_ch_drop
        self.ch_drop_rate = ch_drop_rate

        self.p_tmask = p_tmask
        self.tmask = int(tmask)

        self.p_twarp = p_twarp
        self.twarp_strength = twarp_strength

    def _rms(self, x, eps=1e-6):
        return torch.sqrt((x ** 2).mean(dim=-1, keepdim=True) + eps)

    def _time_warp(self, x):
        B, C, T = x.shape
        s = self.twarp_strength
        scale = (1.0 + (2 * torch.rand(B, 1, 1, device=x.device) - 1.0) * s).clamp(0.7, 1.3)

        t = torch.linspace(0, 1, T, device=x.device).view(1, 1, T)
        t_w = (t / scale).clamp(0, 1)
        t_w = t_w.expand(B, 1, T)

        idx = t_w * (T - 1)
        idx0 = torch.floor(idx).long().clamp(0, T - 1)
        idx1 = (idx0 + 1).clamp(0, T - 1)
        w = (idx - idx0.float())

        x0 = x.gather(dim=2, index=idx0.expand(B, C, T))
        x1 = x.gather(dim=2, index=idx1.expand(B, C, T))
        return x0 * (1 - w) + x1 * w

    def forward(self, x, y=None):
        if not self.training:
            return x

        B, C, T = x.shape
        out = x

        if self.p_noise and torch.rand(()) < self.p_noise:
            rms = self._rms(out)
            noise = torch.randn_like(out) * (self.noise_rms_frac * rms)
            out = out + noise

        if self.p_gain and torch.rand(()) < self.p_gain:
            g = torch.exp(self.gain_log_std * torch.randn(B, C, 1, device=out.device, dtype=out.dtype))
            out = out * g

        if self.p_shift and self.max_shift > 0 and torch.rand(()) < self.p_shift:
            shift = int(torch.randint(-self.max_shift, self.max_shift + 1, (1,)).item())
            out = torch.roll(out, shifts=shift, dims=-1)

        if self.p_ch_drop and torch.rand(()) < self.p_ch_drop:
            drop = torch.rand(B, C, 1, device=out.device) < self.ch_drop_rate
            out = out.masked_fill(drop, 0.0)

        if self.p_tmask and 0 < self.tmask < T and torch.rand(()) < self.p_tmask:
            t0 = int(torch.randint(0, T - self.tmask, (1,)).item())
            out = out.clone()
            out[..., t0 : t0 + self.tmask] = 0.0

        if self.p_twarp and torch.rand(()) < self.p_twarp:
            out = self._time_warp(out)

        return out


class SinusoidalPosEnc(nn.Module):
    """Sinusoidal positional encoding for x: (B, T, D). Adds pe and applies dropout."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 10000):
        super().__init__()
        self.dropout = nn.Dropout(dropout) if dropout and dropout > 0 else nn.Identity()

        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32)
            * (-math.log(10000.0) / d_model)
        )

        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)

        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)
        self.pe: torch.Tensor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        T = x.size(1)
        pe = self.pe[:, :T, :]
        x = x + pe
        return self.dropout(x)


class CNNTransformerClassifier(nn.Module):
    def __init__(
        self,
        in_ch,
        n_classes,
        d_model=64,
        n_heads=4,
        ff_dim=256,
        num_layers=2,
        dropout=0.2,
        k_cnn=21,
        stride_cnn=8,
        k1=21,
        k2=51,
        k3=71,
        env_size=101,
    ):
        super().__init__()
        self.augment = EMGAugment()
        self.pre = EMGConvBlock(in_ch, k1=k1, k2=k2, k3=k3, env_size=env_size)
        self.cnn = ChannelCNN(in_ch, d_model, k=k_cnn, stride=stride_cnn, dropout=dropout)
        self.pos = SinusoidalPosEnc(d_model, dropout=dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.cls = nn.Linear(d_model, n_classes)

    def forward(self, x, y=None):
        if self.training:
            x = self.augment(x)

        x = self.pre(x)
        z = self.cnn(x)
        z = z.transpose(1, 2)
        z = self.pos(z)
        z = self.tr(z)
        z = self.norm(z).mean(dim=1)
        logits = self.cls(z)
        return logits
