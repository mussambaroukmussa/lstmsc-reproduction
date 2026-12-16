"""LSTM-SC (Ullah et al., PeerJ CS 2023) re-implemented in PyTorch.

Matches the authors' released Keras notebook (13_Final_multistep_AEP-proposed):
2 x LSTM(48) -> Inception/split-conv module 2a (32 | 32->64 | 8->32)
             -> module 3a (64 | 64->128 | 16->64) -> Flatten -> tanh -> Dropout(0.2)
             -> Dense(H, sigmoid).  Conv blocks: Conv1D('same') -> BatchNorm -> SELU,
L2 = 5e-4 on conv kernels (added to the loss, as Keras does).
"""
import torch, torch.nn as nn


class ConvBNSELU(nn.Module):
    def __init__(self, cin, cout, k):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, k, padding=k // 2)
        # Keras BatchNormalization defaults: momentum 0.99, eps 1e-3
        self.bn = nn.BatchNorm1d(cout, eps=1e-3, momentum=0.01)
        self.act = nn.SELU()
        nn.init.xavier_uniform_(self.conv.weight); nn.init.zeros_(self.conv.bias)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class SplitConv(nn.Module):
    """Inception-style split convolution: parallel 1x1, 1x1->3x3, 1x1->5x5 paths."""
    def __init__(self, cin, n1, n3r, n3, n5r, n5):
        super().__init__()
        self.p1 = ConvBNSELU(cin, n1, 1)
        self.p2 = nn.Sequential(ConvBNSELU(cin, n3r, 1), ConvBNSELU(n3r, n3, 3))
        self.p3 = nn.Sequential(ConvBNSELU(cin, n5r, 1), ConvBNSELU(n5r, n5, 5))
        self.cout = n1 + n3 + n5

    def forward(self, x):
        return torch.cat([self.p1(x), self.p2(x), self.p3(x)], dim=1)


def _keras_lstm_init(lstm):
    for name, p in lstm.named_parameters():
        if 'weight_ih' in name: nn.init.xavier_uniform_(p)
        elif 'weight_hh' in name: nn.init.orthogonal_(p)
        elif 'bias_ih' in name:
            nn.init.zeros_(p); h = p.shape[0] // 4; p.data[h:2 * h] = 1.0  # unit_forget_bias
        elif 'bias_hh' in name: nn.init.zeros_(p)


class LSTMSC(nn.Module):
    def __init__(self, n_features, horizon=24, time_steps=24, units=48, use_sc=True, dropout=0.2):
        super().__init__()
        self.lstm1 = nn.LSTM(n_features, units, batch_first=True)
        self.lstm2 = nn.LSTM(units, units, batch_first=True)
        _keras_lstm_init(self.lstm1); _keras_lstm_init(self.lstm2)
        self.use_sc = use_sc
        if use_sc:
            self.sc1 = SplitConv(units, 32, 32, 64, 8, 32)       # -> 128 channels
            self.sc2 = SplitConv(self.sc1.cout, 64, 64, 128, 16, 64)  # -> 256 channels
            flat = time_steps * self.sc2.cout                   # 24*256 = 6144
        else:
            flat = time_steps * units
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(flat, horizon)
        nn.init.xavier_uniform_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, x):                      # x: (B, T, F)
        h, _ = self.lstm1(x)
        h, _ = self.lstm2(h)
        if self.use_sc:
            h = h.transpose(1, 2)              # (B, C, T) for Conv1d
            h = self.sc2(self.sc1(h))
            h = h.transpose(1, 2)              # back to (B, T, C), flatten like Keras
        z = torch.tanh(h.reshape(h.shape[0], -1))
        return torch.sigmoid(self.out(self.drop(z)))

    def l2_penalty(self):
        return sum((m.weight ** 2).sum() for m in self.modules() if isinstance(m, nn.Conv1d))
