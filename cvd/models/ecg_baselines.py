"""ECG baselines. Input [batch, steps, leads], output logits [batch, n_out]. The CNN-BiLSTM is in gat_bilstm.py."""
import torch
from torch import nn


class Block(nn.Module):
    def __init__(self, width, stride):
        super().__init__()
        conv = lambda k, s: nn.Conv1d(width, width, k, s, padding=k // 2, bias=False)
        self.main = nn.Sequential(conv(5, stride), nn.BatchNorm1d(width), nn.ReLU(), conv(3, 1), nn.BatchNorm1d(width))
        self.skip = nn.Identity() if stride == 1 else nn.Sequential(conv(1, stride), nn.BatchNorm1d(width))

    def forward(self, x):
        return torch.relu(self.main(x) + self.skip(x))


class ResNet1dWang(nn.Module):
    """`resnet1d_wang` of the public PTB-XL benchmark (Strodthoff et al.; github.com/helme/ecg_ptbxl_benchmarking), written
    again without fastai: stem 7 x 128, three residual blocks, average and maximum pooling, dense head 256 -> 128 -> output.
    """

    def __init__(self, n_out, leads=12, width=128):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(leads, width, 7, padding=3, bias=False), nn.BatchNorm1d(width), nn.ReLU(),
                                  Block(width, 1), Block(width, 2), Block(width, 2))
        self.head = nn.Sequential(nn.BatchNorm1d(2 * width), nn.Dropout(0.25), nn.Linear(2 * width, 128), nn.ReLU(),
                                  nn.BatchNorm1d(128), nn.Dropout(0.5), nn.Linear(128, n_out))
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        h = self.body(x.transpose(1, 2))
        return self.head(torch.cat([h.amax(2), h.mean(2)], 1))


class ECGTransformer(nn.Module):
    """Small encoder: 40 patches of 50 ms, 4 layers, 8 heads, width 128, learned positions, mean over the patches.

    There is no single published transformer for 2-second windows. The sizes are fixed here in advance and are not tuned.
    """

    def __init__(self, n_out, leads=12, steps=200, patch=5, width=128, dropout=0.1):
        super().__init__()
        self.patch = nn.Conv1d(leads, width, patch, patch)
        self.position = nn.Parameter(0.02 * torch.randn(1, steps // patch, width))
        layer = nn.TransformerEncoderLayer(width, 8, 4 * width, dropout, "gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 4, nn.LayerNorm(width), enable_nested_tensor=False)
        self.out = nn.Linear(width, n_out)

    def forward(self, x):
        return self.out(self.encoder(self.patch(x.transpose(1, 2)).transpose(1, 2) + self.position).mean(1))
