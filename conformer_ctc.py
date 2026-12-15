import math
import re
from collections.abc import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F


BLANK_ID = 0
SYMBOLS = ("<blank>", *"abcdefghijklmnopqrstuvwxyz ")
CHAR_TO_ID = {char: i for i, char in enumerate(SYMBOLS) if i != BLANK_ID}


def encode_text(text: str) -> list[int]:
    """clean and encode text"""
    text = re.sub(r"[^a-z\s]", "", text.lower())
    return [CHAR_TO_ID[char] for char in " ".join(text.split())]


def padding_mask(lengths: Tensor, steps: int) -> Tensor:
    return torch.arange(steps, device=lengths.device)[None, :] >= lengths[:, None]


def normalize_features(features: Tensor, lengths: Tensor) -> Tensor:
    """normalize valid frames"""
    mask = padding_mask(lengths, features.size(1)).unsqueeze(-1)
    values = features.float().masked_fill(mask, 0)
    count = lengths[:, None, None]
    mean = values.sum(dim=1, keepdim=True) / count
    centered = (values - mean).masked_fill(mask, 0)
    variance = centered.square().sum(dim=1, keepdim=True) / count
    return (centered * torch.rsqrt(variance + 1e-5)).to(features.dtype)


class ConvSubsampling(nn.Module):
    """downsample time and frequency"""

    def __init__(self, n_mels: int, model_dim: int):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
        ])
        reduced_mels = (n_mels + 3) // 4
        self.projection = nn.Linear(32 * reduced_mels, model_dim)

    def forward(self, features: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        x = features.unsqueeze(1)
        for conv in self.convs:
            x = F.relu(conv(x))
            lengths = (lengths + 1) // 2
            mask = padding_mask(lengths, x.size(2))
            x = x.masked_fill(mask[:, None, :, None], 0)
        x = x.transpose(1, 2).flatten(2)
        return self.projection(x), lengths


def sinusoidal_positions(x: Tensor) -> Tensor:
    steps, width = x.shape[1:]
    positions = torch.arange(steps, device=x.device, dtype=torch.float32)
    pairs = torch.arange(0, width, 2, device=x.device, dtype=torch.float32)
    angles = positions[:, None] * torch.exp(-math.log(10000.0) * pairs / width)
    encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
    return encoding[:, :width].to(x.dtype)


def feed_forward(width: int, hidden: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(width),
        nn.Linear(width, hidden),
        nn.SiLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden, width),
        nn.Dropout(dropout),
    )


class ConvolutionModule(nn.Module):
    def __init__(self, width: int, kernel_size: int, dropout: float):
        super().__init__()
        self.input_norm = nn.LayerNorm(width)
        self.expand = nn.Conv1d(width, 2 * width, kernel_size=1)
        self.depthwise = nn.Conv1d(
            width, width, kernel_size, padding=kernel_size // 2, groups=width
        )
        self.channel_norm = nn.LayerNorm(width)
        self.project = nn.Conv1d(width, width, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        x = self.input_norm(x).transpose(1, 2)
        x = F.glu(self.expand(x), dim=1)
        x = self.depthwise(x.masked_fill(mask[:, None, :], 0))
        x = F.silu(self.channel_norm(x.transpose(1, 2)))
        x = self.project(x.transpose(1, 2)).transpose(1, 2)
        return self.dropout(x)


class ConformerBlock(nn.Module):
    def __init__(self, width: int, heads: int, hidden: int, kernel: int, dropout: float):
        super().__init__()
        self.first_ff = feed_forward(width, hidden, dropout)
        self.attention_norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.attention_dropout = nn.Dropout(dropout)
        self.convolution = ConvolutionModule(width, kernel, dropout)
        self.second_ff = feed_forward(width, hidden, dropout)
        self.output_norm = nn.LayerNorm(width)

    def forward(self, x: Tensor, mask: Tensor) -> Tensor:
        x = x + 0.5 * self.first_ff(x)
        query = self.attention_norm(x)
        attended, _ = self.attention(query, query, query, key_padding_mask=mask, need_weights=False)
        x = x + self.attention_dropout(attended)
        x = x + self.convolution(x, mask)
        x = x + 0.5 * self.second_ff(x)
        return self.output_norm(x).masked_fill(mask.unsqueeze(-1), 0)


class ConformerCTC(nn.Module):
    def __init__(
        self,
        n_mels: int = 80,
        model_dim: int = 128,
        num_layers: int = 8,
        num_heads: int = 4,
        ff_dim: int = 512,
        kernel_size: int = 31,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.subsampling = ConvSubsampling(n_mels, model_dim)
        self.input_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            ConformerBlock(model_dim, num_heads, ff_dim, kernel_size, dropout)
            for _ in range(num_layers)
        ])
        self.classifier = nn.Linear(model_dim, len(SYMBOLS))

    def forward(self, features: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        """score right padded frames"""
        lengths = lengths.to(device=features.device, dtype=torch.long)

        x = normalize_features(features, lengths)
        x, lengths = self.subsampling(x, lengths)
        mask = padding_mask(lengths, x.size(1))
        x = self.input_dropout(x + sinusoidal_positions(x))
        for block in self.blocks:
            x = block(x, mask)
        return F.log_softmax(self.classifier(x), dim=-1, dtype=torch.float32), lengths


def ctc_loss(log_probs: Tensor, output_lengths: Tensor, transcripts: Sequence[str]) -> Tensor:
    targets = [encode_text(text) for text in transcripts]
    flat_targets = [token for target in targets for token in target]
    return F.ctc_loss(
        log_probs.transpose(0, 1),
        torch.tensor(flat_targets, dtype=torch.long, device=log_probs.device),
        output_lengths,
        torch.tensor([len(target) for target in targets], dtype=torch.long),
        blank=BLANK_ID,
    )


@torch.no_grad()
def greedy_decode(log_probs: Tensor, output_lengths: Tensor) -> list[str]:
    """merge repeats drop blanks"""
    predictions = log_probs.argmax(dim=-1)
    texts = []
    for path, length in zip(predictions, output_lengths.tolist()):
        tokens = path[:length].unique_consecutive().tolist()
        texts.append("".join(SYMBOLS[token] for token in tokens if token != BLANK_ID))
    return texts
