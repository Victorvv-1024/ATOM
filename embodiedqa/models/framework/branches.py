"""Visual branch bodies of ATOM.

Each body sees a restricted input and no language:
    SingleStreamBody   U_P (point stream) or U_I (image stream)
    JointInputBody     S (both streams)
"""
import torch
import torch.nn as nn


class SingleStreamBody(nn.Module):
    """Stack of pre-norm residual MLP blocks (dim -> 2*dim -> dim, GELU)."""

    def __init__(self, dim, hidden=None, n_blocks=2, dropout=0.1):
        super().__init__()
        hidden = hidden or dim * 2
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, dim),
            ) for _ in range(n_blocks)
        ])

    def forward(self, x):
        # x: [B, Np, D] -> [B, Np, D]
        for blk in self.blocks:
            x = x + blk(x)
        return x


class _CoAttnLayer(nn.Module):
    """Bidirectional cross-attention, per-stream self-attention and FFN,
    all with pre-norm residual connections."""

    def __init__(self, dim, n_heads=8, dropout=0.1):
        super().__init__()
        self.x_p = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.x_i = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.s_p = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.s_i = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.nxp, self.nxi = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.nsp, self.nsi = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.nfp, self.nfi = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ffn_p = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))
        self.ffn_i = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))

    def forward(self, point, image):
        # Both cross-attentions read the same pre-update tensors,
        # so the layer does not depend on the update order.
        p_in, i_in = point, image
        point = point + self.x_p(self.nxp(p_in), i_in, i_in)[0]
        image = image + self.x_i(self.nxi(i_in), p_in, p_in)[0]

        point = point + self.s_p(self.nsp(point), self.nsp(point), self.nsp(point))[0]
        image = image + self.s_i(self.nsi(image), self.nsi(image), self.nsi(image))[0]

        point = point + self.ffn_p(self.nfp(point))
        image = image + self.ffn_i(self.nfi(image))
        return point, image


class JointInputBody(nn.Module):
    """Co-attention over the point and image streams, then a per-point gate:
    H_S = LN(alpha * p + (1 - alpha) * i),  alpha = sigmoid(MLP([p; i]))."""

    def __init__(self, dim, n_layers=2, n_heads=8, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            _CoAttnLayer(dim, n_heads, dropout) for _ in range(n_layers)
        ])
        self.gate = nn.Sequential(
            nn.Linear(2 * dim, dim // 4), nn.GELU(), nn.Linear(dim // 4, dim))
        self.fuse_norm = nn.LayerNorm(dim)

    def forward(self, point, image):
        # point, image: [B, Np, D] (row k of both is the same seed point)
        p, i = point, image
        for layer in self.layers:
            p, i = layer(p, i)
        alpha = torch.sigmoid(self.gate(torch.cat([p, i], dim=-1)))
        return self.fuse_norm(alpha * p + (1 - alpha) * i)
