"""ATOM answer head: question-guided visual pooling (QGV) and a classifier
per visual branch, plus a text-only language-prior branch. Branch logits are
summed:

    z_f = z_lang + z_UP + z_UI + z_S,    p = softmax(z_f)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.model import BaseModule

from embodiedqa.registry import MODELS
from embodiedqa.models.common import AttFlat

eps = 1e-6


class QGVPooler(nn.Module):
    """Question tokens attend over one branch's visual tokens; AttFlat then
    pools the attended tokens. No language residual is added, so the output
    is computed from the branch's visual features only."""

    def __init__(self, dim: int, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.ffn_norm = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
        )
        self.attflat = AttFlat(dim, dim // 2, 1, dim, dropout)

    def forward(self, visual, lang_feats, lang_mask):
        # visual: [B, Np, D], lang_feats: [B, Lq, D], lang_mask: [B, 1, 1, Lq] (True = valid)
        q = self.norm_q(lang_feats)
        kv = self.norm_kv(visual)
        attended, _ = self.cross(q, kv, kv, need_weights=False)  # [B, Lq, D]
        attended = attended + self.ffn(self.ffn_norm(attended))
        return self.attflat(attended, lang_mask)  # [B, D]


@MODELS.register_module()
class ATOMHead(BaseModule):
    """
    Args:
        branch_names: visual branches, e.g. ['U_P', 'U_I', 'S'].
        alpha_lang: weight of the auxiliary cross-entropy on z_lang.
        use_lang_prior: build the language-prior branch (False for the
            ablation without z_lang).
        eval_drop_lang: at test time, predict from the visual branches only.
    """

    def __init__(self,
                 branch_names=('U_P', 'U_I', 'S'),
                 num_classes: int = 706,
                 in_channels: int = 768,
                 hidden_channels: int = 768,
                 dropout: float = 0.3,
                 n_qgv_heads: int = 8,
                 qgv_dropout: float = 0.1,
                 alpha_lang: float = 0.3,
                 use_lang_prior: bool = True,
                 eval_drop_lang: bool = False):
        super().__init__()
        self.branch_names = list(branch_names)
        self.num_classes = num_classes
        self.alpha_lang = alpha_lang
        self.use_lang_prior = use_lang_prior
        self.eval_drop_lang = eval_drop_lang

        def _clf():
            # Two-layer classifier: W2 GELU(LN(W1 x)).
            return nn.Sequential(
                nn.Linear(in_channels, hidden_channels),
                nn.LayerNorm(hidden_channels),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_channels, num_classes),
            )

        self.qgv = nn.ModuleDict({
            n: QGVPooler(in_channels, n_qgv_heads, qgv_dropout) for n in self.branch_names})
        self.clf = nn.ModuleDict({n: _clf() for n in self.branch_names})
        if use_lang_prior:
            self.lang_clf = _clf()

    def forward(self, branch_feats, lang_feats, lang_mask, q_global, branch_mask=None):
        """
        branch_feats: {name: [B, Np, D]}
        q_global:     [B, D] mean-pooled question feature
        branch_mask:  optional [B, K] or [K]; 0 zeroes a branch's logits
                      (inference-time drop-branch readout)
        """
        z = {n: self.clf[n](self.qgv[n](branch_feats[n], lang_feats, lang_mask))
             for n in self.branch_names}

        if branch_mask is not None:
            if branch_mask.dim() == 1:
                branch_mask = branch_mask.unsqueeze(0)
            for k, n in enumerate(self.branch_names):
                z[n] = z[n] * branch_mask[:, k:k + 1].to(z[n].dtype)

        z_vis = sum(z.values())
        if self.use_lang_prior:
            # Stop-gradient: the prior loss does not update the shared text encoder.
            z_lang = self.lang_clf(q_global.detach())
        else:
            z_lang = torch.zeros_like(z_vis)
        z_f = z_lang + z_vis
        return dict(branch_logits=z, z_lang=z_lang, z_vis=z_vis, z_f=z_f)

    def loss(self, out, batch_data_samples):
        """CE(z_f) + alpha_lang * CE(z_lang); CE over the set of accepted answers."""
        g = torch.stack([ds.gt_answer.answer_labels for ds in batch_data_samples]
                        ).float().to(out['z_f'].device)  # [B, C] multi-hot
        loss = self._set_ce(out['z_f'], g)
        logs = {}
        if self.use_lang_prior:
            loss_lang = self._set_ce(out['z_lang'], g)
            loss = loss + self.alpha_lang * loss_lang
            logs['L_lang'] = loss_lang.detach()  # logged, not optimized
        return loss, logs

    def predict(self, out):
        return F.softmax(out['z_vis'] if self.eval_drop_lang else out['z_f'], dim=1)

    @staticmethod
    def _set_ce(logits, g):
        # -log of the probability mass on the accepted answers;
        # equal to the standard cross-entropy when one answer is accepted.
        p = F.softmax(logits, dim=1)
        return -((p * g).sum(1) + eps).log().mean()
