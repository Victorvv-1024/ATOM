import torch
import torch.nn.functional as F


def divergence_loss(branch_logits: torch.Tensor) -> torch.Tensor:
    """L_div: mean squared cosine between every pair of class-centered
    visual-branch logit vectors, averaged over the batch.

    branch_logits: [B, K, C] (K visual branches, C answer classes)
    """
    a = branch_logits - branch_logits.mean(dim=-1, keepdim=True)  # center over classes
    a = F.normalize(a, dim=-1)
    cos = torch.einsum('bkc,blc->bkl', a, a)
    K = a.shape[1]
    off = cos.pow(2) * (1 - torch.eye(K, device=a.device))  # exclude i == j
    return off.sum(dim=(1, 2)).mean() / (K * (K - 1))
