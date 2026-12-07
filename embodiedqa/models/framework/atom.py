"""ATOM: additive branch logits for situated 3D question answering.

    sources   point stream  F3D: PointNet++ seed features        [B, Np, D]
              image stream  F2D: frozen Swin-B features sampled
                                  at the same seed points        [B, Np, D]
              question      SBERT tokens of (situation + question) [B, Lq, D]
    branches  U_P <- F3D,  U_I <- F2D,  S <- (F3D, F2D)
    head      z_f = z_lang + z_UP + z_UI + z_S
"""
from typing import List, Optional, Union

import torch
import torch.nn as nn
from mmengine.model import BaseModel

from embodiedqa.models.layers.fusion_layers.point_fusion import \
    batch_point_sample_in_visible
from embodiedqa.models.losses.divergence import divergence_loss
from embodiedqa.registry import MODELS
from embodiedqa.structures.bbox_3d import get_proj_mat_by_coord_type
from embodiedqa.utils import ConfigType, OptConfigType
from embodiedqa.utils.typing_config import ForwardResults
from .branches import JointInputBody, SingleStreamBody


@MODELS.register_module()
class ATOM(BaseModel):

    def __init__(self,
                 backbone: ConfigType,
                 backbone_text: ConfigType,
                 backbone_lidar: ConfigType,
                 head: ConfigType,
                 branch_cfg: dict = None,
                 fusion_dim: int = 768,
                 voxel_size: float = 0.01,
                 text_max_length: int = 512,
                 coord_type: str = 'DEPTH',
                 lambda_div: float = 0.0,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptConfigType = None):
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)

        # Encoders
        self.backbone_lidar = MODELS.build(backbone_lidar)  # PointNet++
        self.backbone = MODELS.build(backbone)              # Swin-B (frozen)
        self.text_encoder = MODELS.build(backbone_text)     # SBERT
        self.tokenizer = self.text_encoder.get_tokenizer()

        self.fusion_dim = fusion_dim
        self.text_max_length = text_max_length
        self.coord_type = coord_type
        self.voxel_size = voxel_size
        self.lambda_div = lambda_div
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        # Projections into the shared D-dimensional space
        self.text_feat_map = nn.Sequential(
            nn.Linear(self.text_encoder.config.hidden_size, fusion_dim), nn.LayerNorm(fusion_dim))
        point_dim = self.backbone_lidar.fp_channels[-1][-1]
        self.point_proj = nn.Sequential(nn.Linear(point_dim, fusion_dim), nn.LayerNorm(fusion_dim))
        image_dim = self.backbone.out_channels[-1]
        self.img_proj = nn.Sequential(nn.Linear(image_dim, fusion_dim), nn.LayerNorm(fusion_dim))

        # Visual branch bodies (U_P, U_I, S)
        cfg = branch_cfg or {}
        n_blocks = cfg.get('u_n_blocks', 2)
        self.body_up = SingleStreamBody(fusion_dim, n_blocks=n_blocks)  # U_P
        self.body_ui = SingleStreamBody(fusion_dim, n_blocks=n_blocks)  # U_I
        self.body_s = JointInputBody(                                # S
            fusion_dim, n_layers=cfg.get('s_n_layers', 2), n_heads=cfg.get('s_n_heads', 8))

        self.branch_head = MODELS.build(head)

    def extract_text_feat(self, batch_data_samples):
        questions = [ds.question for ds in batch_data_samples]
        device = next(self.parameters()).device
        tok = self.tokenizer.batch_encode_plus(
            questions, padding='longest', max_length=self.text_max_length,
            truncation=True, return_tensors='pt').to(device)
        feats = self.text_feat_map(self.text_encoder(**tok).last_hidden_state)  # [B, Lq, D]
        mask = tok.attention_mask.bool()                                        # [B, Lq]
        q_global = (feats * mask.unsqueeze(2)).sum(1) / mask.sum(1, keepdim=True)
        return feats, mask, q_global

    def extract_image_stream(self, img, seed_xyz, batch_data_samples):
        """Image features at the seed points: each point is projected into every
        view, depth-occluded projections are discarded, the nearest feature is
        taken, and features are averaged over the views in which the point is
        visible (zero if it is visible in none). Parameter-free and
        question-agnostic."""
        B = img.shape[0]
        if img.dim() > 4:  # [B, V, 3, H, W]
            img = img.reshape([-1] + list(img.shape)[2:]).contiguous()
            maps = self.backbone(img)['layer_outputs'][-1]
            maps = maps.reshape([B, -1] + list(maps.shape)[1:])  # [B, V, C, h, w]
        else:
            maps = self.backbone(img)['layer_outputs'][-1]

        out = []
        for b, ds in enumerate(batch_data_samples):
            meta = ds.metainfo
            proj_mat = get_proj_mat_by_coord_type(meta, self.coord_type)
            proj = torch.stack([
                img.new_tensor(K) @ img.new_tensor(E)
                for K, E in zip(proj_mat['intrinsic'], proj_mat['extrinsic'])])
            out.append(batch_point_sample_in_visible(
                meta,
                img_features=maps[b],
                points=seed_xyz[b],
                views_points=ds.views_points,
                voxel_size=self.voxel_size,
                proj_mat=proj,
                coord_type=self.coord_type,
                img_scale_factor=(img.new_tensor(meta['scale_factor'][:2])
                                  if 'scale_factor' in meta else 1),
                img_crop_offset=(img.new_tensor(meta['img_crop_offset'])
                                 if 'img_crop_offset' in meta else 0),
                img_flip=meta.get('flip', False),
                img_pad_shape=img.shape[-2:],
                img_shape=meta['img_shape'][:2],
                aligned=False))  # nearest-neighbor sampling
        return torch.stack(out)  # [B, Np, C_img]

    def extract_sources(self, batch_inputs_dict, batch_data_samples):
        lang_feats, lang_mask, q_global = self.extract_text_feat(batch_data_samples)

        feat_dict = self.backbone_lidar(torch.stack(batch_inputs_dict['points']))
        seed_xyz = feat_dict['fp_xyz'][-1]                                    # [B, Np, 3]
        point_feats = feat_dict['fp_features'][-1].transpose(1, 2).contiguous()
        point_repr = self.point_proj(point_feats)                            # F3D

        image_repr = self.img_proj(self.extract_image_stream(
            batch_inputs_dict['imgs'], seed_xyz, batch_data_samples))        # F2D

        return dict(point_repr=point_repr, image_repr=image_repr,
                    lang_feats=lang_feats, lang_mask=lang_mask, q_global=q_global)

    def run_branches(self, src, branch_mask=None):
        p, i = src['point_repr'], src['image_repr']
        branch_feats = {
            'U_P': self.body_up(p),
            'U_I': self.body_ui(i),
            'S': self.body_s(p, i),
        }
        return self.branch_head(branch_feats, src['lang_feats'],
                                src['lang_mask'][:, None, None, :], src['q_global'],
                                branch_mask=branch_mask)

    def loss(self, batch_inputs_dict, batch_data_samples, **kwargs):
        src = self.extract_sources(batch_inputs_dict, batch_data_samples)
        out = self.run_branches(src)
        loss_qa, logs = self.branch_head.loss(out, batch_data_samples)
        losses = dict(loss_qa=loss_qa)
        if self.lambda_div > 0:
            z = torch.stack([out['branch_logits'][n] for n in self.branch_head.branch_names], dim=1)
            losses['loss_div'] = self.lambda_div * divergence_loss(z)
        losses.update(logs)
        return losses

    def predict(self, batch_inputs_dict, batch_data_samples, branch_mask=None, **kwargs):
        src = self.extract_sources(batch_inputs_dict, batch_data_samples)
        out = self.run_branches(src, branch_mask=branch_mask)
        scores = self.branch_head.predict(out)
        for b, ds in enumerate(batch_data_samples):
            ds.pred_scores = scores[b]
            # Per-branch readouts: the logits are additive, so z_f decomposes exactly.
            ds.branch_logits = {n: out['branch_logits'][n][b].detach()
                                for n in self.branch_head.branch_names}
            ds.lang_logits = out['z_lang'][b].detach()
        return batch_data_samples

    def forward(self, inputs: Union[dict, List[dict]],
                data_samples: Optional[List] = None,
                mode: str = 'tensor', **kwargs) -> ForwardResults:
        if mode == 'loss':
            return self.loss(inputs, data_samples, **kwargs)
        if mode == 'predict':
            return self.predict(inputs, data_samples, **kwargs)
        raise RuntimeError(f'Invalid mode "{mode}". Only loss/predict supported.')
