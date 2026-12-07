# Copyright (c) OpenMMLab and OpenRobotLab. All rights reserved.
from functools import partial
from typing import Tuple

import torch
from torch import Tensor
from torch.nn import functional as F

from embodiedqa.structures.bbox_3d import batch_points_cam2img
from embodiedqa.structures.points import get_points_type


def get_visible_valid_points(points_depth, views_points, voxel_size, proj_mat,
                             insensitivity=1.0):
    """Mask of projections that are not occluded: a point is kept in a view
    if its depth does not exceed the depth of that view's own points."""
    if views_points.shape[-1] == 6:
        views_points = views_points[:, :, :3]
    views_points = views_points.to(points_depth.device)
    proj_pts = batch_points_cam2img(views_points, proj_mat, with_depth=True)
    views_depths = proj_pts[..., 2]  # V, M
    max_depths = views_depths.max(1, keepdim=True)[0] + insensitivity * voxel_size
    return (0 < points_depth) & (points_depth <= max_depths)  # V, N


def apply_3d_transformation(pcd: Tensor,
                            coord_type: str,
                            img_meta: dict,
                            reverse: bool = False) -> Tensor:
    """Apply transformation to input point cloud.

    Args:
        pcd (Tensor): The point cloud to be transformed.
        coord_type (str): 'DEPTH' or 'CAMERA' or 'LIDAR'.
        img_meta(dict): Meta info regarding data transformation.
        reverse (bool): Reversed transformation or not. Defaults to False.

    Note:
        The elements in img_meta['transformation_3d_flow']:

            - "T" stands for translation;
            - "S" stands for scale;
            - "R" stands for rotation;
            - "HF" stands for horizontal flip;
            - "VF" stands for vertical flip.

    Returns:
        Tensor: The transformed point cloud.
    """

    dtype = pcd.dtype
    device = pcd.device

    pcd_rotate_mat = (torch.tensor(img_meta['pcd_rotation'],
                                   dtype=dtype,
                                   device=device) if 'pcd_rotation' in img_meta
                      else torch.eye(3, dtype=dtype, device=device))

    pcd_scale_factor = (img_meta['pcd_scale_factor']
                        if 'pcd_scale_factor' in img_meta else 1.)

    pcd_trans_factor = (torch.tensor(
        img_meta['pcd_trans'], dtype=dtype, device=device)
                        if 'pcd_trans' in img_meta else torch.zeros(
                            (3), dtype=dtype, device=device))

    pcd_horizontal_flip = img_meta[
        'pcd_horizontal_flip'] if 'pcd_horizontal_flip' in \
        img_meta else False

    pcd_vertical_flip = img_meta[
        'pcd_vertical_flip'] if 'pcd_vertical_flip' in \
        img_meta else False

    flow = img_meta['transformation_3d_flow'] \
        if 'transformation_3d_flow' in img_meta else []

    pcd = pcd.clone()  # prevent inplace modification
    pcd = get_points_type(coord_type)(pcd)

    horizontal_flip_func = partial(pcd.flip, bev_direction='horizontal') \
        if pcd_horizontal_flip else lambda: None
    vertical_flip_func = partial(pcd.flip, bev_direction='vertical') \
        if pcd_vertical_flip else lambda: None
    if reverse:
        scale_func = partial(pcd.scale, scale_factor=1.0 / pcd_scale_factor)
        translate_func = partial(pcd.translate, trans_vector=-pcd_trans_factor)
        # pcd_rotate_mat @ pcd_rotate_mat.inverse() is not
        # exactly an identity matrix
        # use angle to create the inverse rot matrix neither.
        rotate_func = partial(pcd.rotate, rotation=pcd_rotate_mat.inverse())

        # reverse the pipeline
        flow = flow[::-1]
    else:
        scale_func = partial(pcd.scale, scale_factor=pcd_scale_factor)
        translate_func = partial(pcd.translate, trans_vector=pcd_trans_factor)
        rotate_func = partial(pcd.rotate, rotation=pcd_rotate_mat)

    flow_mapping = {
        'T': translate_func,
        'S': scale_func,
        'R': rotate_func,
        'HF': horizontal_flip_func,
        'VF': vertical_flip_func
    }
    for op in flow:
        assert op in flow_mapping, f'This 3D data '\
            f'transformation op ({op}) is not supported'
        func = flow_mapping[op]
        func()

    return pcd.coord



def batch_point_sample_in_visible(img_meta: dict,
                                  img_features: Tensor,
                                  points: Tensor,
                                  proj_mat: Tensor,
                                  views_points: Tensor,
                                  voxel_size: float,
                                  coord_type: str,
                                  img_scale_factor: Tensor,
                                  img_crop_offset: Tensor,
                                  img_flip: bool,
                                  img_pad_shape: Tuple[int],
                                  img_shape: Tuple[int],
                                  aligned: bool = True,
                                  padding_mode: str = 'zeros',
                                  align_corners: bool = True) -> Tensor:
    """Sample multi-view image features at 3D points.

    Each point is projected into every view. Projections outside the image
    or occluded in that view are discarded, and the remaining features are
    averaged over views (zero if the point is visible in none).

    Args:
        img_meta (dict): Meta info.
        img_features (Tensor): V x C x H x W image features.
        points (Tensor): N x 3 point cloud.
        proj_mat (Tensor): V x 4 x 4 projection matrices.
        views_points (Tensor): V x M x 3(6) points back-projected from the
            depth map of each view, used for the occlusion test.
        voxel_size (float): Depth tolerance of the occlusion test.
        coord_type (str): 'DEPTH' or 'CAMERA' or 'LIDAR'.
        img_scale_factor (Tensor): Scale factor (w_scale, h_scale).
        img_crop_offset (Tensor): Crop offset (w_offset, h_offset).
        img_flip (bool): Whether the image is flipped.
        img_pad_shape (Tuple[int]): h & w after padding.
        img_shape (Tuple[int]): h & w before padding, after scaling.
        aligned (bool): Bilinear (True) or nearest (False) sampling.
        padding_mode (str): Padding mode of ``grid_sample``.
        align_corners (bool): ``align_corners`` of ``grid_sample``.

    Returns:
        Tensor: N x C image features.
    """
    points = apply_3d_transformation(points, coord_type, img_meta, reverse=True)
    points = points.repeat(proj_mat.shape[0], 1, 1)

    proj_pts = batch_points_cam2img(points, proj_mat, with_depth=True)
    depths = proj_pts[..., 2]
    # image transformation: scale -> crop -> flip
    img_coors = proj_pts[..., :2] * img_scale_factor  # V x N x 2
    img_coors -= img_crop_offset
    coor_x, coor_y = torch.split(img_coors, 1, dim=2)  # each V x N x 1
    if img_flip:
        coor_x = img_shape[1] - coor_x

    h, w = img_pad_shape
    grid = torch.cat([coor_x / w * 2 - 1, coor_y / h * 2 - 1],
                     dim=2).unsqueeze(1)  # V x 1 x N x 2
    point_features = F.grid_sample(
        img_features,
        grid,
        mode='bilinear' if aligned else 'nearest',
        padding_mode=padding_mode,
        align_corners=align_corners).squeeze(2)  # V x C x N

    visible = get_visible_valid_points(depths, views_points, voxel_size, proj_mat)
    valid = (coor_x.squeeze(2) < w) & (coor_x.squeeze(2) > 0) & (
        coor_y.squeeze(2) < h) & (coor_y.squeeze(2) > 0) & (depths > 0)
    valid = valid & visible  # V x N
    point_features = point_features * valid.float().unsqueeze(1)

    valid_num = valid.sum(dim=0)  # N
    features = point_features.sum(dim=0).t()  # N x C
    features /= torch.clamp(valid_num[:, None], min=1)
    features[valid_num == 0, :] = 0.
    return features
