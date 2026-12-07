_base_ = ['./default_runtime.py']

n_points = 40000
voxel_size = 0.01
use_color = True
use_clean_global_points = True

backend_args = None
if use_color:
    backbone_lidar_inchannels = 6
else:
    backbone_lidar_inchannels = 3
classes = ('cabinet', 'bed', 'chair', 'sofa', 'table', 'door',
           'window', 'bookshelf', 'picture', 'counter', 'desk', 'curtain',
           'refrigerator', 'shower curtain', 'toilet', 'sink', 'bathtub', 'others')
model = dict(
    type='ATOM',
    voxel_size=voxel_size,
    data_preprocessor=dict(type='Det3DDataPreprocessor',
                           use_imagenet_default_mean_std=True,
                           mean=[123.675, 116.28, 103.53],
                           std=[58.394, 57.12, 57.375],
                           bgr_to_rgb=True,
                           pad_size_divisor=32,
                           furthest_point_sample=True,
                           num_points=n_points),
    backbone=dict(type='SwinModelWrapper',
                  name='microsoft/swin-base-patch4-window7-224-in22k',
                  out_channels=[1024],
                  add_map=True,
                  frozen=True),
    backbone_text=dict(type='TextModelWrapper',
                       name='sentence-transformers/all-mpnet-base-v2',
                       frozen=False),
    backbone_lidar=dict(
        type='PointNet2SASSG',
        in_channels=backbone_lidar_inchannels,
        num_points=(2048, 1024, 512, 256),
        radius=(0.2, 0.4, 0.8, 1.2),
        num_samples=(64, 32, 16, 16),
        sa_channels=((64, 64, 128), (128, 128, 256), (128, 128, 256),
                     (128, 128, 256)),
        fp_channels=((256, 256), (256, 256)),
        norm_cfg=dict(type='BN2d'),
        sa_cfg=dict(type='PointSAModule', pool_mod='max', use_xyz=True,
                    normalize_xyz=True),
        frozen=False),
    text_max_length=512,
    fusion_dim=768,
    coord_type='DEPTH',
    branch_cfg=dict(u_n_blocks=2, s_n_layers=2, s_n_heads=8),
    head=dict(type='ATOMHead',
              branch_names=['U_P', 'U_I', 'S'],
              num_classes=706,
              in_channels=768,
              hidden_channels=768,
              dropout=0.3,
              n_qgv_heads=8,
              qgv_dropout=0.1,
              alpha_lang=0.3),
    lambda_div=0.02)

dataset_type = 'MultiViewSQADataset'
data_root = 'data'

train_pipeline = [
    dict(type='LoadAnnotations3D', with_answer_labels=True, with_situation_label=True),
    dict(type='MultiViewPipeline',
         n_images=20,
         transforms=[
             dict(type='LoadImageFromFile', backend_args=backend_args),
             dict(type='LoadDepthFromFile', backend_args=backend_args),
             dict(type='ConvertRGBDToPoints', coord_type='CAMERA', use_color=~use_clean_global_points & use_color),
             dict(type='PointSample', num_points=n_points // 10),
             dict(type='Resize', scale=(224, 224), keep_ratio=False)
         ]),
    dict(type='AggregateMultiViewPoints', coord_type='DEPTH', save_views_points=True, use_clean_global_points=use_clean_global_points, use_color=use_color),
    dict(type='PointSample', num_points=n_points),
    dict(type='GlobalRotScaleTrans',
         rot_range=[-0.087266, 0.087266],
         scale_ratio_range=[.9, 1.1],
         translation_std=[.1, .1, .1],
         shift_height=False),
    dict(type='Pack3DDetInputs',
         keys=['img', 'points', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_answer_labels', 'situation_label'])
]
test_pipeline = [
    dict(type='LoadAnnotations3D', with_answer_labels=True, with_situation_label=True),
    dict(type='MultiViewPipeline',
         n_images=20,
         ordered=True,
         transforms=[
             dict(type='LoadImageFromFile', backend_args=backend_args),
             dict(type='LoadDepthFromFile', backend_args=backend_args),
             dict(type='ConvertRGBDToPoints', coord_type='CAMERA', use_color=~use_clean_global_points & use_color),
             dict(type='PointSample', num_points=n_points // 10),
             dict(type='Resize', scale=(224, 224), keep_ratio=False)
         ]),
    dict(type='AggregateMultiViewPoints', coord_type='DEPTH', save_views_points=True, use_clean_global_points=use_clean_global_points, use_color=use_color),
    dict(type='Pack3DDetInputs',
         keys=['img', 'points', 'gt_bboxes_3d', 'gt_labels_3d', 'gt_answer_labels', 'situation_label'])
]

train_dataloader = dict(
    batch_size=12,
    num_workers=12,
    persistent_workers=True,
    pin_memory=True,
    drop_last=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(type='RepeatDataset',
                 times=1,
                 dataset=dict(type=dataset_type,
                              data_root=data_root,
                              ann_file='mv_scannetv2_infos_train.pkl',
                              question_file='sqa_task/balanced/v1_balanced_questions_train_scannetv2.json',
                              answer_file='sqa_task/balanced/v1_balanced_sqa_annotations_train_scannetv2.json',
                              metainfo=dict(classes=classes),
                              pipeline=train_pipeline,
                              prepend_situation=True,
                              anno_indices=None,
                              test_mode=False,
                              filter_empty_gt=True,
                              box_type_3d='Depth',
                              remove_dontcare=True)
                 ))

val_dataloader = dict(batch_size=12,
                      num_workers=12,
                      persistent_workers=True,
                      pin_memory=True,
                      drop_last=False,
                      sampler=dict(type='DefaultSampler', shuffle=False, round_up=False),
                      dataset=dict(type=dataset_type,
                                   data_root=data_root,
                                   ann_file='mv_scannetv2_infos_val.pkl',
                                   question_file='sqa_task/balanced/v1_balanced_questions_val_scannetv2.json',
                                   answer_file='sqa_task/balanced/v1_balanced_sqa_annotations_val_scannetv2.json',
                                   metainfo=dict(classes=classes),
                                   pipeline=test_pipeline,
                                   prepend_situation=True,
                                   anno_indices=None,
                                   test_mode=True,
                                   filter_empty_gt=True,
                                   box_type_3d='Depth',
                                   remove_dontcare=True))

test_dataloader = dict(batch_size=12,
                       num_workers=12,
                       persistent_workers=True,
                       pin_memory=True,
                       drop_last=False,
                       sampler=dict(type='DefaultSampler', shuffle=False, round_up=False),
                       dataset=dict(type=dataset_type,
                                    data_root=data_root,
                                    ann_file='mv_scannetv2_infos_val.pkl',
                                    question_file='sqa_task/balanced/v1_balanced_questions_test_scannetv2.json',
                                    answer_file='sqa_task/balanced/v1_balanced_sqa_annotations_test_scannetv2.json',
                                    metainfo=dict(classes=classes),
                                    pipeline=test_pipeline,
                                    prepend_situation=True,
                                    anno_indices=None,
                                    test_mode=True,
                                    filter_empty_gt=True,
                                    box_type_3d='Depth',
                                    remove_dontcare=True))

val_evaluator = dict(type='SQAMetric')
test_evaluator = val_evaluator

max_epochs = 12
train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=max_epochs, val_interval=1, dynamic_intervals=[(max_epochs // 2, 1)])
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

lr = 1e-4
optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=lr, weight_decay=1e-5),
    paramwise_cfg=dict(
        bypass_duplicate=True,
        custom_keys={'text_encoder': dict(lr_mult=0.1)}),
    clip_grad=dict(max_norm=10, norm_type=2),
    accumulative_counts=1)
param_scheduler = [
    dict(type='CosineAnnealingLR', T_max=max_epochs, by_epoch=True, begin=0,
         end=max_epochs, convert_to_iter_based=True, eta_min_ratio=0.05),
    dict(type='LinearLR', start_factor=0.05, by_epoch=False, begin=0, end=500),
]

custom_hooks = [dict(type='EmptyCacheHook', after_iter=True)]
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', save_best='EM@1', rule='greater', interval=1, max_keep_ckpts=3))

find_unused_parameters = True
load_from = 'work_dirs/scannet-det/scannet-votenet/epoch_12.pth'  # VoteNet on ScanNet (PointNet++ init), see README
