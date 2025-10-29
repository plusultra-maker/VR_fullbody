"""
BEDLAM Baseline Quick Debug Config
快速调试配置 - 使用极少样本快速测试完整训练流程（包括epoch结束时的验证）

与my_bedlam_ego_baseline.py的差异：
1. 使用val.pkl作为训练集（仅200 samples in test_mode）
2. batch_size=4（更快）
3. total_epochs=1（只测试1个epoch）
4. log_interval=10（更频繁的日志）
"""

_base_ = ['../_base_/default_runtime.py']

# ============ 模型配置 ============
img_res = 256
fisheye_camera_path = 'mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json'

model = dict(
    type='Egocentric3DPoseEstimator',
    # ⭐ 关键修改1: 加载ViT预训练权重
    pretrained='pretrained_models/vitpose_base_coco_aic_mpii.pth',
    
    backbone=dict(
        type='UndistortViT',
        img_size=(img_res, img_res),
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        ratio=1,
        use_checkpoint=True,  # enable activation checkpointing to save memory
        mlp_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.3,
        fisheye2sphere_configs=dict(
            type='UndistortPatch',
            input_feature_height=256,
            input_feature_width=256,
            # ⭐ 关键修改2: BEDLAM是1024×1024正方形
            image_h=1024,
            image_w=1024,  # 原始是1280
            patch_num_horizontal=16,
            patch_num_vertical=16,
            patch_size=(0.1, 0.1),
            patch_pixel_number=(16, 16),
            # ⭐ 关键修改3: 不需要裁剪为正方形（已经是正方形）
            crop_to_square=False,  # 原始是True
            camera_param_path=fisheye_camera_path,
        )
    ),
    
    keypoint_head=dict(
        type='Heatmap3DNet',
        in_channels=768,
        num_deconv_layers=2,
        num_deconv_filters=(1024, 15 * 64),
        num_deconv_kernels=(4, 4),
        out_channels=15 * 64,
        heatmap_shape=(64, 64, 64),
        joint_num=15,  # Mo2Cap2 body joints
        # ⭐ 关键修改4: 只使用3D loss，不使用2D loss
        loss_keypoint=dict(type='MPJPELoss', use_target_weight=True),
        fisheye_model_path=fisheye_camera_path,
    ),
    
    train_cfg=dict(),
    test_cfg=dict(flip_test=False)
)

# ============ 数据配置 ============
data_cfg = dict(
    num_joints=15,
    camera_param_path=fisheye_camera_path,
    joint_type='mo2cap2',
    image_size=[img_res, img_res],
    heatmap_size=(64, 64),
    joint_weights=[1.] * 15,
    use_different_joint_weights=False,
)

# ============ Data Pipeline ============
train_pipeline = [
    dict(type='LoadImageFromFile'),
    
    # ⭐ 关键修改5: 移除CropCircle - BEDLAM已经是正方形
    # dict(type='CropCircle', img_h=1024, img_w=1280),  # ❌ 删除
    
    # ⭐ 保留Generate2DPose用于可视化（虽然不用于loss）
    dict(type='Generate2DPose', fisheye_model_path=fisheye_camera_path),
    
    # ⭐ 关键修改6: 移除CropImage - 不需要裁剪左右黑边
    # dict(type='CropImage', crop_left=128, crop_right=128, crop_top=0, crop_bottom=0),  # ❌ 删除
    
    dict(type='ResizeImage', img_h=img_res, img_w=img_res),
    dict(type='Generate2DPoseConfidence'),
    dict(type='ToTensor'),
    dict(
        type='NormalizeTensor',
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
    dict(
        type='Collect',
        keys=[
            'img', 'keypoints_3d', 'keypoints_3d_visible',
        ],
        meta_keys=['image_file', 'joints_2d']
    ),
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    # ⭐ 移除CropCircle
    dict(type='Generate2DPose', fisheye_model_path=fisheye_camera_path),
    # ⭐ 移除CropImage
    dict(type='ResizeImage', img_h=img_res, img_w=img_res),
    dict(type='Generate2DPoseConfidence'),
    dict(type='ToTensor'),
    dict(
        type='NormalizeTensor',
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
    dict(
        type='Collect',
        keys=['img'],
        meta_keys=['image_file', 'keypoints_3d', 'keypoints_3d_visible']
    ),
]

test_pipeline = val_pipeline

# ============ 数据集配置 ============
data_root = 'data/my_bedlam_ego'

data = dict(
    samples_per_gpu=4,  # ⚡ DEBUG: 使用更大batch（节省时间）
    workers_per_gpu=2,
    val_dataloader=dict(samples_per_gpu=4),
    test_dataloader=dict(samples_per_gpu=4),
    
    train=dict(
        type='MyBedlamEgoDataset',
        ann_file=f'{data_root}/annotations/val.pkl',  # ⚡ DEBUG: 使用val.pkl（200 samples in test_mode）
        img_prefix=f'{data_root}/images',
        data_cfg=data_cfg,
        pipeline=train_pipeline,
        dset='bedlam_ego',
        test_mode=True,  # ⚡ DEBUG: 使用test_mode获取200 samples
    ),
    
    val=dict(
        type='MyBedlamEgoDataset',
        ann_file=f'{data_root}/annotations/val.pkl',
        img_prefix=f'{data_root}/images',
        data_cfg=data_cfg,
        pipeline=val_pipeline,
        dset='bedlam_ego',
        test_mode=True,
    ),
    
    test=dict(
        type='MyBedlamEgoDataset',
        ann_file=f'{data_root}/annotations/test.pkl',
        img_prefix=f'{data_root}/images',
        data_cfg=data_cfg,
        pipeline=test_pipeline,
        dset='bedlam_ego',
        test_mode=True,
    ),
)

# ============ 优化器配置 ============
optimizer = dict(
    type='Adam',
    lr=1e-4,  # 保持原始学习率
)

optimizer_config = dict(grad_clip=None)

# FP16混合精度训练（与update_interval冲突，暂时禁用）
# fp16 = dict(loss_scale='dynamic')

# ============ 学习率调度 ============
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=50,  # ⚡ DEBUG: 减少warmup
    warmup_ratio=0.001,
    step=[8, 9]
)

# ============ 训练配置 ============
total_epochs = 1  # ⚡ DEBUG: 只训练1个epoch

log_config = dict(
    interval=10,  # ⚡ DEBUG: 每10个iteration记录一次
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook'),  # ⭐ 启用TensorBoard可视化
    ]
)

checkpoint_config = dict(interval=1)

evaluation = dict(
    res_folder='./work_dirs/bedlam_baseline_debug',
    interval=1,
    metric=['mpjpe', 'pa-mpjpe'],
    # ⚠️ 移除save_best：Dataset.evaluate()返回{'result': 0}，不包含mpjpe
    # save_best='mpjpe',
    # rule='less'
)

# ============ 运行时配置 ============
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', 1)]

# ============ 工作目录 ============
work_dir = './work_dirs/bedlam_baseline_debug'

# ============ GPU配置 ============
gpu_ids = [5]  # 使用GPU:5
