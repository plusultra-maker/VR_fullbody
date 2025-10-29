"""
BEDLAM Baseline Training Config - LOW GPU MEMORY VERSION

⭐⭐⭐ 显存优化版本 - 适合与他人共享 GPU 时使用 ⭐⭐⭐

优化措施：
1. Batch size: 32 → 1 (减少显存占用)
2. Workers: 8 → 1 (减少 CPU 和内存占用)
3. 启用 gradient checkpointing（节省显存但会稍慢）
4. 使用小 batch size 训练（与原版效果相近）

预计显存占用：~3-4 GB（相比原版的 8-10 GB）

关键修改（相比原始undistort_vit_heatmap_3d.py）:
1. ❌ 不使用CropCircle - BEDLAM图像已经是1024×1024正方形
2. ✅ 加载ViT预训练权重 - pretrained_models/vitpose_base_coco_aic_mpii.pth
3. ❌ 不使用任何2D loss - 只使用3D joint loss (MPJPELoss)
4. ✅ UndistortPatch适配正方形图像 - image_w=1024, crop_to_square=False
5. ✅ Heatmap3DNet输出3D joint位置
"""

_base_ = ['../_base_/default_runtime.py']

# ============ 模型配置 ============
img_res = 256
fisheye_camera_path = 'mmpose/utils/fisheye_camera/fisheye.calibration_1024x1024.json'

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
        use_checkpoint=True,  # ⭐ LOW MEMORY: 启用 gradient checkpointing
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
    samples_per_gpu=1,   # ⭐ LOW MEMORY: 减少到 4 (原来是 32)
    workers_per_gpu=1,   # ⭐ LOW MEMORY: 减少到 2 (原来是 8)
    val_dataloader=dict(samples_per_gpu=4),
    test_dataloader=dict(samples_per_gpu=4),
    
    train=dict(
        type='MyBedlamEgoDataset',
        ann_file=f'{data_root}/annotations/train_split.pkl',
        img_prefix=f'{data_root}/images',
        data_cfg=data_cfg,
        pipeline=train_pipeline,
        dset='bedlam_ego',
        test_mode=False,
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

# ⭐ LOW MEMORY: 不使用 gradient accumulation（mmcv 1.7.1 不支持）
# 直接使用小 batch size，效果相近
optimizer_config = dict(grad_clip=None)

# FP16混合精度训练（可选，进一步节省显存）
# fp16 = dict(loss_scale='dynamic')

# ============ 学习率调度 ============
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.001,
    step=[8, 9]
)

# ============ 训练配置 ============
total_epochs = 100

log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook'),  # ⭐ 启用TensorBoard可视化
        # dict(type='WandbLoggerHook', init_kwargs=dict(project='bedlam_baseline'))  # 可选: Wandb
    ]
)

# ⭐⭐⭐ Checkpoint Configuration ⭐⭐⭐
# 策略：
# 1. 每个 epoch 都保存到 latest.pth（覆盖旧文件，节省空间）
# 2. 每 10 个 epoch 额外保存一个带 ID 的备份（epoch_0010.pth, epoch_0020.pth 等）用于后续单独测试
checkpoint_config = dict(
    interval=1,              # 每 1 epoch 保存一次到 latest.pth
    max_keep_ckpts=1,        # 只保留 latest.pth，节省空间
    save_last=True,          # 总是保存为 latest.pth
    save_optimizer=True,     # 保存优化器状态用于 resume
    create_symlink=True,     # 创建软链方便使用
)

# ⭐ Custom Hooks Configuration
# 自定义 hook 用于每 10 个 epoch 保存一个带 ID 的备份 checkpoint
custom_hooks = [
    dict(
        type='DualViewCheckpointHook',
        backup_interval=10,  # 每 10 个 epoch 保存一个备份（epoch_0010.pth, epoch_0020.pth 等）
    )
]

evaluation = dict(
    res_folder='./work_dirs/bedlam_baseline_lowgpumem',
    interval=1,
    metric=['mpjpe', 'pa-mpjpe'],
)

# ============ 运行时配置 ============
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', 1)]

# ============ 工作目录 ============
work_dir = './work_dirs/bedlam_baseline_lowgpumem'

# ============ GPU配置 ============
gpu_ids = [5]  # 使用GPU:5

# ============================================================================
# Training Notes - LOW GPU MEMORY VERSION
# ============================================================================

"""
⭐⭐⭐ 显存优化说明 ⭐⭐⭐

优化措施：
1. Batch size: 32 → 1 (显著减少显存)
2. Gradient checkpointing: use_checkpoint=True (节省显存，但训练稍慢 ~15%)
3. Workers: 8 → 1 (减少 CPU/内存占用)
4. 使用小 batch size 训练（与原版效果相近）

预计显存占用：
- 原版: ~8-10 GB
- 低显存版: ~3-4 GB

训练时间：
- 比原版慢约 15-20%（因为 gradient checkpointing + 小 batch size）

使用场景：
- 与他人共享 GPU 时
- GPU 显存不足时
- 多任务同时运行时

Training Commands:

1. Single GPU:
   CUDA_VISIBLE_DEVICES=5 python tools/train.py configs/egofullbody/my_bedlam_ego_baseline_lowgpumem.py

2. Resume from checkpoint:
   CUDA_VISIBLE_DEVICES=5 python tools/train.py configs/egofullbody/my_bedlam_ego_baseline_lowgpumem.py \
       --resume-from work_dirs/bedlam_baseline_lowgpumem/latest.pth

注意：
- 使用小 batch size (1) 训练，比原版慢但显存占用低
- 学习率保持不变
- 训练效果与原版相近（可能略有波动）
"""
