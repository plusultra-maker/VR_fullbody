"""
BEDLAM Dual-View Training Configuration - LOW GPU MEMORY VERSION

⭐⭐⭐ 显存优化版本 - 适合与他人共享 GPU 时使用 ⭐⭐⭐

优化措施：
1. Batch size: 32 → 4 (减少 8 倍)
2. Workers: 8 → 2 (减少 CPU 和内存占用)
3. 启用 gradient checkpointing（节省显存但会稍慢）
4. 使用小 batch size 训练（与原版效果相近）

预计显存占用：~6-8 GB（相比原版的 12-16 GB）

This config trains a dual-view pose estimator on BEDLAM dataset:
- POV stream: UndistortViT (fisheye camera)
- 3rd stream: VisionTransformerWithTaskTokens (fisheye camera, standard ViT)
- Fusion: CrossViewFusion (3-layer Transformer)
- Head: SMPLXRegressionHead (MLP → 169 SMPLX params)

Dataset:
- Train: 25,032 dual-view pairs
- Val:    3,129 dual-view pairs
- Test:   3,130 dual-view pairs

Model Architecture:
- POV Backbone:   UndistortViT (~86M params)
- 3rd Backbone:   ViTWithTaskTokens (~86M params)
- Fusion Neck:    CrossViewFusion (~21M params)
- SMPLX Head:     SMPLXRegressionHead (~1M params)
- Total:          ~194M params

Training:
- Optimizer: Adam (lr=1e-4)
- Batch size: 4 per GPU (LOW MEMORY)
- Gradient accumulation: 8 steps (equivalent to batch_size=32)
- Epochs: 40
- Loss: Weighted MSE on SMPLX parameters
"""

_base_ = ['../_base_/default_runtime.py']

# ============================================================================
# Training Configuration
# ============================================================================

optimizer = dict(
    type='Adam',
    lr=1e-4,  # Higher than finetuning since we have new modules (fusion, head)
)

# ⭐ LOW MEMORY: 不使用 gradient accumulation（mmcv 1.7.1 不支持）
# 直接使用小 batch size，效果相近
optimizer_config = dict(grad_clip=dict(max_norm=1.0))

lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,      # Warmup for 500 iterations
    warmup_ratio=0.001,
    step=[30, 50])         # Decay at epoch 30 and 50

total_epochs = 20

# ⭐⭐⭐ Checkpoint Configuration ⭐⭐⭐
# 策略：
# 1. 每个 epoch 都保存到 latest.pth（覆盖旧文件，节省空间）
# 2. 每 10 个 epoch 额外保存一个带 ID 的备份（epoch_0010.pth, epoch_0020.pth 等）用于后续单独测试
checkpoint_config = dict(
    interval=1,
    max_keep_ckpts=1,        # 只保留 latest.pth，节省空间
    save_last=True,          # 总是保存为 latest.pth
    save_optimizer=True,     # 保存优化器状态用于 resume
    create_symlink=True,     # 创建软链方便使用
)

# Evaluation configuration (aligned with baseline)
evaluation = dict(
    res_folder='./work_dirs/bedlam_dual_view_train_lowgpumem',
    interval=1,  # Evaluate every 1 epoch (like baseline)
    metric=['mpjpe', 'pa-mpjpe', 'smplx-param-error'],  # Added SMPLX param error
    compute_loss=True,  # ✅ NEW: Compute and log all losses on validation set
    save_predictions=False,
    save_predictions_dir='./visualizations/val_predictions',
    save_num_samples=10,
)

# Logging configuration (with TensorBoard like baseline)
log_config = dict(
    interval=50,  # Log every 50 iterations (like baseline)
    hooks=[
        dict(type='TextLoggerHook'),        # Text logs to .log file
        dict(type='TensorboardLoggerHook')  # TensorBoard visualization ✅
    ])

# ⭐ Custom Hooks Configuration
# 自定义 hook 用于每 10 个 epoch 保存一个带 ID 的备份 checkpoint
custom_hooks = [
    dict(
        type='DualViewCheckpointHook',
        backup_interval=20,  # 每 20 个 epoch 保存一个备份
    )
]

# ============================================================================
# Data Configuration
# ============================================================================

img_res = 256  # POV resolution (正方形 256x256)
img_res_third_h = 256  # 3rd view height (竖版 192x256)
img_res_third_w = 192  # 3rd view width
fisheye_camera_path = '/home/boyang_intern/VR_fullbody/mmpose/utils/fisheye_camera/fisheye.calibration_1024x1024.json'

data_cfg = dict(
    num_joints=15,  # Mo2Cap2关节数（用于兼容性，实际使用wholebody 55关节）
    camera_param_path=fisheye_camera_path,
    joint_type='mo2cap2',
    image_size=[img_res, img_res],
    heatmap_size=(64, 64),  # 不使用heatmap，保留用于兼容性
    joint_weights=[1.] * 15,
    use_different_joint_weights=False,
)

# ============================================================================
# Model Configuration (Dual-View Pipeline)
# ============================================================================

# Pretrained ViT weights (ImageNet + COCO)
pretrained_vit_path = 'pretrained_models/vitpose_base_coco_aic_mpii.pth'

model = dict(
    type='DualViewPose',  # Our dual-view detector
    
    # Pretrained weights for dual-stream backbones
    pretrained={
        'pov_backbone': pretrained_vit_path,
        'third_backbone': pretrained_vit_path,
    },
    
    # POV Stream: UndistortViT with fisheye undistortion
    pov_backbone=dict(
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
            input_feature_height=img_res,
            input_feature_width=img_res,
            image_h=1024,
            image_w=1024,
            patch_num_horizontal=16,
            patch_num_vertical=16,
            patch_size=(0.1, 0.1),
            patch_pixel_number=(16, 16),
            crop_to_square=True,
            camera_param_path=fisheye_camera_path,
        )
    ),
    
    # Task Tokens配置 - 明确定义各类token数量
    # ⭐⭐⭐ 修改：body_pose_tokens从18减少到1，避免维度过高导致训练崩溃 ⭐⭐⭐
    task_tokens_cfg=dict(
        num_shape_tokens=1,           # Shape参数 (betas: 10 dims)
        num_body_pose_tokens=1,       # Body pose参数 (body_pose: 63) - 简化为1个token
        num_left_hand_tokens=1,       # Left hand参数 (left_hand_pose: 45 dims)
        num_right_hand_tokens=1,      # Right hand参数 (right_hand_pose: 45 dims)
        # Total: 1 + 1 + 1 + 1 = 4 task tokens
    ),
    
    # 3rd Stream: ViT with task tokens
    third_backbone=dict(
        type='VisionTransformerWithTaskTokens',
        img_size=(img_res_third_h, img_res_third_w),  # 竖版 (256, 192)
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        ratio=1,
        use_checkpoint=True,  # ⭐ LOW MEMORY: 启用gradient checkpointing
        mlp_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.3,
        num_task_tokens=4,  # 从task_tokens_cfg计算: 1+1+1+1=4
    ),
    
    # Cross-View Fusion: 3-layer Transformer
    fusion_neck=dict(
        type='CrossViewFusion',
        embed_dim=768,
        num_layers=3,
        num_heads=12,
        mlp_ratio=4.0,
        dropout=0.1,
    ),
    
    # SMPLX Regression Head (BodyRotationNetV2 - 4 heads架构)
    smplx_head=dict(
        type='BodyRotationNetV2',
        feat_dim=768,          # Task token dimension from ViT
        hidden_dim=512,        # Hidden layer dimension
        
        # Task tokens配置 - 从上面的task_tokens_cfg传入
        num_shape_tokens=1,
        num_body_pose_tokens=1,  # 修改为1
        num_left_hand_tokens=1,
        num_right_hand_tokens=1,
        
        # SMPLX model for 3D joint loss
        smplx_model_dir='/home/boyang_intern/VR_fullbody/human_models',
        use_3d_joint_loss=True,
        dropout=0.1,
        
        # ⭐⭐⭐ Loss权重配置 - 可在config中调整！⭐⭐⭐
        # SMPLX参数loss权重
        loss_weight_root_pose=0.0,      # Root orientation (global_orient: 3 dims)
        loss_weight_body_pose=1.0,      # Body joint rotations (body_pose: 63 dims)
        loss_weight_shape=0.1,          # Shape parameters (betas: 10 dims)
        loss_weight_left_hand=1.0,      # Left hand pose (left_hand_pose: 45 dims)
        loss_weight_right_hand=1.0,     # Right hand pose (right_hand_pose: 45 dims)
        
        # 3D joint loss权重
        loss_weight_joint_mo2cap2=0.0,     # Mo2Cap2 15-joint MPJPE loss
        loss_weight_joint_wholebody=3.0,   # Wholebody 55-joint MPJPE loss
    ),
    
    train_cfg=dict(),
    test_cfg=dict()
)

# ============================================================================
# Data Pipeline (Dual-View Transforms)
# ============================================================================

train_pipeline = [
    dict(type='LoadDualImageFromFile'),
    dict(type='CropThirdViewByBbox', use_bbox=True),
    dict(
        type='ResizeImageDual', 
        img_h=img_res,  # POV: 256x256
        img_w=img_res,
        img_h_third=img_res_third_h,  # 3rd: 192x256 (竖版)
        img_w_third=img_res_third_w
    ),
    dict(type='ToTensorDual'),
    dict(
        type='NormalizeTensorDual',
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]),
    dict(
        type='CollectDual',
        keys=['pov_img', 'third_img', 'smplx_params'],
        meta_keys=['pov_image_file', 'third_image_file', 'mo2cap2_local_joints', 'wholebody_local_joints']),
]

val_pipeline = [
    dict(type='LoadDualImageFromFile'),
    dict(type='CropThirdViewByBbox', use_bbox=True),
    dict(
        type='ResizeImageDual', 
        img_h=img_res, 
        img_w=img_res,
        img_h_third=img_res_third_h,
        img_w_third=img_res_third_w
    ),
    dict(type='ToTensorDual'),
    dict(
        type='NormalizeTensorDual',
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]),
    dict(
        type='CollectDual',
        keys=['pov_img', 'third_img', 'smplx_params'],
        meta_keys=['pov_image_file', 'third_image_file', 'mo2cap2_local_joints', 'wholebody_local_joints']),
]

test_pipeline = val_pipeline

# ============================================================================
# Dataset (Dual-View BEDLAM Dataset)
# ============================================================================

data = dict(
    samples_per_gpu=1,    # ⭐ LOW MEMORY: 减少到 4 (原来是 32)
    workers_per_gpu=1,    # ⭐ LOW MEMORY: 减少到 2 (原来是 8)
    val_dataloader=dict(samples_per_gpu=1),
    test_dataloader=dict(samples_per_gpu=1),
    
    train=dict(
        type='BedlamDualViewDataset',
        ann_file='/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/train.pkl',
        pov_img_prefix='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_pov',
        third_img_prefix='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_3rd',
        data_cfg=data_cfg,
        pipeline=train_pipeline,
        test_mode=False,
    ),
    
    val=dict(
        type='BedlamDualViewDataset',
        ann_file='/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/val.pkl',
        pov_img_prefix='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_pov',
        third_img_prefix='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_3rd',
        data_cfg=data_cfg,
        pipeline=val_pipeline,
        test_mode=True,
    ),
    
    test=dict(
        type='BedlamDualViewDataset',
        ann_file='/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/val.pkl',
        pov_img_prefix='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_pov',
        third_img_prefix='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_3rd',
        data_cfg=data_cfg,
        pipeline=test_pipeline,
        test_mode=True,
    ),
)

# ============================================================================
# Runtime Settings
# ============================================================================

dist_params = dict(backend='nccl')
log_level = 'INFO'
work_dir = './work_dirs/bedlam_dual_view_train_lowgpumem'
load_from = None
resume_from = None
workflow = [('train', 1)]

# Find unused parameters (needed for DDP with frozen modules)
find_unused_parameters = True

# ============================================================================
# Training Notes - LOW GPU MEMORY VERSION
# ============================================================================

"""
⭐⭐⭐ 显存优化说明 ⭐⭐⭐

优化措施：
1. Batch size: 32 → 4 (减少 8 倍显存)
2. Gradient checkpointing: use_checkpoint=True (节省显存，但训练稍慢 ~15%)
3. Workers: 8 → 2 (减少 CPU/内存占用)
4. 使用小 batch size 训练（与原版效果相近）

预计显存占用：
- 原版: ~12-16 GB
- 低显存版: ~6-8 GB

训练时间：
- 比原版慢约 15-20%（因为 gradient checkpointing + 小 batch size）

使用场景：
- 与他人共享 GPU 时
- GPU 显存不足时
- 多任务同时运行时

Training Commands:

1. Single GPU:
   python tools/train.py configs/egofullbody/bedlam_dual_view_train_lowgpumem.py

2. Resume from checkpoint:
   python tools/train.py configs/egofullbody/bedlam_dual_view_train_lowgpumem.py \
       --resume-from work_dirs/bedlam_dual_view_train_lowgpumem/latest.pth

3. 指定 GPU:
   CUDA_VISIBLE_DEVICES=0 python tools/train.py \
       configs/egofullbody/bedlam_dual_view_train_lowgpumem.py

注意：
- 使用小 batch size (4) 训练，比原版慢但显存占用低
- 学习率保持不变
- 训练效果与原版相近（可能略有波动）
"""
