"""
BEDLAM Dual-View Training Configuration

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
- Batch size: 16 per GPU (distributed training recommended)
- Epochs: 60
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

optimizer_config = dict(grad_clip=dict(max_norm=1.0))  # Gradient clipping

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
#
# 说明：
# - interval=1: 每个 epoch 保存一次到 latest.pth
# - max_keep_ckpts=1: 只保留 latest.pth（最新的）
# - save_last=True: 始终保存为 latest.pth
# - save_optimizer=True: 保存优化器状态（用于 resume）
# - create_symlink=True: 创建 latest.pth 软链（兼容性）
#
# 备份保存逻辑由自定义 hook 在 default_runtime.py 中 custom_hooks 实现
checkpoint_config = dict(
    interval=1,
    max_keep_ckpts=1,        # 只保留 latest.pth，节省空间
    save_last=True,          # 总是保存为 latest.pth
    save_optimizer=True,     # 保存优化器状态用于 resume
    create_symlink=True,     # 创建软链方便使用
)

# Evaluation configuration (aligned with baseline)
evaluation = dict(
    res_folder='./work_dirs/bedlam_dual_view_train',
    interval=1,  # Evaluate every 1 epoch (like baseline)
    metric=['mpjpe', 'pa-mpjpe', 'smplx-param-error'],  # Added SMPLX param error
    compute_loss=True,  # ✅ NEW: Compute and log all losses on validation set
    # ⭐⭐⭐ 新增：保存预测结果用于可视化 ⭐⭐⭐
    save_predictions=False,  # 设置为True时保存预测结果
    save_predictions_dir='./visualizations/val_predictions',  # 保存目录
    save_num_samples=10,  # 随机保存多少个样本
)


# Logging configuration (with TensorBoard like baseline)
log_config = dict(
    interval=50,  # Log every 50 iterations (like baseline)
    hooks=[
        dict(type='TextLoggerHook'),        # Text logs to .log file
        dict(type='TensorboardLoggerHook')  # TensorBoard visualization ✅
        # dict(type='WandbLoggerHook',  # Optional: Weights & Biases
        #      init_kwargs=dict(
        #          project='bedlam_dual_view',
        #          name='bedlam_dual_vit_smplx'
        #      )),
    ])

# ⭐ Custom Hooks Configuration
# 自定义 hook 用于每 10 个 epoch 保存一个带 ID 的备份 checkpoint
custom_hooks = [
    dict(
        type='DualViewCheckpointHook',
        backup_interval=20,  # 每 10 个 epoch 保存一个备份（epoch_0010.pth, epoch_0020.pth 等）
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
        use_checkpoint=False,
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
    # ⭐⭐⭐ 新架构：每个参数类型都有独立的task token ⭐⭐⭐
    task_tokens_cfg=dict(
        num_shape_tokens=1,           # Shape参数 (betas: 10 dims)
        num_global_orient_tokens=1,   # ⭐ 新增：Global orient专属token (global_orient: 3 dims)
        num_body_pose_tokens=1,       # Body pose参数 (body_pose: 63)
        num_left_hand_tokens=1,       # Left hand参数 (left_hand_pose: 45 dims)
        num_right_hand_tokens=1,      # Right hand参数 (right_hand_pose: 45 dims)
        # Total: 1 + 1 + 1 + 1 + 1 = 5 task tokens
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
        use_checkpoint=False,
        mlp_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.3,
        num_task_tokens=5,  # 从task_tokens_cfg计算: 1+1+1+1+1=5
    ),
    
    # Cross-View Fusion: 3-layer Transformer
    # ⭐ NEW: 添加 view-specific positional encoding 以区分不同视角的tokens
    fusion_neck=dict(
        type='CrossViewFusion',
        embed_dim=768,
        num_layers=3,
        num_heads=12,
        mlp_ratio=4.0,
        dropout=0.1,
        use_view_embedding=True,  # ⭐ 启用视角特定位置编码（默认开启）
    ),
    
    # SMPLX Regression Head (BodyRotationNetV2 - 新架构)
    smplx_head=dict(
        type='BodyRotationNetV2',
        feat_dim=768,          # Task token dimension from ViT
        hidden_dim=512,        # Shared MLP hidden dimension
        
        # Task tokens配置 - 从上面的task_tokens_cfg传入
        num_shape_tokens=1,
        num_global_orient_tokens=1,  # ⭐ 新增
        num_body_pose_tokens=1,
        num_left_hand_tokens=1,
        num_right_hand_tokens=1,
        
        # SMPLX model for 3D joint loss
        smplx_model_dir='/home/boyang_intern/VR_fullbody/human_models',
        use_3d_joint_loss=True,
        dropout=0.1,
        
        # ⭐⭐⭐ Loss权重配置 - 可在config中调整！⭐⭐⭐
        # SMPLX参数loss权重
        # ⚠️ 修复梯度爆炸：降低global_orient权重，避免其梯度淹没其他参数
        loss_weight_root_pose=0.2,      # Root orientation (global_orient: 3 dims) - 降低！
        loss_weight_body_pose=1.0,      # Body joint rotations (body_pose: 63 dims)
        loss_weight_shape=0.1,          # Shape parameters (betas: 10 dims)
        loss_weight_left_hand=1.0,      # Left hand pose (left_hand_pose: 45 dims)
        loss_weight_right_hand=1.0,     # Right hand pose (right_hand_pose: 45 dims)
        
        # 3D joint loss权重
        # ⭐ 3D Joint Loss Weights（新方案：拆分为body+hand）
        # ⚠️ 降低权重避免通过FK梯度回传导致global_orient梯度爆炸
        loss_weight_joint_mo2cap2=0.0,     # Mo2Cap2 15关节（用于baseline对比，不参与训练）
        loss_weight_joint_body=1.0,        # ⭐ Body 25关节 MPJPE loss - 降低！
        loss_weight_joint_left_hand=1.0,   # ⭐ 左手15关节 local MPJPE loss
        loss_weight_joint_right_hand=1.0,  # ⭐ 右手15关节 local MPJPE loss
        loss_weight_joint_end=1.0,         # ⭐⭐⭐ 末端关节（脚和手腕）MPJPE loss - 降低！
        loss_weight_joint_wholebody=0.0,   # 已弃用（保留兼容性）
    ),
    
    train_cfg=dict(),
    test_cfg=dict()
)

# ============================================================================
# Data Pipeline (Dual-View Transforms)
# ============================================================================

train_pipeline = [
    dict(type='LoadDualImageFromFile'),  # 加载双视角图像
    # 注意：移除所有2D投影计算，因为我们不使用2D loss
    # dict(type='Generate2DPoseDual', fisheye_model_path=fisheye_camera_path),  # 已移除
    dict(type='CropThirdViewByBbox', use_bbox=True),  # 使用bbox裁剪3rd view
    dict(
        type='ResizeImageDual', 
        img_h=img_res,  # POV: 256x256
        img_w=img_res,
        img_h_third=img_res_third_h,  # 3rd: 192x256 (竖版)
        img_w_third=img_res_third_w
    ),
    # dict(type='Generate2DPoseConfidenceDual'),  # 已移除，不使用2D loss
    dict(type='ToTensorDual'),  # 转换为tensor
    dict(
        type='NormalizeTensorDual',  # ImageNet normalize
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]),
    dict(
        type='CollectDual',  # 收集数据
        keys=['pov_img', 'third_img', 'smplx_params'],
        meta_keys=['pov_image_file', 'third_image_file', 'mo2cap2_local_joints', 
                   'smplx_body_joints', 'left_hand_local_joints', 'right_hand_local_joints']),
]

val_pipeline = [
    dict(type='LoadDualImageFromFile'),
    # dict(type='Generate2DPoseDual', fisheye_model_path=fisheye_camera_path),  # 已移除
    dict(type='CropThirdViewByBbox', use_bbox=True),
    dict(
        type='ResizeImageDual', 
        img_h=img_res, 
        img_w=img_res,
        img_h_third=img_res_third_h,
        img_w_third=img_res_third_w
    ),
    # dict(type='Generate2DPoseConfidenceDual'),  # 已移除
    dict(type='ToTensorDual'),
    dict(
        type='NormalizeTensorDual',
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]),
    dict(
        type='CollectDual',
        keys=['pov_img', 'third_img', 'smplx_params'],
        meta_keys=['pov_image_file', 'third_image_file', 'mo2cap2_local_joints', 
                   'smplx_body_joints', 'left_hand_local_joints', 'right_hand_local_joints']),
]

test_pipeline = val_pipeline

test_pipeline = val_pipeline

# ============================================================================
# Dataset (Dual-View BEDLAM Dataset)
# ============================================================================

data = dict(
    samples_per_gpu=32,   # Batch size per GPU (reduced for low GPU memory)
    workers_per_gpu=8,   # DataLoader workers (reduced)
    val_dataloader=dict(samples_per_gpu=1),
    test_dataloader=dict(samples_per_gpu=1),
    
    train=dict(
        type='BedlamDualViewDataset',  # Our custom dual-view dataset
        ann_file='/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_with_global/train.pkl',
        pov_img_prefix='/home/boyang_intern/images/highbmi_5000/highbmi_image_ego',
        third_img_prefix='/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd',
        data_cfg=data_cfg,
        pipeline=train_pipeline,
        test_mode=False,
    ),
    
    val=dict(
        type='BedlamDualViewDataset',
        ann_file='/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_with_global/val.pkl',
        pov_img_prefix='/home/boyang_intern/images/highbmi_5000/highbmi_image_ego',
        third_img_prefix='/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd',
        data_cfg=data_cfg,
        pipeline=val_pipeline,
        test_mode=True,
    ),
    
    test=dict(
        type='BedlamDualViewDataset',
        ann_file='/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_with_global/val.pkl',
        pov_img_prefix='/home/boyang_intern/images/highbmi_5000/highbmi_image_ego',
        third_img_prefix='/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd',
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
work_dir = './work_dirs/bedlam_dual_view_train'
load_from = None  # Can load pretrained ViT weights if available
resume_from = None
workflow = [('train', 1)]

# Find unused parameters (needed for DDP with frozen modules)
find_unused_parameters = True

# ============================================================================
# Notes for Training
# ============================================================================

"""
Training Commands:

1. Single GPU (for debugging):
   python tools/train.py configs/egofullbody/bedlam_dual_view_train.py

2. Multi-GPU (4 GPUs, recommended):
   bash tools/dist_train.sh configs/egofullbody/bedlam_dual_view_train.py 4

3. Multi-GPU with specific GPUs:
   CUDA_VISIBLE_DEVICES=0,1,2,3 bash tools/dist_train.sh configs/egofullbody/bedlam_dual_view_train.py 4

4. Resume from checkpoint:
   python tools/train.py configs/egofullbody/bedlam_dual_view_train.py \
       --resume-from work_dirs/bedlam_dual_view_train/latest.pth

Expected Training Time:
- 4x V100 GPUs: ~3-4 days for 60 epochs
- Single GPU: ~12-15 days

Memory Requirements:
- ~12-16 GB per GPU (batch_size=16)
- Reduce batch_size if OOM occurs

Monitoring:
- Check WandB dashboard: https://wandb.ai/your-user/bedlam_dual_view
- Logs: work_dirs/bedlam_dual_view_train/*.log
- Checkpoints: work_dirs/bedlam_dual_view_train/*.pth

Troubleshooting:
1. OOM: Reduce samples_per_gpu (e.g., 8 or 4)
2. Loss NaN: Check learning rate, try gradient clipping
3. Slow training: Increase workers_per_gpu (if CPU allows)
4. Loss not decreasing: 
   - Check loss weights in smplx_head.loss_cfg
   - Verify data loading (check a few samples manually)
   - Try different learning rates

Next Steps After Training:
1. Evaluate on test set:
   python tools/test.py configs/egofullbody/bedlam_dual_view_train.py \
       work_dirs/bedlam_dual_view_train/best_mpjpe.pth --eval mpjpe

2. Visualize predictions:
   python demo/demo_whole_body_diffusion.py \
       --config configs/egofullbody/bedlam_dual_view_train.py \
       --checkpoint work_dirs/bedlam_dual_view_train/best_mpjpe.pth \
       --pov-img data/demo/pov_sample.jpg \
       --third-img data/demo/third_sample.jpg

3. Export to ONNX (for deployment):
   python tools/deployment/pytorch2onnx.py \
       configs/egofullbody/bedlam_dual_view_train.py \
       work_dirs/bedlam_dual_view_train/best_mpjpe.pth \
       --output-file bedlam_dual_view.onnx
"""
