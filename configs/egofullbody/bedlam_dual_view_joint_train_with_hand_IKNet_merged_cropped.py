"""
BEDLAM Dual-View Joint Prediction Training Configuration (Merged Dataset)

⭐⭐⭐ 新思路：直接预测关节位置，不经过SMPLX参数化 ⭐⭐⭐
⭐⭐⭐ 使用合并后的数据集 (RP Full Seq + HighBMI 5000) ⭐⭐⭐

This config trains a dual-view pose estimator that predicts joint positions directly:
- POV stream: UndistortViT (fisheye camera)
- 3rd stream: VisionTransformerWithTaskTokens (standard ViT)
- Fusion: CrossViewFusion (3-layer Transformer)
- Head: BodyJointNet (直接输出3D joint positions)

Key Differences from bedlam_dual_view_train.py:
1. Head: BodyJointNet instead of BodyRotationNetV2
2. Detector: DualViewJointPose instead of DualViewPose
3. Outputs: Joint positions instead of SMPLX params
4. Losses: Pure MPJPE, no parameter losses (except shape)
5. No SMPLX FK needed

Dataset:
- Merged Dataset: RP Full Seq + HighBMI 5000
- Train: ~240k samples
- Val:   ~26k samples

Model Architecture:
- POV Backbone:   UndistortViT (~86M params)
- 3rd Backbone:   ViTWithTaskTokens (~86M params)
- Fusion Neck:    CrossViewFusion (~21M params)
- Joint Head:     BodyJointNet (~0.5M params, lighter than BodyRotationNetV2)
- Total:          ~193.5M params

Training:
- Optimizer: Adam (lr=1e-4)
- Batch size: 32 per GPU
- Epochs: 20
- Loss: Direct MPJPE on joint positions
"""

_base_ = ['../_base_/default_runtime.py']

# ============================================================================
# Training Configuration
# ============================================================================

optimizer = dict(
    type='Adam',
    lr=1e-4,
)

optimizer_config = dict(grad_clip=dict(max_norm=1.0))

lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.001,
    step=[30, 50])

total_epochs = 40

# ============================================================================
# Evaluation Configuration
# ============================================================================

evaluation = dict(
    res_folder='./work_dirs/bedlam_dual_view_joint_train_with_hand_IKNet_merged_cropped_0115',
    interval=1,
    metric=['mpjpe', 'pa-mpjpe', 'smplx-param-error'],
    save_best='MPJPE_body',  # ⭐ 修正：应该是大写的MPJPE_body
    rule='less'
)

# ============================================================================
# Logging and Checkpoint Configuration
# ============================================================================

checkpoint_config = dict(
    interval=1,
    max_keep_ckpts=1,
    save_last=True,
    save_optimizer=True,
    create_symlink=True,
)

log_config = dict(
    interval=50,
    hooks=[
        dict(type='TextLoggerHook'),
        dict(type='TensorboardLoggerHook')  # ⭐ TensorBoard visualization
    ])

# ============================================================================
# Model Configuration
# ============================================================================

# Common settings
img_res = 256
img_res_third_h = 256
img_res_third_w = 192

fisheye_camera_path = '/home/boyang_intern/VR_fullbody/mmpose/utils/fisheye_camera/fisheye.calibration_1024x1024.json'

# Dataset config
data_cfg = dict(
    num_joints=15,
    camera_param_path=fisheye_camera_path,
    joint_type='mo2cap2',
    image_size=[img_res, img_res],
    heatmap_size=[64, 64, 64],
    num_output_channels=15,
    dataset_channel=[list(range(15))],
    inference_channel=list(range(15))
)

# ⭐⭐⭐ Model: DualViewJointPoseWithHand (新架构，支持手部双视角输入) ⭐⭐⭐
model = dict(
    type='DualViewJointPoseWithHand',
    
    # Pretrained weights
    pretrained={
        # Use stripped version to ensure keys match (removed 'backbone.' prefix)
        'pov_backbone': 'pretrained_models/vitpose_base_wholebody_converted_standard.pth',
        'third_backbone': 'pretrained_models/vitpose_base_wholebody_converted_standard.pth',
        # Hand backbones use the converted checkpoint (keys mapped to MMPose ViT format)
        'left_hand_ego_backbone': 'pretrained_models/vitformer_base_joint_converted_v2.pth',
        'left_hand_third_backbone': 'pretrained_models/vitformer_base_joint_converted_v2.pth',
        'right_hand_ego_backbone': 'pretrained_models/vitformer_base_joint_converted_v2.pth',
        'right_hand_third_backbone': 'pretrained_models/vitformer_base_joint_converted_v2.pth',
    },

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
    
    # Hand Backbones (Standard ViT)
    # Left Hand Ego
    left_hand_ego_backbone=dict(
        type='ViT',
        img_size=(128, 128),
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        ratio=1,
        use_checkpoint=False,
        mlp_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.3,
    ),
    # Left Hand 3rd
    left_hand_third_backbone=dict(
        type='ViT',
        img_size=(128, 128),
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        ratio=1,
        use_checkpoint=False,
        mlp_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.3,
    ),
    # Right Hand Ego
    right_hand_ego_backbone=dict(
        type='ViT',
        img_size=(128, 128),
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        ratio=1,
        use_checkpoint=False,
        mlp_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.3,
    ),
    # Right Hand 3rd
    right_hand_third_backbone=dict(
        type='ViT',
        img_size=(128, 128),
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        ratio=1,
        use_checkpoint=False,
        mlp_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.3,
    ),

    task_tokens_cfg=dict(
        num_shape_tokens=1,
        num_body_pose_tokens=1,
        num_left_hand_tokens=1,
        num_right_hand_tokens=1,
    ),
    
    third_backbone=dict(
        type='VisionTransformerWithTaskTokens',
        img_size=(img_res_third_h, img_res_third_w),
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        ratio=1,
        use_checkpoint=False,
        mlp_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.3,
        num_task_tokens=2, # ⭐ v2: Only Shape and Body tokens from backbone
    ),
    
    fusion_neck=dict(
        type='CrossViewFusion',  # ⭐ Changed to standard CrossViewFusion (used 3 times)
        embed_dim=768,
        num_layers=3,
        num_heads=12,
        mlp_ratio=4.0,
        dropout=0.1,
        use_view_embedding=True,
    ),
    
    joint_head=dict(
        type='BodyJointNetWithIKNet',
        feat_dim=768,
        hidden_dim=512,
        num_shape_tokens=1,
        num_body_pose_tokens=1,
        num_left_hand_tokens=1,
        num_right_hand_tokens=1,
        dropout=0.1,
        loss_weight_shape=0.1,
        loss_weight_joint_body=1.0,
        loss_weight_joint_left_hand=1.0,
        loss_weight_joint_right_hand=1.0,
        # Joint numbers: Body outputs 25 joints, Hand outputs 15 joints (matches GT)
        # IKNet internally constructs:
        #   - 29-joint body input from body(25) + hand keypoints(4)
        #   - 16-joint hand input from fingers(15) + elbow(1) from body joints
        num_body_joints=25,
        num_hand_joints=15,
        # IKNet Configuration
        iknet_checkpoint='scripts/checkpoints/iknet_pretrain/iknet_final.pth',
        use_gender_in_iknet=False, # ⭐ Added: Set to False for old checkpoints without gender
        loss_weight_ik_body=1.0,
        loss_weight_ik_hand=1.0,
    ),
    
    train_cfg=dict(),
    test_cfg=dict()
)

# ============================================================================
# Data Pipeline
# ============================================================================

train_pipeline = [
    dict(type='LoadDualImageFromFile'),
    # dict(type='CropThirdViewByBbox', use_bbox=True), # Removed for cropped dataset
    dict(type='CropHandImages', hand_img_size=128),  # ⭐ New: Crop hand images from both views
    #dict(type='RandomMaskHandImage', prob=0.3, mask_type='gray'),  # ⭐ New: Randomly mask hand images
    dict(
        type='ResizeImageDualWithHand',  # ⭐ New: Resize all images (Body + Hands)
        img_h=img_res,
        img_w=img_res,
        img_h_third=img_res_third_h,
        img_w_third=img_res_third_w,
        hand_img_size=128  # Hand images are 128x128
    ),
    dict(type='ToTensorDualWithHand'),  # ⭐ New: Convert all to tensor
    dict(
        type='NormalizeTensorDualWithHand',  # ⭐ New: Normalize all
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]),
    dict(
        type='CollectDualWithHand',  # ⭐ New: Collect keys
        keys=['pov_img', 'third_img', 'left_hand_ego_img', 'left_hand_third_img', 
              'right_hand_ego_img', 'right_hand_third_img', 'smplx_params',
              'left_hand_visibility_3rd', 'right_hand_visibility_3rd', 
              'left_hand_visibility_ego', 'right_hand_visibility_ego',
              'global_orient_6d', 'body_pose_6d', 'left_hand_pose_6d', 'right_hand_pose_6d'],
        meta_keys=['pov_image_file', 'third_image_file',
                   'smplx_body_joints', 'left_hand_local_joints', 'right_hand_local_joints',
                   'global_orient_6d', 'body_pose_6d']),
]

val_pipeline = [
    dict(type='LoadDualImageFromFile'),
    # dict(type='CropThirdViewByBbox', use_bbox=True), # Removed for cropped dataset
    dict(type='CropHandImages', hand_img_size=128),
    dict(
        type='ResizeImageDualWithHand', 
        img_h=img_res, 
        img_w=img_res,
        img_h_third=img_res_third_h,
        img_w_third=img_res_third_w,
        hand_img_size=128
    ),
    dict(type='ToTensorDualWithHand'),
    dict(
        type='NormalizeTensorDualWithHand',
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]),
    dict(
        type='CollectDualWithHand',
        keys=['pov_img', 'third_img', 'left_hand_ego_img', 'left_hand_third_img', 
              'right_hand_ego_img', 'right_hand_third_img',
              'left_hand_visibility_3rd', 'right_hand_visibility_3rd', 
              'left_hand_visibility_ego', 'right_hand_visibility_ego',
              'smplx_body_joints', 'left_hand_local_joints', 'right_hand_local_joints',
              'global_orient_6d', 'body_pose_6d', 'left_hand_pose_6d', 'right_hand_pose_6d'],
        meta_keys=['pov_image_file', 'third_image_file', 'smplx_params',
                   'smplx_body_joints', 'left_hand_local_joints', 'right_hand_local_joints',
                   'global_orient_6d', 'body_pose_6d']),
]

test_pipeline = val_pipeline

# ============================================================================
# Dataset
# ============================================================================

data = dict(
    samples_per_gpu=16,
    workers_per_gpu=4,
    val_dataloader=dict(samples_per_gpu=1),
    test_dataloader=dict(samples_per_gpu=1),
    
    train=dict(
        type='BedlamDualViewHandDataset',  # ⭐ New Dataset Class
        ann_file='/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_cropped_0115/train.pkl', # Updated PKL
        pov_img_prefix='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_ego',
        third_img_prefix='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_3rd_crop',
        data_cfg=data_cfg,
        pipeline=train_pipeline,
        test_mode=False,
    ),
    
    val=dict(
        type='BedlamDualViewHandDataset',
        ann_file='/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_cropped_0115/val.pkl',
        pov_img_prefix='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_ego',
        third_img_prefix='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_3rd_crop',
        data_cfg=data_cfg,
        pipeline=val_pipeline,
        test_mode=True,
    ),
    
    test=dict(
        type='BedlamDualViewHandDataset',
        ann_file='/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_cropped_0115/val.pkl',
        pov_img_prefix='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_ego',
        third_img_prefix='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_3rd_crop',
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
work_dir = './work_dirs/bedlam_dual_view_joint_train_with_hand_IKNet_merged_cropped_0115'  # ⭐ 新work_dir
load_from = None
resume_from = None
workflow = [('train', 1)]

find_unused_parameters = True

# ============================================================================
# Notes for Training
# ============================================================================

"""
⭐⭐⭐ 新架构说明 ⭐⭐⭐

1. 架构改变：
   - 去掉global_orient token（不再预测全局旋转）
   - Body pose head输出75维（25关节×3坐标）
   - Hand heads输出45维（15关节×3坐标，wrist-local）
   - 不需要SMPLX FK

2. Loss改变：
   - 只有shape参数loss（保留用于后续IKNet）
   - Body joints MPJPE loss (25 joints)
   - Left hand joints MPJPE loss (15 joints, wrist-local)
   - Right hand joints MPJPE loss (15 joints, wrist-local)
   - 无参数loss（body_pose, hand_pose等）

3. 优势：
   - 更直接的优化（joint space比参数space更直观）
   - 避免SMPLX参数化的约束
   - 为后续IKNet做准备（joint pos → SMPLX params）

4. 训练命令：
   Single GPU:
   python tools/train.py configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_merged.py
   
   Multi-GPU (4 GPUs):
   bash tools/dist_train.sh configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_merged.py 4

5. 与bedlam_dual_view_train.py对比：
   - backbone和fusion完全相同（可以共享预训练权重）
   - 只有head和loss不同
   - 可以直接对比两种方法的效果

6. 后续计划：
   - 当前版本：直接预测joint positions
   - 下一步：添加IKNet (joint pos → SMPLX params)
   - IKNet可以用SMPLX参数数据预训练
   - 最终：end-to-end (image → joints → params)
"""