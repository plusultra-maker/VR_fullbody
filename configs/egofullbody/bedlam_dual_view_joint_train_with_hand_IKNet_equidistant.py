"""
BEDLAM Dual-View Joint Prediction Training Configuration (Equidistant Version)

⭐⭐⭐ 基于 bedlam_dual_view_joint_train_with_hand_IKNet_merged_cropped.py ⭐⭐⭐
⭐⭐⭐ 支持新的Equidistant预处理数据格式 ⭐⭐⭐

新增功能 (1.23):
1. Gender处理: IKNet输入包含gender token
2. BBox Embedding: 3rd view human/hand bbox + Equidistant hand bbox
3. Equidistant Hand Crop: 基于球面坐标的手部crop
4. 可见性过滤: 基于visibility阈值过滤训练样本

数据格式 (新PKL):
- gender: 'male' or 'female'
- bbox_3rd_norm: {center_x, center_y, width, height}
- left_hand_bbox_3rd_norm, right_hand_bbox_3rd_norm: 归一化手部bbox
- bbox_ego_left_hand_equid, bbox_ego_right_hand_equid: Equidistant球面bbox
- ego_camera_pose: {position, rotation_w2c, rotation_rotvec, translation_w2c}
- left_hand_visibility_ego/3rd, right_hand_visibility_ego/3rd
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
    res_folder='./work_dirs/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant',
    interval=1,
    metric=['mpjpe', 'pa-mpjpe', 'smplx-param-error'],
    save_best='MPJPE_body',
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
        dict(type='TensorboardLoggerHook')
    ])

# ============================================================================
# Model Configuration
# ============================================================================

# Common settings
img_res = 256
img_res_third_h = 256
img_res_third_w = 192

fisheye_camera_path = '/home/boyang_intern/VR_fullbody/mmpose/utils/fisheye_camera/fisheye.calibration_1024x1024.json'

# Equidistant camera config (for Ego View)
equidistant_cfg = dict(
    focal_length=326.0,  # f for r = f * theta
    img_w=1024,
    img_h=1024,
    cx=512.0,
    cy=512.0,
)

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

# ⭐⭐⭐ Model: DualViewJointPoseWithHandEquidistant (支持Equidistant手部crop和BBox Embedding) ⭐⭐⭐
model = dict(
    type='DualViewJointPoseWithHandEquidistant',
    
    # Pretrained weights
    pretrained={
        'pov_backbone': 'pretrained_models/vitpose_base_wholebody_converted_standard.pth',
        'third_backbone': 'pretrained_models/vitpose_base_wholebody_converted_standard.pth',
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
        num_task_tokens=2,
    ),
    
    fusion_neck=dict(
        type='CrossViewFusion',
        embed_dim=768,
        num_layers=3,
        num_heads=12,
        mlp_ratio=4.0,
        dropout=0.1,
        use_view_embedding=True,
        visibility_threshold=0.25,  # ⭐ Mask attention for hands with visibility < 0.25
    ),
    
    # ⭐⭐⭐ NEW: BBox Embedding Configuration ⭐⭐⭐
    bbox_embedding_cfg=dict(
        embed_dim=768,
        # 3rd Human BBox: 4D input (center_x, center_y, width, height)
        bbox_3rd_human_dim=4,
        # 3rd Hand BBox: 4D input (same format)
        bbox_3rd_hand_dim=4,
        # Equidistant Hand BBox: 7D input 
        # (theta_center, phi_center, delta_theta, delta_pixel_radial, delta_pixel_perp, r_center, cos_theta)
        bbox_equid_dim=7,
    ),
    
    joint_head=dict(
        type='BodyJointNetWithIKNetGender',  # ⭐ Updated to support gender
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
        num_body_joints=25,
        num_hand_joints=15,
        # IKNet Configuration
        iknet_checkpoint='/home/boyang_intern/VR_fullbody/checkpoints/iknet_pretrain/iknet_final.pth',
        use_gender_in_iknet=True,  # ⭐ Enable gender input
        loss_weight_ik_body=1.0,
        loss_weight_ik_hand=1.0,
    ),
    
    # ⭐⭐⭐ Visibility Filtering ⭐⭐⭐
    visibility_threshold=0.25,  # Filter hands with visibility < 0.25
    
    train_cfg=dict(),
    test_cfg=dict()
)

# ============================================================================
# Data Pipeline
# ============================================================================

train_pipeline = [
    dict(type='LoadDualImageFromFile'),
    # ⭐⭐⭐ NEW: Equidistant Hand Crop for Ego View + Standard Crop for 3rd View ⭐⭐⭐
    dict(
        type='CropHandImagesEquidistant', 
        hand_img_size=128,
        equidistant_cfg=equidistant_cfg,
        use_equidistant_for_ego=True,  # Use equidistant crop for ego hand
    ),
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
        type='CollectDualWithHandEquidistant',  # ⭐ Updated collector
        keys=[
            'pov_img', 'third_img', 
            'left_hand_ego_img', 'left_hand_third_img', 
            'right_hand_ego_img', 'right_hand_third_img', 
            'smplx_params',
            # Visibility
            'left_hand_visibility_3rd', 'right_hand_visibility_3rd', 
            'left_hand_visibility_ego', 'right_hand_visibility_ego',
            # 6D rotations
            'global_orient_6d', 'body_pose_6d', 'left_hand_pose_6d', 'right_hand_pose_6d',
            # ⭐ NEW: Gender
            'gender',
            # ⭐ NEW: Normalized BBox
            'bbox_3rd_norm', 
            'left_hand_bbox_3rd_norm', 'right_hand_bbox_3rd_norm',
            # ⭐ NEW: Equidistant BBox
            'bbox_ego_left_hand_equid', 'bbox_ego_right_hand_equid',
        ],
        meta_keys=[
            'pov_image_file', 'third_image_file',
            'smplx_body_joints', 'left_hand_local_joints', 'right_hand_local_joints',
            'global_orient_6d', 'body_pose_6d',
            # ⭐ NEW: Ego camera pose (for future 2D reprojection loss)
            'ego_camera_pose',
        ]),
]

val_pipeline = [
    dict(type='LoadDualImageFromFile'),
    dict(
        type='CropHandImagesEquidistant', 
        hand_img_size=128,
        equidistant_cfg=equidistant_cfg,
        use_equidistant_for_ego=True,
    ),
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
        type='CollectDualWithHandEquidistant',
        keys=[
            'pov_img', 'third_img', 
            'left_hand_ego_img', 'left_hand_third_img', 
            'right_hand_ego_img', 'right_hand_third_img',
            'left_hand_visibility_3rd', 'right_hand_visibility_3rd', 
            'left_hand_visibility_ego', 'right_hand_visibility_ego',
            'smplx_body_joints', 'left_hand_local_joints', 'right_hand_local_joints',
            'global_orient_6d', 'body_pose_6d', 'left_hand_pose_6d', 'right_hand_pose_6d',
            'gender',
            'bbox_3rd_norm', 
            'left_hand_bbox_3rd_norm', 'right_hand_bbox_3rd_norm',
            'bbox_ego_left_hand_equid', 'bbox_ego_right_hand_equid',
        ],
        meta_keys=[
            'pov_image_file', 'third_image_file', 'smplx_params',
            'smplx_body_joints', 'left_hand_local_joints', 'right_hand_local_joints',
            'global_orient_6d', 'body_pose_6d',
            'ego_camera_pose',
        ]),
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
        type='BedlamDualViewHandEquidistantDataset',  # ⭐ Updated Dataset Class
        ann_file='/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_cropped_equidistant_0123/train.pkl',  # train split
        pov_img_prefix='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_ego',
        third_img_prefix='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_3rd_crop',
        data_cfg=data_cfg,
        pipeline=train_pipeline,
        test_mode=False,
        visibility_threshold=0.25,  # ⭐ Filter samples with hand visibility < 0.25
    ),
    
    val=dict(
        type='BedlamDualViewHandEquidistantDataset',
        ann_file='/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_cropped_equidistant_0123/val.pkl',
        pov_img_prefix='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_ego',
        third_img_prefix='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_3rd_crop',
        data_cfg=data_cfg,
        pipeline=val_pipeline,
        test_mode=True,
    ),
    
    test=dict(
        type='BedlamDualViewHandEquidistantDataset',
        ann_file='/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_cropped_equidistant_0123/val.pkl',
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
work_dir = './work_dirs/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant'
load_from = None
resume_from = None
workflow = [('train', 1)]

find_unused_parameters = True

# ============================================================================
# Notes
# ============================================================================

"""
⭐⭐⭐ Equidistant Version Changes ⭐⭐⭐

1. 新数据字段支持:
   - gender: 'male' / 'female'
   - bbox_3rd_norm: 归一化的3rd view human bbox
   - left/right_hand_bbox_3rd_norm: 归一化的3rd view hand bbox
   - bbox_ego_left/right_hand_equid: Equidistant球面坐标的ego view hand bbox
   - ego_camera_pose: Ego相机位姿 (用于未来2D重投影loss)

2. BBox Embedding:
   - BBoxEmbedding3rd: 4D → embed_dim (human bbox)
   - BBoxEmbedding3rdHand: 4D → embed_dim (hand bbox)
   - EquidistantBBoxEmbedding: 7D → embed_dim (equidistant hand bbox)

3. Equidistant Hand Crop:
   - 基于 (theta_center, phi_center, delta_theta) 进行球面坐标crop
   - 保证Up方向沿半径向外
   - 使用cv2.remap进行插值

4. Gender in IKNet:
   - Body IKNet: joints + gender_token
   - Hand IKNet: hand_joints + elbow + gender_token
   - FK使用对应gender的SMPLX模型

5. 可见性过滤:
   - visibility < 0.25 的手部数据被mask或跳过

训练命令:
   python tools/train.py configs/egofullbody/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant.py
"""
