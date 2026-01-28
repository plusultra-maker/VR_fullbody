"""
BEDLAM Dual-View Joint Prediction Inference Configuration (Equidistant Version)

Target: Infer on validation set to generate predictions for visualization.
Based on: bedlam_dual_view_joint_train_with_hand_IKNet_equidistant.py
"""

_base_ = ['../_base_/default_runtime.py']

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

model = dict(
    type='DualViewJointPoseWithHandEquidistant',
    pretrained=None,  # No need to load pretrained backbone weights during inference
    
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
        visibility_threshold=0.25,
    ),
    
    bbox_embedding_cfg=dict(
        embed_dim=768,
        bbox_3rd_human_dim=4,
        bbox_3rd_hand_dim=4,
        bbox_equid_dim=7,
    ),
    
    joint_head=dict(
        type='BodyJointNetWithIKNetGender',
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
        # ⭐ Set to None to load IKNet from full model checkpoint
        iknet_checkpoint=None,
        use_gender_in_iknet=True,
        loss_weight_ik_body=1.0,
        loss_weight_ik_hand=1.0,
    ),
    
    visibility_threshold=0.25,
    
    train_cfg=dict(),
    test_cfg=dict()
)

# ============================================================================
# Data Pipeline
# ============================================================================

test_pipeline = [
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

# ============================================================================
# Dataset
# ============================================================================

data = dict(
    samples_per_gpu=16,
    workers_per_gpu=4,
    test_dataloader=dict(samples_per_gpu=32),
    
    test=dict(
        type='BedlamDualViewHandEquidistantDataset',
        # ⭐ Use validation set for inference
        ann_file='/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_cropped_equidistant_0123/val.pkl',
        pov_img_prefix='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_ego',
        third_img_prefix='/home/boyang_intern/VR_fullbody/data/bedlam_dual/images_3rd_crop',
        data_cfg=data_cfg,
        pipeline=test_pipeline,
        test_mode=True,
        force_full_test=True,
    ),
)

# ============================================================================
# Evaluation Configuration
# ============================================================================

evaluation = dict(
    interval=1,
    metric=['mpjpe', 'pa-mpjpe', 'smplx-param-error'],
    save_best='MPJPE_body',
    rule='less',
    save_predictions=True,
    save_predictions_dir='./visualizations/equidistant_val_predictions',
    save_num_samples=1000000,  # Save all
)

# ============================================================================
# Runtime Settings
# ============================================================================

dist_params = dict(backend='nccl')
log_level = 'INFO'
work_dir = './work_dirs/bedlam_dual_view_joint_train_with_hand_IKNet_equidistant_infer'
load_from = None
resume_from = None
workflow = [('train', 1)]
