"""
BEDLAM Dual-View Joint Prediction Test Configuration (RP Full Seq Subset)

Target: Infer on rp_full_seq_1000_train.pkl to generate full sequence motion NPZs.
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
    type='DualViewJointPoseWithHand',
    pretrained=None, # No need to load pretrained backbone weights during inference if loading full checkpoint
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
        # ⭐ Set to None to load IKNet from full model checkpoint (not separate IKNet ckpt)
        iknet_checkpoint=None,
        # ⭐ Set to False for old checkpoints without gender (input dims: body=97, hand=58)
        use_gender_in_iknet=False,
        loss_weight_ik_body=1.0,
        loss_weight_ik_hand=1.0,
    ),
    train_cfg=dict(),
    test_cfg=dict()
)

# ============================================================================
# Data Pipeline
# ============================================================================

test_pipeline = [
    dict(type='LoadDualImageFromFile'),
    #dict(type='CropThirdViewByBbox', use_bbox=True),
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

# ============================================================================
# Dataset
# ============================================================================

data = dict(
    samples_per_gpu=16,
    workers_per_gpu=4,
    test_dataloader=dict(samples_per_gpu=32),
    
    test=dict(
        type='BedlamDualViewHandDataset',
        # ⭐ Use the extracted RP Full Seq subset
        ann_file='/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_cropped_0115/val_fullseq.pkl',
        # ⭐ Use the merged symlink directories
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
    save_predictions_dir='./visualizations/rp_fullseq_val_predictions',
    save_num_samples=1000000, # Save all
)

# ============================================================================
# Runtime Settings
# ============================================================================

dist_params = dict(backend='nccl')
log_level = 'INFO'
work_dir = './work_dirs/bedlam_dual_view_joint_train_with_hand_IKNet_merged_cropped_fullseq_infer_val'
load_from = None
resume_from = None
workflow = [('train', 1)]
