"""
BEDLAM Dual-View Joint Prediction Test Configuration

This config tests the dual-view pose estimator that predicts joint positions directly.
"""

_base_ = ['bedlam_dual_view_joint_train_with_hand.py']

# ============================================================================
# Evaluation Configuration
# ============================================================================

evaluation = dict(
    res_folder='./work_dirs/bedlam_dual_view_joint_test',
    interval=1,
    metric=['mpjpe', 'pa-mpjpe'],
    save_best='MPJPE_body',
    rule='less',
    save_predictions=True,  # Enable saving predictions
    save_predictions_dir='./visualizations/joint_val_predictions',
    save_num_samples=20,
)

# ============================================================================
# Data Configuration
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

test_pipeline = [
    dict(type='LoadDualImageFromFile'),
    dict(type='CropThirdViewByBbox', use_bbox=True),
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
              'right_hand_ego_img', 'right_hand_third_img', 'smplx_params'],
        meta_keys=['pov_image_file', 'third_image_file',
                   'smplx_body_joints', 'left_hand_local_joints', 'right_hand_local_joints']),
]

# Use the test dataset for testing
data = dict(
    samples_per_gpu=1,
    workers_per_gpu=1,
    test=dict(
        type='BedlamDualViewHandDataset',
        ann_file='/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_dual_hand_1127/val.pkl',
        pov_img_prefix='/home/boyang_intern/images/highbmi_5000/highbmi_image_ego',
        third_img_prefix='/home/boyang_intern/images/highbmi_5000/highbmi_image_3rd',
        data_cfg=data_cfg,
        pipeline=test_pipeline,
        test_mode=True,
    )
)
