"""
BEDLAM Quick Debug Config
快速调试配置 - 减少样本数量，快速测试训练+验证流程
"""

_base_ = ['../_base_/default_runtime.py']

# ============ 模型配置 ============
model = dict(
    type='Egocentric3DPoseEstimator',
    pretrained=None,
    backbone=dict(
        type='UndistortViT',
        img_size=(256, 256),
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
            patch_num_horizontal=16,
            patch_num_vertical=16,
            camera_param_path='mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json'
        )
    ),
    keypoint_head=dict(
        type='Heatmap3DNet',
        in_channels=768,
        num_deconv_layers=2,
        num_deconv_filters=(1024, 15 * 64),
        num_deconv_kernels=(4, 4),
        heatmap_shape=(64, 64, 64),
        joint_num=15,
        loss_keypoint=dict(type='MPJPELoss', use_target_weight=True),
        fisheye_model_path='mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json',
    ),
    train_cfg=dict(),
    test_cfg=dict(flip_test=False)
)

# ============ 数据配置 ============
fisheye_camera_path = 'mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json'

data_cfg = dict(
    image_size=[256, 256],
    heatmap_size=[64, 64],
    num_output_channels=15,
    num_joints=15,
    dataset_channel=[list(range(15))],
    inference_channel=list(range(15)),
    joint_type='mo2cap2',
    camera_param_path=fisheye_camera_path,
)

# ============ Data Pipeline ============
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Generate2DPose', fisheye_model_path=fisheye_camera_path),
    dict(type='CropCircle', img_h=1024, img_w=1024, center=None, radius=None),
    dict(type='ResizeImage', img_h=256, img_w=256),
    dict(type='ToTensorWithName', device='cpu', img_name='img'),
    dict(type='NormalizeTensorWithName', 
         mean=[0.485, 0.456, 0.406], 
         std=[0.229, 0.224, 0.225],
         img_name='img'),
    dict(type='Generate2DPoseConfidence'),
    dict(
        type='Collect',
        keys=['img', 'keypoints_3d', 'keypoints_3d_visible', 
              'keypoints_2d', 'keypoints_2d_visible'],
        meta_keys=['image_file']
    ),
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Generate2DPose', fisheye_model_path=fisheye_camera_path),
    dict(type='CropCircle', img_h=1024, img_w=1024),
    dict(type='ResizeImage', img_h=256, img_w=256),
    dict(type='ToTensorWithName', device='cpu', img_name='img'),
    dict(type='NormalizeTensorWithName', 
         mean=[0.485, 0.456, 0.406], 
         std=[0.229, 0.224, 0.225],
         img_name='img'),
    dict(type='Generate2DPoseConfidence'),
    dict(
        type='Collect',
        keys=['img', 'keypoints_3d', 'keypoints_3d_visible'],
        meta_keys=['image_file']
    ),
]

test_pipeline = val_pipeline

# ============ 数据集配置 ============
data_root = 'data/my_bedlam_ego'

# ⚡ DEBUG: 使用验证集作为训练集，快速测试
data = dict(
    samples_per_gpu=8,  # 减小batch size
    workers_per_gpu=2,
    
    train=dict(
        type='MyBedlamEgoDataset',
        ann_file=f'{data_root}/annotations/val.pkl',  # ⚡ 使用小数据集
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
    lr=1e-4,
)

optimizer_config = dict(grad_clip=None)

# ============ 学习率调度 ============
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=50,  # ⚡ 减少warmup
    warmup_ratio=0.001,
    step=[8, 9]
)

# ============ 训练配置 ============
total_epochs = 2  # ⚡ 只训练2个epoch测试

log_config = dict(
    interval=10,  # ⚡ 每10次迭代打印日志
    hooks=[
        dict(type='TextLoggerHook'),
    ]
)

checkpoint_config = dict(interval=1)

evaluation = dict(
    res_folder='./work_dirs/bedlam_debug',
    interval=1,  # 每个epoch评估一次
    metric=['mpjpe', 'pa-mpjpe'],
)

# ============ 运行时配置 ============
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None
resume_from = None
workflow = [('train', 1)]

# ============ 工作目录 ============
work_dir = './work_dirs/bedlam_debug'

# ============ GPU配置 ============
gpu_ids = [0]  # 使用GPU 0
