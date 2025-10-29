"""
Training Config for BEDLAM Egocentric Dataset

这个配置文件基于 configs/egofullbody/fisheye_vit/undistort_vit_heatmap_3d.py
修改为使用我们自定义的BEDLAM数据集
"""

_base_ = ['../_base_/default_runtime.py']

# ============ 模型配置 ============
# 使用FisheyeViT作为backbone + 3D热图head
model = dict(
    type='Egocentric3DPoseEstimator',  # 顶层检测器
    pretrained=None,
    backbone=dict(
        type='UndistortViT',  # FisheyeViT backbone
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
            # 鱼眼相机参数文件
            camera_param_path='mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json'
        )
    ),
    keypoint_head=dict(
        type='Heatmap3DNet',  # 3D热图回归head
        in_channels=768,
        num_deconv_layers=2,
        num_deconv_filters=(1024, 15 * 64),  # 15个身体关节 × 64深度bins
        num_deconv_kernels=(4, 4),
        heatmap_shape=(64, 64, 64),  # uvd空间分辨率
        joint_num=15,  # Mo2Cap2关节数（身体部分）
        loss_keypoint=dict(type='MPJPELoss', use_target_weight=True),
        fisheye_model_path='mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json',
    ),
    train_cfg=dict(),
    test_cfg=dict(flip_test=False)
)

# ============ 数据配置 ============
data_cfg = dict(
    image_size=[256, 256],  # 输入图像大小
    heatmap_size=[64, 64],  # 2D热图大小（如果需要）
    num_output_channels=15,  # 输出关节数
    num_joints=15,
    dataset_channel=[list(range(15))],
    inference_channel=list(range(15)),
    joint_type='mo2cap2',  # 'mo2cap2' | 'renderpeople' | 'smplx'
    # 鱼眼相机参数文件
    camera_param_path='mmpose/utils/fisheye_camera/fisheye.calibration_01_12.json',
)

# ============ Data Pipeline ============
train_pipeline = [
    # 1. 加载图片
    dict(type='LoadImageFromFile'),
    
    # 2. 生成2D投影（从3D关节投影到鱼眼图像）
    dict(type='Generate2DPose', fisheye_model_path=data_cfg['camera_param_path']),
    
    # 3. 裁剪鱼眼图像为圆形ROI（去除黑边）- BEDLAM为1024x1024
    dict(type='CropCircle', img_h=1024, img_w=1024, center=None, radius=None),
    
    # 4. Resize到模型输入大小
    dict(type='ResizeImage', img_h=256, img_w=256),
    
    # 5. 转为Tensor
    dict(type='ToTensorWithName', device='cpu', img_name='img'),
    
    # 6. 归一化
    dict(type='NormalizeTensorWithName', 
         mean=[0.485, 0.456, 0.406], 
         std=[0.229, 0.224, 0.225],
         img_name='img'),
    
    # 7. 生成2D关节confidence
    dict(type='Generate2DPoseConfidence'),
    
    # 8. 收集需要的数据字段
    dict(
        type='Collect',
        keys=['img', 'keypoints_3d', 'keypoints_3d_visible', 
              'keypoints_2d', 'keypoints_2d_visible'],
        meta_keys=['image_file']
    ),
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Generate2DPose', fisheye_model_path=data_cfg['camera_param_path']),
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
data_root = 'data/my_bedlam_ego'  # 数据根目录

data = dict(
    samples_per_gpu=32,  # batch size per GPU
    workers_per_gpu=4,   # dataloader workers
    
    train=dict(
        type='MyBedlamEgoDataset',  # 使用我们的自定义数据集
        ann_file=f'{data_root}/annotations/train_split.pkl',  # 使用分割后的训练集
        img_prefix=f'{data_root}/images',  # 图片根目录
        data_cfg=data_cfg,
        pipeline=train_pipeline,
        dset='bedlam_ego',
        test_mode=False,
    ),
    
    val=dict(
        type='MyBedlamEgoDataset',
        ann_file=f'{data_root}/annotations/val.pkl',  # 验证集PKL
        img_prefix=f'{data_root}/images',
        data_cfg=data_cfg,
        pipeline=val_pipeline,
        dset='bedlam_ego',
        test_mode=True,
    ),
    
    test=dict(
        type='MyBedlamEgoDataset',
        ann_file=f'{data_root}/annotations/test.pkl',  # 测试集PKL
        img_prefix=f'{data_root}/images',
        data_cfg=data_cfg,
        pipeline=test_pipeline,
        dset='bedlam_ego',
        test_mode=True,
    ),
)

# ============ 优化器配置 ============
# 论文使用：Adam, lr=1e-4, batch_size=128, 10 epochs
optimizer = dict(
    type='Adam',
    lr=1e-4,
)

optimizer_config = dict(grad_clip=None)

# ============ 学习率调度 ============
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.001,
    step=[8, 9]  # 在第8和第9个epoch降低学习率
)

# ============ 训练配置 ============
total_epochs = 10
log_config = dict(
    interval=50,  # 每50次迭代打印日志
    hooks=[
        dict(type='TextLoggerHook'),
        # dict(type='TensorboardLoggerHook')  # 如果需要TensorBoard
    ]
)

checkpoint_config = dict(interval=1)  # 每个epoch保存一次checkpoint

evaluation = dict(
    res_folder='./work_dirs/my_bedlam_ego_fisheye_vit',
    interval=1,  # 每个epoch评估一次
    metric=['mpjpe', 'pa-mpjpe'],  # 评估指标
)

# ============ 运行时配置 ============
dist_params = dict(backend='nccl')
log_level = 'INFO'
load_from = None  # 预训练模型路径（如果有）
resume_from = None  # 恢复训练的checkpoint路径
workflow = [('train', 1)]  # 训练1个epoch后验证

# ============ 工作目录 ============
work_dir = './work_dirs/my_bedlam_ego_fisheye_vit'

# ============ GPU配置 ============
gpu_ids = [1]  # 使用第1个GPU (GPU:1)
