# Copyright (c) OpenMMLab. All rights reserved.
"""
BEDLAM Dual-View数据集：支持POV和3rd双视角输入

数据流程：
1. 使用 scripts/dataset_preprocess/preprocess_bedlam_dual_data.py 预处理原始数据
2. 生成包含双视角路径的PKL文件
3. 本Dataset类加载PKL并应用pipeline变换（支持双图）
4. 输出给双视角模型训练使用

关键特性：
- 支持POV和3rd双视角同步输入
- 训练目标：SMPLX参数（端到端）
- 评估指标：3D关节MPJPE
"""

import copy
import os
import pickle
import numpy as np
from torch.utils.data import Dataset

from mmpose.core.evaluation.pose3d_eval import keypoint_mpjpe
from mmpose.datasets.pipelines import Compose
from mmpose.utils.visualization.skeleton import Skeleton
from .joint_converter import dset_to_body_model
from ...builder import DATASETS


@DATASETS.register_module()
class BedlamDualViewDataset(Dataset):
    """
    BEDLAM Dual-View数据集
    
    参考：MyBedlamEgoDataset的实现
    支持：双视角（POV + 3rd）训练和评估
    """
    
    allowed_metrics = ['pa-mpjpe', 'mpjpe', 'ba-mpjpe', 'smplx-param-error']
    
    def __init__(self,
                 ann_file,              # PKL标注文件路径
                 pov_img_prefix,        # POV图片根目录
                 third_img_prefix,      # 3rd图片根目录
                 data_cfg,              # 数据配置
                 pipeline,              # 数据处理pipeline
                 dset='bedlam_dual',    # 数据集名称
                 test_mode=False):
        
        self.ann_file = ann_file
        self.pov_img_prefix = pov_img_prefix
        self.third_img_prefix = third_img_prefix
        self.data_cfg = copy.deepcopy(data_cfg)
        self.pipeline = pipeline
        self.test_mode = test_mode
        self.dset = dset
        self.ann_info = {}
        
        # 加载配置
        self.load_config(self.data_cfg)
        
        # 加载鱼眼相机模型（用于2D投影）
        self.skeleton = Skeleton(self.ann_info['camera_param_path'])
        
        # 加载标注数据
        self.data_info = self.load_annotations()
        
        # 初始化pipeline
        self.pipeline = Compose(pipeline)
        
        # 如果需要SMPLX关节格式，设置关节映射
        if self.ann_info.get('joint_type') == 'smplx':
            self.dst_idxs, self.model_idxs = dset_to_body_model(
                dset=dset,
                model_type='smplx',
                use_face_contour=False
            )
    
    def load_config(self, data_cfg):
        """从配置加载数据集属性"""
        self.ann_info = copy.deepcopy(data_cfg)
        self.ann_info['image_size'] = np.asarray(self.ann_info['image_size'])
    
    def load_annotations(self):
        """
        加载PKL标注文件
        
        PKL格式：
        {
            'data_list': [
                {
                    'pov_img_path': 'seq_000000_frame_0002_ego.png',
                    '3rd_img_path': 'seq_000000_frame_0002_3rd.png',
                    'smplx_params': {...},
                    'mo2cap2_local_joints': (15, 3),
                    'renderpeople_local_joints': (55, 3),
                },
                ...
            ]
        }
        """
        print(f"📂 Loading dual-view annotations from: {self.ann_file}")
        
        with open(self.ann_file, 'rb') as f:
            data = pickle.load(f)
        
        data_list = data['data_list']
        
        # 为每个数据添加 joints_3d 字段（用于evaluate）
        for item in data_list:
            # 优先使用mo2cap2关节（15个身体关节）
            if 'mo2cap2_local_joints' in item:
                item['joints_3d'] = item['mo2cap2_local_joints']
            elif 'renderpeople_local_joints' in item:
                item['joints_3d'] = item['renderpeople_local_joints']
        
        # 测试模式只加载部分数据
        if self.test_mode:
            data_list = data_list[:200]
            print(f"   ⚠️  Test mode: using {len(data_list)} samples")
        
        print(f"   ✅ Loaded {len(data_list)} dual-view samples")
        
        return data_list
    
    def prepare_data(self, idx):
        """
        准备单帧双视角数据
        
        返回dict格式：
        {
            'pov_image_file': POV图片完整路径,
            'third_image_file': 3rd图片完整路径,
            'depth_file': 深度图路径（可选）,
            'seg_file': 分割图路径（可选）,
            
            # 训练目标：SMPLX参数
            'smplx_params': {
                'body_pose': (63,),
                'betas': (10,),
                'global_orient': (3,),
                'transl': (3,),
                'left_hand_pose': (45,),
                'right_hand_pose': (45,),
            },
            
            # 评估用：3D关节
            'keypoints_3d': (N, 3),
            'keypoints_3d_visible': (N,),
        }
        """
        result = {}
        data = self.data_info[idx]
        
        # 双视角图片路径
        result['pov_image_file'] = os.path.join(self.pov_img_prefix, data['pov_img_path'])
        result['third_image_file'] = os.path.join(self.third_img_prefix, data['3rd_img_path'])
        
        # TEMPORARY: For single-view pipeline, add 'image_file' pointing to POV
        result['image_file'] = result['pov_image_file']
        
        # 可选路径
        result['depth_file'] = None
        result['seg_file'] = None
        
        # SMPLX参数（训练目标）
        if 'smplx_params' in data:
            result['smplx_params'] = data['smplx_params']
            result['has_smplx'] = True
        else:
            result['has_smplx'] = False
        
        # 3D关节（用于评估）
        # 根据joint_type选择关节格式
        joint_type = self.ann_info.get('joint_type', 'mo2cap2')
        
        # ALWAYS include mo2cap2_local_joints for 3D joint loss (baseline对比)
        if 'mo2cap2_local_joints' in data:
            result['mo2cap2_local_joints'] = data['mo2cap2_local_joints']
        
        # ⭐ 新增：拆分的关节GT（用于更精准的hand pose优化）
        if 'smplx_body_joints' in data:
            result['smplx_body_joints'] = data['smplx_body_joints']  # (25, 3) 以pelvis为原点
        
        if 'left_hand_local_joints' in data:
            result['left_hand_local_joints'] = data['left_hand_local_joints']  # (15, 3) 以left_wrist为原点
        
        if 'right_hand_local_joints' in data:
            result['right_hand_local_joints'] = data['right_hand_local_joints']  # (15, 3) 以right_wrist为原点
        
        if joint_type == 'mo2cap2':
            # 使用15个身体关节
            result['keypoints_3d'] = data['mo2cap2_local_joints']
            N_joints = data['mo2cap2_local_joints'].shape[0]
            result['keypoints_3d_visible'] = np.ones([N_joints], dtype=np.float32)
            
        elif joint_type == 'renderpeople':
            # 使用55个关节（身体+手部）
            keypoints_3d = data['renderpeople_local_joints']
            N_joints = keypoints_3d.shape[0]
            keypoints_3d_visible = np.ones([N_joints], dtype=np.float32)
            
            # 如果配置了only_hand，只使用手部关节
            if self.ann_info.get('only_hand', False):
                # 提取手部关节
                left_hand_keypoints_3d = np.concatenate([keypoints_3d[22:23], keypoints_3d[33:53]], axis=0)
                right_hand_keypoints_3d = np.concatenate([keypoints_3d[23:24], keypoints_3d[53:73]], axis=0)
                
                keypoints_3d = np.concatenate([left_hand_keypoints_3d, right_hand_keypoints_3d], axis=0)
                keypoints_3d_visible = np.ones([keypoints_3d.shape[0]], dtype=np.float32)
            
            result['keypoints_3d'] = keypoints_3d
            result['keypoints_3d_visible'] = keypoints_3d_visible
            
        elif joint_type == 'smplx':
            # 使用SMPLX 127个关节
            keypoints3d = np.zeros([127, 3], dtype=np.float32)
            keypoints3d_visible = np.zeros([127], dtype=np.float32)
            keypoints = data['renderpeople_local_joints']
            
            # 从renderpeople关节映射到SMPLX关节
            keypoints3d[self.model_idxs] = keypoints[self.dst_idxs]
            keypoints3d_visible[self.model_idxs] = 1
            
            result['keypoints_3d'] = keypoints3d
            result['keypoints_3d_visible'] = keypoints3d_visible
        
        return result
    
    def __len__(self):
        """返回数据集大小"""
        return len(self.data_info)
    
    def __getitem__(self, idx):
        """获取一个样本数据"""
        data = self.prepare_data(idx)
        return self.pipeline(data)
    
    def evaluate(self, outputs, res_folder, metric='mpjpe', **kwargs):
        """
        评估模型输出
        
        Args:
            outputs: 模型预测结果列表
            res_folder: 结果保存文件夹
            metric: 评估指标 ('mpjpe', 'pa-mpjpe', 'ba-mpjpe', 'smplx-param-error')
        
        Returns:
            eval_results: dict，包含各项评估指标
        """
        if not isinstance(metric, list):
            metric = [metric]
        
        allowed_metrics = self.allowed_metrics
        for m in metric:
            if m not in allowed_metrics:
                raise ValueError(f'Unsupported metric: {m}. Allowed: {allowed_metrics}')
        
        # 收集预测和GT
        pred_joints = []
        gt_joints = []
        
        for output in outputs:
            # Each output is a dict with batch results
            if 'keypoints_3d' in output:
                # output['keypoints_3d'] is (B, J, 3) numpy array
                pred_batch = output['keypoints_3d']
                if pred_batch.ndim == 3:  # (B, J, 3)
                    for i in range(pred_batch.shape[0]):
                        pred_joints.append(pred_batch[i])  # (J, 3)
                elif pred_batch.ndim == 2:  # (J, 3) - single sample
                    pred_joints.append(pred_batch)
                    
            if 'keypoints_3d_gt' in output:
                # output['keypoints_3d_gt'] is (B, J, 3) numpy array
                gt_batch = output['keypoints_3d_gt']
                if gt_batch.ndim == 3:  # (B, J, 3)
                    for i in range(gt_batch.shape[0]):
                        gt_joints.append(gt_batch[i])  # (J, 3)
                elif gt_batch.ndim == 2:  # (J, 3) - single sample
                    gt_joints.append(gt_batch)
        
        if len(pred_joints) == 0 or len(gt_joints) == 0:
            print(f"⚠️  Warning: No predictions or ground truth found (pred: {len(pred_joints)}, gt: {len(gt_joints)})")
            return {}
        
        pred_joints = np.array(pred_joints)  # (N, J, 3)
        gt_joints = np.array(gt_joints)      # (N, J, 3)
        
        print(f"✅ Evaluation: {len(pred_joints)} samples, pred_shape={pred_joints.shape}, gt_shape={gt_joints.shape}")
        
        # 计算评估指标
        eval_results = {}
        
        if 'mpjpe' in metric:
            mpjpe = keypoint_mpjpe(pred_joints, gt_joints, mask=None)
            eval_results['MPJPE'] = mpjpe
        
        if 'pa-mpjpe' in metric:
            pa_mpjpe = keypoint_mpjpe(pred_joints, gt_joints, mask=None, alignment='procrustes')
            eval_results['PA-MPJPE'] = pa_mpjpe
        
        # TODO: 添加SMPLX参数误差评估
        if 'smplx-param-error' in metric:
            # 计算body_pose, betas等参数的误差
            pass
        
        return eval_results
