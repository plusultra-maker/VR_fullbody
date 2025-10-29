# Copyright (c) OpenMMLab. All rights reserved.
"""
BEDLAM自定义数据集：从预处理的PKL文件加载数据

数据流程：
1. 使用 scripts/dataset_preprocess/preprocess_my_bedlam_data.py 预处理原始数据
2. 生成PKL文件（包含图片路径和3D关节位置）
3. 本Dataset类加载PKL并应用pipeline变换
4. 输出给模型训练使用

PKL格式参考 renderpeople_mixamo_dataset.py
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
class MyBedlamEgoDataset(Dataset):
    """
    BEDLAM Egocentric数据集
    
    参考：RenderpeopleMixamoDataset的实现
    支持：单帧训练和评估
    """
    
    allowed_metrics = ['pa-mpjpe', 'mpjpe', 'ba-mpjpe']
    
    def __init__(self,
                 ann_file,          # PKL标注文件路径
                 img_prefix,        # 图片根目录
                 data_cfg,          # 数据配置（包含camera_param等）
                 pipeline,          # 数据处理pipeline
                 dset='bedlam_ego', # 数据集名称
                 test_mode=False):
        
        self.ann_file = ann_file
        self.img_prefix = img_prefix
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
        if self.ann_info['joint_type'] == 'smplx':
            self.dst_idxs, self.model_idxs = dset_to_body_model(
                dset=dset,
                model_type='smplx',
                use_face_contour=False
            )
    
    def load_config(self, data_cfg):
        """
        从配置加载数据集属性
        """
        self.ann_info = copy.deepcopy(data_cfg)
        self.ann_info['image_size'] = np.asarray(self.ann_info['image_size'])
    
    def load_annotations(self):
        """
        加载PKL标注文件
        
        PKL格式：
        {
            'data_list': [
                {
                    'img_path': 'seq_001/frame_0000.jpg',
                    'depth_path': None,
                    'seg_path': None,
                    'renderpeople_local_joints': (55, 3),
                    'mo2cap2_local_joints': (15, 3),
                    'smplx_params': {...}
                },
                ...
            ]
        }
        """
        print(f"📂 Loading annotations from: {self.ann_file}")
        
        with open(self.ann_file, 'rb') as f:
            data = pickle.load(f)
        
        data_list = data['data_list']
        
        # 为每个数据添加 joints_3d 字段（用于evaluate，保持和原始dataset一致）
        for item in data_list:
            # 优先使用mo2cap2关节（15个），否则使用renderpeople关节（55个）
            if 'mo2cap2_local_joints' in item:
                item['joints_3d'] = item['mo2cap2_local_joints']
            elif 'renderpeople_local_joints' in item:
                item['joints_3d'] = item['renderpeople_local_joints']
        
        # 测试模式只加载部分数据
        if self.test_mode:
            data_list = data_list[:200]
            print(f"   ⚠️  Test mode: using {len(data_list)} samples")
        
        print(f"   ✅ Loaded {len(data_list)} samples")
        
        return data_list
    
    def prepare_data(self, idx):
        """
        准备单帧数据
        
        返回dict格式：
        {
            'image_file': 图片完整路径,
            'depth_file': 深度图路径（可选）,
            'seg_file': 分割图路径（可选）,
            'keypoints_3d': 3D关节位置 (N, 3),
            'keypoints_3d_visible': 关节可见性 (N,),
            'body_pose': SMPL body pose参数 (可选),
            'betas': SMPL shape参数 (可选),
            'has_smpl': 是否有SMPL参数
        }
        """
        result = {}
        data = self.data_info[idx]
        
        # 图片路径
        result['image_file'] = os.path.join(self.img_prefix, data['img_path'])
        result['depth_file'] = os.path.join(self.img_prefix, data['depth_path']) if data.get('depth_path') else None
        result['seg_file'] = os.path.join(self.img_prefix, data['seg_path']) if data.get('seg_path') else None
        
        # 根据joint_type选择关节格式
        if self.ann_info['joint_type'] == 'mo2cap2':
            # 使用15个身体关节（不含手）
            result['keypoints_3d'] = data['mo2cap2_local_joints']
            N_joints, _ = data['mo2cap2_local_joints'].shape
            result['keypoints_3d_visible'] = np.ones([N_joints], dtype=np.float32)
            
        elif self.ann_info['joint_type'] == 'renderpeople':
            # 使用55个关节（身体+手部）
            keypoints_3d = data['renderpeople_local_joints']
            N_joints, _ = keypoints_3d.shape
            keypoints_3d_visible = np.ones([N_joints], dtype=np.float32)
            
            # 提取手部关节（如果需要单独处理）
            # 左手：22个关节的第1个（腕部）+ 接下来20个手指关节
            left_hand_keypoints_3d = np.concatenate([keypoints_3d[22:23], keypoints_3d[33:33 + 20]], axis=0)
            right_hand_keypoints_3d = np.concatenate([keypoints_3d[23:24], keypoints_3d[53:53 + 20]], axis=0)
            
            left_hand_keypoints_3d_visible = np.concatenate(
                [keypoints_3d_visible[22:23], keypoints_3d_visible[33:33 + 20]], axis=0
            )
            right_hand_keypoints_3d_visible = np.concatenate(
                [keypoints_3d_visible[23:24], keypoints_3d_visible[53:53 + 20]], axis=0
            )
            
            # 如果配置了only_hand，只使用手部关节
            if 'only_hand' in self.ann_info.keys() and self.ann_info['only_hand'] is True:
                keypoints_3d = np.concatenate([left_hand_keypoints_3d, right_hand_keypoints_3d], axis=0)
                keypoints_3d_visible = np.concatenate(
                    [left_hand_keypoints_3d_visible, right_hand_keypoints_3d_visible], axis=0
                )
            
            result['keypoints_3d'] = keypoints_3d
            result['keypoints_3d_visible'] = keypoints_3d_visible
            
        elif self.ann_info['joint_type'] == 'smplx':
            # 使用SMPLX 127个关节
            keypoints3d = np.zeros([127, 3], dtype=np.float32)
            keypoints3d_visible = np.zeros([127], dtype=np.float32)
            keypoints = data['renderpeople_local_joints']
            
            # 从renderpeople关节映射到SMPLX关节
            keypoints3d[self.model_idxs] = keypoints[self.dst_idxs]
            keypoints3d_visible[self.model_idxs] = 1
            
            result['keypoints_3d'] = keypoints3d
            result['keypoints_3d_visible'] = keypoints3d_visible
        
        # SMPL参数（如果有）
        if 'smplx_params' in data:
            smplx_params = data['smplx_params']
            # body_pose: (21, 3) -> (63,)
            if 'body_pose' in smplx_params:
                body_pose = smplx_params['body_pose']
                if body_pose.shape == (21, 3):
                    body_pose = body_pose.reshape(-1)
                result['body_pose'] = body_pose.astype(np.float32)
            else:
                result['body_pose'] = np.zeros((21 * 3), dtype=np.float32)
            
            # betas
            if 'betas' in smplx_params:
                result['betas'] = smplx_params['betas'].astype(np.float32)
            else:
                result['betas'] = np.zeros((10,), dtype=np.float32)
            
            result['has_smpl'] = 1
        else:
            result['body_pose'] = np.zeros((21 * 3), dtype=np.float32)
            result['betas'] = np.zeros((10,), dtype=np.float32)
            result['has_smpl'] = 0
        
        return result
    
    def __len__(self):
        """返回数据集大小"""
        return len(self.data_info)
    
    def __getitem__(self, idx):
        """
        获取一个样本
        
        流程：
        1. prepare_data(idx) 获取原始数据dict
        2. 添加ann_info配置
        3. 通过pipeline进行数据增强和预处理
        4. 返回处理后的数据
        """
        results = copy.deepcopy(self.prepare_data(idx))
        results['ann_info'] = self.ann_info
        return self.pipeline(results)
    
    def evaluate(self, outputs, res_folder, metric=['mpjpe', 'pa-mpjpe'], logger=None):
        """Evaluate 3D keypoint results."""
        metrics = metric if isinstance(metric, list) else [metric]
        allowed_metrics = ['mpjpe', 'pa-mpjpe', 'ba-mpjpe']
        for metric_name in metrics:
            if metric_name not in allowed_metrics:
                raise KeyError(f'metric {metric_name} is not supported, supported metrics are {allowed_metrics}')

        # 保存完整结果到pkl
        res_file = os.path.join(res_folder, 'results.pkl')
        with open(res_file, 'wb') as f:
            pickle.dump(outputs, f)

        # 计算每个指标
        evaluation_results = {}
        for metric_name in metrics:
            eval_res = self._report_metric(outputs, metric_name)
            evaluation_results.update(eval_res)

        return evaluation_results
    
    @staticmethod
    def _write_keypoint_results(keypoints, res_file):
        """将关键点结果写入文件"""
        with open(res_file, 'wb') as f:
            pickle.dump(keypoints, f)
    
    def _report_metric(self, result_list, metric_name):
        """
        Keypoint evaluation.

        Report mean per joint position error (MPJPE) and mean per joint
        position error after rigid alignment (MPJPE-PA)
        
        Args:
            result_list: List of dicts from model's forward_test, each containing:
                - 'keypoints_pred': (batch, num_joints, 3) tensor
                - 'img_metas': List of metadata dicts, each containing:
                    - 'keypoints_3d': ground truth 3D joints
                    - 'keypoints_3d_visible': visibility mask
            metric_name: 'mpjpe', 'pa-mpjpe', or 'ba-mpjpe'
        
        Returns:
            dict: {metric_name: value}
        """
        import torch
        from mmpose.core.evaluation.pose3d_eval import keypoint_mpjpe
        
        pred_joints_3d_list = []
        gt_joints_3d_list = []
        gt_joints_visible_list = []
        
        # 从outputs中提取预测和GT数据
        for pred in result_list:
            # 获取预测关节（可能是tensor或numpy）
            pred_joints_3d_item = pred['keypoints_pred']
            if torch.is_tensor(pred_joints_3d_item):
                pred_joints_3d_item = pred_joints_3d_item.detach().cpu().numpy()
            
            # pred_joints_3d_item shape: (batch, num_joints, 3)
            # 展开batch维度
            for i in range(pred_joints_3d_item.shape[0]):
                pred_joints_3d_list.append(pred_joints_3d_item[i])
            
            # 获取GT数据（在img_metas中）
            img_meta_list = pred['img_metas']
            for img_meta_item in img_meta_list:
                gt_joints_3d_item = img_meta_item['keypoints_3d']
                gt_joints_visible_item = img_meta_item['keypoints_3d_visible']
                
                gt_joints_3d_list.append(gt_joints_3d_item)
                gt_joints_visible_list.append(gt_joints_visible_item)

        # 转换为numpy数组
        pred_joints_3d = np.array(pred_joints_3d_list)  # (N, num_joints, 3)
        gt_joints_3d = np.array(gt_joints_3d_list)      # (N, num_joints, 3)
        gt_joints_visible = np.array(gt_joints_visible_list).astype(bool)  # (N, num_joints)

        assert len(pred_joints_3d[0]) == len(gt_joints_3d[0]), \
            f"Joint number mismatch: pred={len(pred_joints_3d[0])}, gt={len(gt_joints_3d[0])}"

        # 计算指标
        if metric_name == 'mpjpe':
            eval_res = keypoint_mpjpe(pred_joints_3d, gt_joints_3d, gt_joints_visible, alignment='none')
        elif metric_name == 'pa-mpjpe':
            eval_res = keypoint_mpjpe(pred_joints_3d, gt_joints_3d, gt_joints_visible, alignment='procrustes')
        elif metric_name == 'ba-mpjpe':
            eval_res = keypoint_mpjpe(pred_joints_3d, gt_joints_3d, gt_joints_visible, alignment='bone_length')
        else:
            raise KeyError(f'metric {metric_name} is not supported')
        
        return {metric_name: eval_res}