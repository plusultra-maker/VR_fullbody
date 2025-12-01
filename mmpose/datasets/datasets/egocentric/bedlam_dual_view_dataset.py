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
import torch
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
        
        # ⭐ 6D连续旋转表示（用于训练loss）
        if 'global_orient_6d' in data:
            result['global_orient_6d'] = data['global_orient_6d']  # (6,) 6D连续表示
        
        if 'body_pose_6d' in data:
            result['body_pose_6d'] = data['body_pose_6d']  # (126,) 21个关节 * 6维
        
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
        
        # ⭐ Wholebody joints (55) - for compatibility and visualization
        if 'wholebody_local_joints' in data:
            result['wholebody_local_joints'] = data['wholebody_local_joints']  # (55, 3) 以pelvis为原点
        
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
        评估模型输出（支持多种joint类型）
        
        Args:
            outputs: 模型预测结果列表
            res_folder: 结果保存文件夹
            metric: 评估指标 ('mpjpe', 'pa-mpjpe', 'ba-mpjpe', 'smplx-param-error')
        
        Returns:
            eval_results: dict，包含各项评估指标
                - MPJPE_mo2cap2: Mo2cap2 15关节MPJPE (baseline)
                - MPJPE_body: Body 25关节MPJPE ⭐ NEW
                - MPJPE_left_hand: 左手15关节MPJPE (wrist-local) ⭐ NEW
                - MPJPE_right_hand: 右手15关节MPJPE (wrist-local) ⭐ NEW
                - MPJPE_wholebody: Wholebody 55关节MPJPE (deprecated)
        """
        if not isinstance(metric, list):
            metric = [metric]
        
        allowed_metrics = self.allowed_metrics
        for m in metric:
            if m not in allowed_metrics:
                raise ValueError(f'Unsupported metric: {m}. Allowed: {allowed_metrics}')
        
        # 收集所有类型的预测和GT joints
        # Mo2cap2 (15 joints) - baseline
        pred_joints_mo2cap2 = []
        gt_joints_mo2cap2 = []
        
        # ⭐ NEW: Body (25 joints)
        pred_joints_body = []
        gt_joints_body = []
        
        # ⭐ NEW: Left hand (15 joints, wrist-local)
        pred_joints_left_hand = []
        gt_joints_left_hand = []
        
        # ⭐ NEW: Right hand (15 joints, wrist-local)
        pred_joints_right_hand = []
        gt_joints_right_hand = []
        
        # ⭐⭐⭐ NEW: End effector joints (4 joints: 脚和手腕)
        pred_joints_end = []
        gt_joints_end = []
        
        # Wholebody (55 joints) - for compatibility
        pred_joints_wholebody = []
        gt_joints_wholebody = []
        
        # ⭐ NEW: SMPLX parameters for error calculation
        pred_params = {'global_orient': [], 'body_pose': [], 'shape': [], 
                      'left_hand_pose': [], 'right_hand_pose': []}
        gt_params = {'global_orient': [], 'body_pose': [], 'shape': [], 
                    'left_hand_pose': [], 'right_hand_pose': []}
        
        for output in outputs:
            # Mo2cap2 joints (baseline comparison)
            if 'keypoints_3d_mo2cap2' in output:
                pred_batch = output['keypoints_3d_mo2cap2']
                if pred_batch.ndim == 3:  # (B, J, 3)
                    for i in range(pred_batch.shape[0]):
                        pred_joints_mo2cap2.append(pred_batch[i])
                elif pred_batch.ndim == 2:
                    pred_joints_mo2cap2.append(pred_batch)
                    
            if 'keypoints_3d_mo2cap2_gt' in output:
                gt_batch = output['keypoints_3d_mo2cap2_gt']
                if gt_batch.ndim == 3:
                    for i in range(gt_batch.shape[0]):
                        gt_joints_mo2cap2.append(gt_batch[i])
                elif gt_batch.ndim == 2:
                    gt_joints_mo2cap2.append(gt_batch)
            
            # ⭐ Body joints (25)
            if 'keypoints_3d_body' in output:
                pred_batch = output['keypoints_3d_body']
                if pred_batch.ndim == 3:
                    for i in range(pred_batch.shape[0]):
                        pred_joints_body.append(pred_batch[i])
                elif pred_batch.ndim == 2:
                    pred_joints_body.append(pred_batch)
                    
            if 'keypoints_3d_body_gt' in output:
                gt_batch = output['keypoints_3d_body_gt']
                if gt_batch.ndim == 3:
                    for i in range(gt_batch.shape[0]):
                        gt_joints_body.append(gt_batch[i])
                elif gt_batch.ndim == 2:
                    gt_joints_body.append(gt_batch)
            
            # ⭐⭐⭐ NEW: End effector joints (4 joints from body)
            # Extract indices [10, 11, 20, 21] from body joints
            if 'keypoints_3d_body' in output:
                pred_batch = output['keypoints_3d_body']
                end_joint_indices = [10, 11, 20, 21]  # left_foot, right_foot, left_wrist, right_wrist
                if pred_batch.ndim == 3:  # (B, 25, 3)
                    for i in range(pred_batch.shape[0]):
                        pred_joints_end.append(pred_batch[i, end_joint_indices, :])  # (4, 3)
                elif pred_batch.ndim == 2:  # (25, 3)
                    pred_joints_end.append(pred_batch[end_joint_indices, :])  # (4, 3)
            
            if 'keypoints_3d_body_gt' in output:
                gt_batch = output['keypoints_3d_body_gt']
                end_joint_indices = [10, 11, 20, 21]
                if gt_batch.ndim == 3:  # (B, 25, 3)
                    for i in range(gt_batch.shape[0]):
                        gt_joints_end.append(gt_batch[i, end_joint_indices, :])  # (4, 3)
                elif gt_batch.ndim == 2:  # (25, 3)
                    gt_joints_end.append(gt_batch[end_joint_indices, :])  # (4, 3)
            
            # ⭐ Left hand joints (15, wrist-local)
            if 'keypoints_3d_left_hand' in output:
                pred_batch = output['keypoints_3d_left_hand']
                if pred_batch.ndim == 3:
                    for i in range(pred_batch.shape[0]):
                        pred_joints_left_hand.append(pred_batch[i])
                elif pred_batch.ndim == 2:
                    pred_joints_left_hand.append(pred_batch)
                    
            if 'keypoints_3d_left_hand_gt' in output:
                gt_batch = output['keypoints_3d_left_hand_gt']
                if gt_batch.ndim == 3:
                    for i in range(gt_batch.shape[0]):
                        gt_joints_left_hand.append(gt_batch[i])
                elif gt_batch.ndim == 2:
                    gt_joints_left_hand.append(gt_batch)
            
            # ⭐ Right hand joints (15, wrist-local)
            if 'keypoints_3d_right_hand' in output:
                pred_batch = output['keypoints_3d_right_hand']
                if pred_batch.ndim == 3:
                    for i in range(pred_batch.shape[0]):
                        pred_joints_right_hand.append(pred_batch[i])
                elif pred_batch.ndim == 2:
                    pred_joints_right_hand.append(pred_batch)
                    
            if 'keypoints_3d_right_hand_gt' in output:
                gt_batch = output['keypoints_3d_right_hand_gt']
                if gt_batch.ndim == 3:
                    for i in range(gt_batch.shape[0]):
                        gt_joints_right_hand.append(gt_batch[i])
                elif gt_batch.ndim == 2:
                    gt_joints_right_hand.append(gt_batch)
            
            # Wholebody joints (55) - for compatibility
            if 'keypoints_3d_wholebody' in output:
                pred_batch = output['keypoints_3d_wholebody']
                if pred_batch.ndim == 3:
                    for i in range(pred_batch.shape[0]):
                        pred_joints_wholebody.append(pred_batch[i])
                elif pred_batch.ndim == 2:
                    pred_joints_wholebody.append(pred_batch)
                    
            if 'keypoints_3d_wholebody_gt' in output:
                gt_batch = output['keypoints_3d_wholebody_gt']
                if gt_batch.ndim == 3:
                    for i in range(gt_batch.shape[0]):
                        gt_joints_wholebody.append(gt_batch[i])
                elif gt_batch.ndim == 2:
                    gt_joints_wholebody.append(gt_batch)
            
            # ⭐ NEW: Collect SMPLX parameters for error metrics
            if 'smplx_params' in output:
                pred_smplx = output['smplx_params']
                for param_name in pred_params.keys():
                    if param_name in pred_smplx:
                        param_value = pred_smplx[param_name]
                        if isinstance(param_value, torch.Tensor):
                            param_value = param_value.cpu().numpy()
                        if param_value.ndim == 2:  # (B, D)
                            for i in range(param_value.shape[0]):
                                pred_params[param_name].append(param_value[i])
                        elif param_value.ndim == 1:  # (D,)
                            pred_params[param_name].append(param_value)
            
            if 'smplx_params_gt' in output:
                gt_smplx = output['smplx_params_gt']
                for param_name in gt_params.keys():
                    if param_name in gt_smplx:
                        param_value = gt_smplx[param_name]
                        if isinstance(param_value, torch.Tensor):
                            param_value = param_value.cpu().numpy()
                        if param_value.ndim == 2:  # (B, D)
                            for i in range(param_value.shape[0]):
                                gt_params[param_name].append(param_value[i])
                        elif param_value.ndim == 1:  # (D,)
                            gt_params[param_name].append(param_value)
        
        # 计算评估指标
        eval_results = {}
        
        # Mo2cap2 MPJPE (baseline)
        if len(pred_joints_mo2cap2) > 0 and len(gt_joints_mo2cap2) > 0:
            pred_joints_mo2cap2 = np.array(pred_joints_mo2cap2)
            gt_joints_mo2cap2 = np.array(gt_joints_mo2cap2)
            
            if 'mpjpe' in metric:
                mpjpe = keypoint_mpjpe(pred_joints_mo2cap2, gt_joints_mo2cap2, mask=None)
                eval_results['MPJPE_mo2cap2'] = mpjpe
                print(f"✅ Mo2cap2 MPJPE: {mpjpe:.4f} mm ({len(pred_joints_mo2cap2)} samples)")
            
            if 'pa-mpjpe' in metric:
                pa_mpjpe = keypoint_mpjpe(pred_joints_mo2cap2, gt_joints_mo2cap2, mask=None, alignment='procrustes')
                eval_results['PA-MPJPE_mo2cap2'] = pa_mpjpe
        
        # ⭐ Body MPJPE (25 joints, pelvis-centered)
        if len(pred_joints_body) > 0 and len(gt_joints_body) > 0:
            pred_joints_body = np.array(pred_joints_body)
            gt_joints_body = np.array(gt_joints_body)
            
            if 'mpjpe' in metric:
                mpjpe = keypoint_mpjpe(pred_joints_body, gt_joints_body, mask=None)
                eval_results['MPJPE_body'] = mpjpe
                print(f"✅ Body MPJPE: {mpjpe:.4f} mm ({len(pred_joints_body)} samples)")
            
            if 'pa-mpjpe' in metric:
                pa_mpjpe = keypoint_mpjpe(pred_joints_body, gt_joints_body, mask=None, alignment='procrustes')
                eval_results['PA-MPJPE_body'] = pa_mpjpe
        
        # ⭐⭐⭐ NEW: End Effector MPJPE (4 joints: 脚和手腕)
        if len(pred_joints_end) > 0 and len(gt_joints_end) > 0:
            pred_joints_end = np.array(pred_joints_end)
            gt_joints_end = np.array(gt_joints_end)
            
            if 'mpjpe' in metric:
                mpjpe = keypoint_mpjpe(pred_joints_end, gt_joints_end, mask=None)
                eval_results['MPJPE_end'] = mpjpe
                print(f"✅ End Effector MPJPE: {mpjpe:.4f} mm ({len(pred_joints_end)} samples, 4 joints: 脚+手腕)")
            
            if 'pa-mpjpe' in metric:
                pa_mpjpe = keypoint_mpjpe(pred_joints_end, gt_joints_end, mask=None, alignment='procrustes')
                eval_results['PA-MPJPE_end'] = pa_mpjpe
        
        # ⭐ Left Hand MPJPE (15 joints, wrist-local)
        if len(pred_joints_left_hand) > 0 and len(gt_joints_left_hand) > 0:
            pred_joints_left_hand = np.array(pred_joints_left_hand)
            gt_joints_left_hand = np.array(gt_joints_left_hand)
            
            if 'mpjpe' in metric:
                mpjpe = keypoint_mpjpe(pred_joints_left_hand, gt_joints_left_hand, mask=None)
                eval_results['MPJPE_left_hand'] = mpjpe
                print(f"✅ Left Hand MPJPE: {mpjpe:.4f} mm ({len(pred_joints_left_hand)} samples)")
            
            if 'pa-mpjpe' in metric:
                pa_mpjpe = keypoint_mpjpe(pred_joints_left_hand, gt_joints_left_hand, mask=None, alignment='procrustes')
                eval_results['PA-MPJPE_left_hand'] = pa_mpjpe
        
        # ⭐ Right Hand MPJPE (15 joints, wrist-local)
        if len(pred_joints_right_hand) > 0 and len(gt_joints_right_hand) > 0:
            pred_joints_right_hand = np.array(pred_joints_right_hand)
            gt_joints_right_hand = np.array(gt_joints_right_hand)
            
            if 'mpjpe' in metric:
                mpjpe = keypoint_mpjpe(pred_joints_right_hand, gt_joints_right_hand, mask=None)
                eval_results['MPJPE_right_hand'] = mpjpe
                print(f"✅ Right Hand MPJPE: {mpjpe:.4f} mm ({len(pred_joints_right_hand)} samples)")
            
            if 'pa-mpjpe' in metric:
                pa_mpjpe = keypoint_mpjpe(pred_joints_right_hand, gt_joints_right_hand, mask=None, alignment='procrustes')
                eval_results['PA-MPJPE_right_hand'] = pa_mpjpe
        
        # Wholebody MPJPE (55 joints) - for compatibility
        if len(pred_joints_wholebody) > 0 and len(gt_joints_wholebody) > 0:
            pred_joints_wholebody = np.array(pred_joints_wholebody)
            gt_joints_wholebody = np.array(gt_joints_wholebody)
            
            if 'mpjpe' in metric:
                mpjpe = keypoint_mpjpe(pred_joints_wholebody, gt_joints_wholebody, mask=None)
                eval_results['MPJPE_wholebody'] = mpjpe
                print(f"✅ Wholebody MPJPE: {mpjpe:.4f} mm ({len(pred_joints_wholebody)} samples)")
            
            if 'pa-mpjpe' in metric:
                pa_mpjpe = keypoint_mpjpe(pred_joints_wholebody, gt_joints_wholebody, mask=None, alignment='procrustes')
                eval_results['PA-MPJPE_wholebody'] = pa_mpjpe
        
        # Summary
        if len(eval_results) == 0:
            print(f"⚠️  Warning: No evaluation metrics computed")
        else:
            print(f"\n📊 Evaluation Summary:")
            for key, value in eval_results.items():
                print(f"   {key}: {value:.4f} mm")
        
        # ⭐ NEW: SMPLX Parameter Errors
        if 'smplx-param-error' in metric:
            param_errors = {}
            for param_name in ['global_orient', 'body_pose', 'shape', 'left_hand_pose', 'right_hand_pose']:
                if len(pred_params[param_name]) > 0 and len(gt_params[param_name]) > 0:
                    pred_array = np.array(pred_params[param_name])
                    gt_array = np.array(gt_params[param_name])
                    
                    # L1 error
                    l1_error = np.mean(np.abs(pred_array - gt_array))
                    param_errors[f'{param_name}_l1'] = l1_error
                    eval_results[f'Param_{param_name}_L1'] = l1_error
                    
                    # L2 error (MPJPE-style)
                    l2_error = np.sqrt(np.mean((pred_array - gt_array) ** 2))
                    param_errors[f'{param_name}_l2'] = l2_error
                    eval_results[f'Param_{param_name}_L2'] = l2_error
            
            if len(param_errors) > 0:
                print(f"\n📐 SMPLX Parameter Errors:")
                for key, value in param_errors.items():
                    print(f"   {key}: {value:.6f}")
        
        # ⭐⭐⭐ 保存预测结果用于可视化 ⭐⭐⭐
        save_predictions = kwargs.get('save_predictions', False)
        if save_predictions:
            save_dir = kwargs.get('save_predictions_dir', './visualizations/val_predictions')
            num_samples = kwargs.get('save_num_samples', 10)
            
            # 确保所有joint arrays都已经是numpy数组（即使是空的也要转换）
            # 这样在_save_predictions_for_visualization中就可以安全地使用len()和索引
            if not isinstance(pred_joints_mo2cap2, np.ndarray):
                pred_joints_mo2cap2 = np.array(pred_joints_mo2cap2) if len(pred_joints_mo2cap2) > 0 else np.array([])
            if not isinstance(gt_joints_mo2cap2, np.ndarray):
                gt_joints_mo2cap2 = np.array(gt_joints_mo2cap2) if len(gt_joints_mo2cap2) > 0 else np.array([])
            
            if not isinstance(pred_joints_wholebody, np.ndarray):
                pred_joints_wholebody = np.array(pred_joints_wholebody) if len(pred_joints_wholebody) > 0 else np.array([])
            if not isinstance(gt_joints_wholebody, np.ndarray):
                gt_joints_wholebody = np.array(gt_joints_wholebody) if len(gt_joints_wholebody) > 0 else np.array([])
            
            if not isinstance(pred_joints_left_hand, np.ndarray):
                pred_joints_left_hand = np.array(pred_joints_left_hand) if len(pred_joints_left_hand) > 0 else np.array([])
            if not isinstance(gt_joints_left_hand, np.ndarray):
                gt_joints_left_hand = np.array(gt_joints_left_hand) if len(gt_joints_left_hand) > 0 else np.array([])
            
            if not isinstance(pred_joints_right_hand, np.ndarray):
                pred_joints_right_hand = np.array(pred_joints_right_hand) if len(pred_joints_right_hand) > 0 else np.array([])
            if not isinstance(gt_joints_right_hand, np.ndarray):
                gt_joints_right_hand = np.array(gt_joints_right_hand) if len(gt_joints_right_hand) > 0 else np.array([])
            
            # ⭐ NEW: Ensure body joints are arrays
            if not isinstance(pred_joints_body, np.ndarray):
                pred_joints_body = np.array(pred_joints_body) if len(pred_joints_body) > 0 else np.array([])
            if not isinstance(gt_joints_body, np.ndarray):
                gt_joints_body = np.array(gt_joints_body) if len(gt_joints_body) > 0 else np.array([])

            self._save_predictions_for_visualization(
                outputs, save_dir, num_samples,
                pred_joints_mo2cap2, gt_joints_mo2cap2,
                pred_joints_wholebody, gt_joints_wholebody,
                pred_joints_left_hand, gt_joints_left_hand,
                pred_joints_right_hand, gt_joints_right_hand,
                pred_joints_body, gt_joints_body  # Pass body joints
            )
        
        return eval_results
    
    def _save_predictions_for_visualization(self, outputs, save_dir, num_samples,
                                           pred_mo2cap2, gt_mo2cap2,
                                           pred_wholebody, gt_wholebody,
                                           pred_left_hand, gt_left_hand,
                                           pred_right_hand, gt_right_hand,
                                           pred_body=None, gt_body=None):
        """
        保存随机样本的预测结果用于可视化
        
        Args:
            outputs: 模型输出列表
            save_dir: 保存目录
            num_samples: 随机保存的样本数量
            pred_mo2cap2, gt_mo2cap2: Mo2cap2关节预测和GT (numpy arrays)
            pred_wholebody, gt_wholebody: Wholebody关节预测和GT (numpy arrays)
            pred_left_hand, gt_left_hand: 左手local关节预测和GT (numpy arrays)
            pred_right_hand, gt_right_hand: 右手local关节预测和GT (numpy arrays)
            pred_body, gt_body: Body关节预测和GT (numpy arrays)
        """
        import os
        import pickle
        import random
        
        os.makedirs(save_dir, exist_ok=True)
        
        # 确定总样本数（使用所有非空列表的最大长度）
        total_samples = 0
        for arr_list in [pred_mo2cap2, pred_wholebody, pred_left_hand, pred_right_hand, pred_body]:
            if isinstance(arr_list, np.ndarray) and arr_list.ndim > 0 and len(arr_list) > 0:
                total_samples = max(total_samples, len(arr_list))
        
        if total_samples == 0:
            print("⚠️  Warning: No samples to save for visualization")
            return
        
        num_samples = min(num_samples, total_samples)
        selected_indices = random.sample(range(total_samples), num_samples)
        
        print(f"\n💾 Saving {num_samples} random samples for visualization...")
        
        # 收集图片路径信息（从outputs中提取）
        image_paths_list = []
        sample_idx = 0
        
        for output in outputs:
            batch_size = output.get('batch_size', 1)
            
            for i in range(batch_size):
                paths = {}
                if 'pov_image_paths' in output and i < len(output['pov_image_paths']):
                    paths['pov_image_file'] = output['pov_image_paths'][i]
                if 'third_image_paths' in output and i < len(output['third_image_paths']):
                    paths['third_image_file'] = output['third_image_paths'][i]
                image_paths_list.append(paths)
                sample_idx += 1
        
        # 收集选中样本的数据
        samples_to_save = []
        
        for idx in selected_indices:
            sample_data = {'sample_idx': idx}
            
            # 图片路径
            if idx < len(image_paths_list):
                sample_data.update(image_paths_list[idx])
            
            # Mo2cap2 joints - 添加边界检查
            if isinstance(pred_mo2cap2, np.ndarray) and pred_mo2cap2.ndim > 0:
                if idx < len(pred_mo2cap2):
                    sample_data['pred_joints_mo2cap2'] = pred_mo2cap2[idx]
            if isinstance(gt_mo2cap2, np.ndarray) and gt_mo2cap2.ndim > 0:
                if idx < len(gt_mo2cap2):
                    sample_data['gt_joints_mo2cap2'] = gt_mo2cap2[idx]
            
            # Wholebody joints - 添加边界检查
            if isinstance(pred_wholebody, np.ndarray) and pred_wholebody.ndim > 0:
                if idx < len(pred_wholebody):
                    sample_data['pred_joints_wholebody'] = pred_wholebody[idx]
            if isinstance(gt_wholebody, np.ndarray) and gt_wholebody.ndim > 0:
                if idx < len(gt_wholebody):
                    sample_data['gt_joints_wholebody'] = gt_wholebody[idx]
            
            # ⭐ Left hand local joints - 添加边界检查
            if isinstance(pred_left_hand, np.ndarray) and pred_left_hand.ndim > 0:
                if idx < len(pred_left_hand):
                    sample_data['pred_joints_left_hand'] = pred_left_hand[idx]
            if isinstance(gt_left_hand, np.ndarray) and gt_left_hand.ndim > 0:
                if idx < len(gt_left_hand):
                    sample_data['gt_joints_left_hand'] = gt_left_hand[idx]
            
            # ⭐ Right hand local joints - 添加边界检查
            if isinstance(pred_right_hand, np.ndarray) and pred_right_hand.ndim > 0:
                if idx < len(pred_right_hand):
                    sample_data['pred_joints_right_hand'] = pred_right_hand[idx]
            if isinstance(gt_right_hand, np.ndarray) and gt_right_hand.ndim > 0:
                if idx < len(gt_right_hand):
                    sample_data['gt_joints_right_hand'] = gt_right_hand[idx]
            
            # ⭐ Body joints (29 joints) - 添加边界检查
            if pred_body is not None and isinstance(pred_body, np.ndarray) and pred_body.ndim > 0:
                if idx < len(pred_body):
                    sample_data['pred_joints_body'] = pred_body[idx]
            if gt_body is not None and isinstance(gt_body, np.ndarray) and gt_body.ndim > 0:
                if idx < len(gt_body):
                    sample_data['gt_joints_body'] = gt_body[idx]

            # SMPLX参数（从outputs中提取）
            sample_counter = 0
            found = False
            
            for output in outputs:
                batch_size = output.get('batch_size', 1)
                
                for i in range(batch_size):
                    if sample_counter == idx:
                        # 预测的SMPLX参数
                        if 'smplx_params' in output:
                            sample_data['pred_smplx_params'] = {}
                            for key in ['body_pose', 'shape', 'left_hand_pose', 'right_hand_pose']:
                                if key in output['smplx_params']:
                                    param = output['smplx_params'][key]
                                    if hasattr(param, 'cpu'):
                                        sample_data['pred_smplx_params'][key] = param[i].cpu().numpy()
                                    elif isinstance(param, np.ndarray):
                                        sample_data['pred_smplx_params'][key] = param[i]
                                    else:
                                        sample_data['pred_smplx_params'][key] = param[i]
                        
                        # GT SMPLX参数
                        if 'smplx_params_gt' in output:
                            sample_data['gt_smplx_params'] = {}
                            for key in ['body_pose', 'global_orient', 'betas', 'left_hand_pose', 'right_hand_pose', 'transl']:
                                if key in output['smplx_params_gt']:
                                    param = output['smplx_params_gt'][key]
                                    if hasattr(param, 'cpu'):
                                        sample_data['gt_smplx_params'][key] = param[i].cpu().numpy()
                                    elif isinstance(param, np.ndarray):
                                        sample_data['gt_smplx_params'][key] = param[i]
                                    else:
                                        sample_data['gt_smplx_params'][key] = param[i]
                        
                        found = True
                        break
                    
                    sample_counter += 1
                
                if found:
                    break
            
            samples_to_save.append(sample_data)
        
        # 保存为PKL文件
        save_path = os.path.join(save_dir, 'val_predictions.pkl')
        with open(save_path, 'wb') as f:
            pickle.dump(samples_to_save, f)
        
        print(f"✅ Saved {len(samples_to_save)} samples to: {save_path}")
        print(f"   Run visualization: python tools/visualize_val_predictions.py --pkl {save_path}")
