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
        
        # ⭐ ALWAYS include mo2cap2_local_joints AND wholebody_local_joints for 3D joint loss
        if 'mo2cap2_local_joints' in data:
            result['mo2cap2_local_joints'] = data['mo2cap2_local_joints']
        if 'wholebody_local_joints' in data:
            result['wholebody_local_joints'] = data['wholebody_local_joints']
        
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
            **kwargs: 可选参数，包括：
                - save_predictions (bool): 是否保存预测结果
                - save_predictions_dir (str): 保存目录
                - save_num_samples (int): 保存样本数量
        
        Returns:
            eval_results: dict，包含各项评估指标和损失信息
        """
        # ⭐⭐⭐ 新增：保存预测结果用于可视化 ⭐⭐⭐
        save_predictions = kwargs.get('save_predictions', False)
        if save_predictions:
            # os, pickle, numpy already imported at top of file
            
            save_dir = kwargs.get('save_predictions_dir', './visualizations/val_predictions')
            num_samples = kwargs.get('save_num_samples', 10)
            
            os.makedirs(save_dir, exist_ok=True)
            
            # 随机选择样本索引
            total_samples = sum(output.get('batch_size', 1) for output in outputs)
            if total_samples > num_samples:
                np.random.seed(42)  # 固定随机种子以便复现
                selected_indices = set(np.random.choice(total_samples, num_samples, replace=False))
            else:
                selected_indices = set(range(total_samples))
            
            saved_samples = []
            sample_idx = 0
            
            for output in outputs:
                batch_size = output.get('batch_size', 1)
                
                for i in range(batch_size):
                    if sample_idx in selected_indices:
                        sample_data = {
                            'sample_idx': sample_idx,
                        }
                        
                        # 提取图片路径
                        if 'pov_image_paths' in output and i < len(output['pov_image_paths']):
                            sample_data['pov_image_file'] = output['pov_image_paths'][i]
                        if 'third_image_paths' in output and i < len(output['third_image_paths']):
                            sample_data['third_image_file'] = output['third_image_paths'][i]
                        
                        # 提取GT SMPLX参数
                        if 'smplx_params_gt' in output:
                            gt_params = {}
                            for key, value in output['smplx_params_gt'].items():
                                if hasattr(value, 'shape') and value.ndim > 1:
                                    gt_params[key] = value[i] if i < value.shape[0] else value
                                else:
                                    gt_params[key] = value
                            sample_data['gt_smplx_params'] = gt_params
                        
                        # 提取预测SMPLX参数
                        if 'smplx_params' in output:
                            pred_params = {}
                            for key, value in output['smplx_params'].items():
                                if hasattr(value, 'shape'):
                                    if value.ndim > 1 and i < value.shape[0]:
                                        pred_params[key] = value[i].cpu().numpy() if hasattr(value, 'cpu') else value[i]
                                    else:
                                        pred_params[key] = value.cpu().numpy() if hasattr(value, 'cpu') else value
                                else:
                                    pred_params[key] = value
                            sample_data['pred_smplx_params'] = pred_params
                        
                        # 提取GT mo2cap2 joints
                        if 'keypoints_3d_mo2cap2_gt' in output:
                            joints = output['keypoints_3d_mo2cap2_gt']
                            if joints.ndim == 3 and i < joints.shape[0]:
                                sample_data['gt_joints_mo2cap2'] = joints[i]
                            elif joints.ndim == 2:
                                sample_data['gt_joints_mo2cap2'] = joints
                        
                        # 提取预测mo2cap2 joints
                        if 'keypoints_3d_mo2cap2' in output:
                            joints = output['keypoints_3d_mo2cap2']
                            if joints.ndim == 3 and i < joints.shape[0]:
                                sample_data['pred_joints_mo2cap2'] = joints[i]
                            elif joints.ndim == 2:
                                sample_data['pred_joints_mo2cap2'] = joints
                        
                        # 提取GT wholebody joints
                        if 'keypoints_3d_wholebody_gt' in output:
                            joints = output['keypoints_3d_wholebody_gt']
                            if joints.ndim == 3 and i < joints.shape[0]:
                                sample_data['gt_joints_wholebody'] = joints[i]
                            elif joints.ndim == 2:
                                sample_data['gt_joints_wholebody'] = joints
                        
                        # 提取预测wholebody joints
                        if 'keypoints_3d_wholebody' in output:
                            joints = output['keypoints_3d_wholebody']
                            if joints.ndim == 3 and i < joints.shape[0]:
                                sample_data['pred_joints_wholebody'] = joints[i]
                            elif joints.ndim == 2:
                                sample_data['pred_joints_wholebody'] = joints
                        
                        saved_samples.append(sample_data)
                    
                    sample_idx += 1
            
            # 保存到pkl文件
            save_file = os.path.join(save_dir, 'val_predictions.pkl')
            with open(save_file, 'wb') as f:
                pickle.dump(saved_samples, f)
            
            print(f"\n⭐⭐⭐ Saved {len(saved_samples)} prediction samples to: {save_file} ⭐⭐⭐\n")
        
        if not isinstance(metric, list):
            metric = [metric]
        
        allowed_metrics = self.allowed_metrics
        for m in metric:
            if m not in allowed_metrics:
                raise ValueError(f'Unsupported metric: {m}. Allowed: {allowed_metrics}')
        
        # 收集预测和GT - 分别收集mo2cap2和wholebody
        pred_joints_mo2cap2 = []
        gt_joints_mo2cap2 = []
        pred_joints_wholebody = []
        gt_joints_wholebody = []
        pred_smplx_params = []
        gt_smplx_params = []
        
        for output in outputs:
            # ⭐ Mo2Cap2 joints (15 joints)
            if 'keypoints_3d_mo2cap2' in output:
                pred_batch = output['keypoints_3d_mo2cap2']
                if pred_batch.ndim == 3:  # (B, 15, 3)
                    for i in range(pred_batch.shape[0]):
                        pred_joints_mo2cap2.append(pred_batch[i])
                elif pred_batch.ndim == 2:  # (15, 3)
                    pred_joints_mo2cap2.append(pred_batch)
                    
            if 'keypoints_3d_mo2cap2_gt' in output:
                gt_batch = output['keypoints_3d_mo2cap2_gt']
                if gt_batch.ndim == 3:  # (B, 15, 3)
                    for i in range(gt_batch.shape[0]):
                        gt_joints_mo2cap2.append(gt_batch[i])
                elif gt_batch.ndim == 2:  # (15, 3)
                    gt_joints_mo2cap2.append(gt_batch)
            
            # ⭐ Wholebody joints (55 joints)
            if 'keypoints_3d_wholebody' in output:
                pred_batch = output['keypoints_3d_wholebody']
                if pred_batch.ndim == 3:  # (B, 55, 3)
                    for i in range(pred_batch.shape[0]):
                        pred_joints_wholebody.append(pred_batch[i])
                elif pred_batch.ndim == 2:  # (55, 3)
                    pred_joints_wholebody.append(pred_batch)
            
            if 'keypoints_3d_wholebody_gt' in output:
                gt_batch = output['keypoints_3d_wholebody_gt']
                if gt_batch.ndim == 3:  # (B, 55, 3)
                    for i in range(gt_batch.shape[0]):
                        gt_joints_wholebody.append(gt_batch[i])
                elif gt_batch.ndim == 2:  # (55, 3)
                    gt_joints_wholebody.append(gt_batch)
            
            # Collect SMPLX parameters if available
            if 'smplx_params' in output:
                smplx_batch = output['smplx_params']
                if isinstance(smplx_batch, dict):
                    # smplx_batch is a dict of lists/tensors
                    pred_smplx_params.append(smplx_batch)
            
            if 'smplx_params_gt' in output:
                smplx_gt_batch = output['smplx_params_gt']
                if isinstance(smplx_gt_batch, dict):
                    gt_smplx_params.append(smplx_gt_batch)
        
        # 计算评估指标
        eval_results = {}
        
        # ⭐ 1. Mo2Cap2 MPJPE (15 joints) - 始终计算
        if len(pred_joints_mo2cap2) > 0 and len(gt_joints_mo2cap2) > 0:
            pred_joints_mo2cap2 = np.array(pred_joints_mo2cap2)  # (N, 15, 3)
            gt_joints_mo2cap2 = np.array(gt_joints_mo2cap2)      # (N, 15, 3)
            
            print(f"✅ Mo2Cap2 Evaluation: {len(pred_joints_mo2cap2)} samples, shape={pred_joints_mo2cap2.shape}")
            
            # MPJPE (without alignment)
            if 'mpjpe' in metric or True:  # 始终计算用于记录
                mpjpe_mo2cap2 = keypoint_mpjpe(pred_joints_mo2cap2, gt_joints_mo2cap2, mask=None, alignment='none')
                if isinstance(mpjpe_mo2cap2, tuple):
                    mpjpe_mo2cap2 = mpjpe_mo2cap2[0]
                eval_results['mpjpe_mo2cap2'] = float(mpjpe_mo2cap2)
                print(f"  📊 MPJPE (Mo2Cap2-15关节): {eval_results['mpjpe_mo2cap2']:.4f} mm")
            
            # PA-MPJPE (Procrustes aligned)
            if 'pa-mpjpe' in metric or True:  # 始终计算用于记录
                pa_mpjpe_mo2cap2 = keypoint_mpjpe(pred_joints_mo2cap2, gt_joints_mo2cap2, mask=None, alignment='procrustes')
                if isinstance(pa_mpjpe_mo2cap2, tuple):
                    pa_mpjpe_mo2cap2 = pa_mpjpe_mo2cap2[0]
                eval_results['pa_mpjpe_mo2cap2'] = float(pa_mpjpe_mo2cap2)
                print(f"  📊 PA-MPJPE (Mo2Cap2-15关节, Procrustes对齐): {eval_results['pa_mpjpe_mo2cap2']:.4f} mm")
        
        # ⭐ 2. Wholebody MPJPE (55 joints) - 始终计算
        if len(pred_joints_wholebody) > 0 and len(gt_joints_wholebody) > 0:
            pred_joints_wholebody = np.array(pred_joints_wholebody)  # (N, 55, 3)
            gt_joints_wholebody = np.array(gt_joints_wholebody)      # (N, 55, 3)
            
            print(f"✅ Wholebody Evaluation: {len(pred_joints_wholebody)} samples, shape={pred_joints_wholebody.shape}")
            
            # MPJPE (without alignment)
            if 'mpjpe' in metric or True:  # 始终计算用于记录
                mpjpe_wholebody = keypoint_mpjpe(pred_joints_wholebody, gt_joints_wholebody, mask=None, alignment='none')
                if isinstance(mpjpe_wholebody, tuple):
                    mpjpe_wholebody = mpjpe_wholebody[0]
                eval_results['mpjpe_wholebody'] = float(mpjpe_wholebody)
                print(f"  📊 MPJPE (Wholebody-55关节): {eval_results['mpjpe_wholebody']:.4f} mm")
            
            # PA-MPJPE (Procrustes aligned)
            if 'pa-mpjpe' in metric or True:  # 始终计算用于记录
                pa_mpjpe_wholebody = keypoint_mpjpe(pred_joints_wholebody, gt_joints_wholebody, mask=None, alignment='procrustes')
                if isinstance(pa_mpjpe_wholebody, tuple):
                    pa_mpjpe_wholebody = pa_mpjpe_wholebody[0]
                eval_results['pa_mpjpe_wholebody'] = float(pa_mpjpe_wholebody)
                print(f"  📊 PA-MPJPE (Wholebody-55关节, Procrustes对齐): {eval_results['pa_mpjpe_wholebody']:.4f} mm")
        
        # 兼容性：保留原始mpjpe和pa-mpjpe键（使用mo2cap2作为默认）
        if 'mpjpe_mo2cap2' in eval_results:
            eval_results['mpjpe'] = eval_results['mpjpe_mo2cap2']
        if 'pa_mpjpe_mo2cap2' in eval_results:
            eval_results['pa-mpjpe'] = eval_results['pa_mpjpe_mo2cap2']
        
        # SMPLX参数误差评估
        if 'smplx-param-error' in metric and len(pred_smplx_params) > 0 and len(gt_smplx_params) > 0:
            # 计算SMPLX参数误差 (body_pose, shape, hand_pose等)
            print(f"  📊 SMPLX参数误差计算:")
            
            try:
                # 合并所有batch的参数
                all_pred_params = {}
                all_gt_params = {}
                
                for param_dict in pred_smplx_params:
                    for key, val in param_dict.items():
                        if key not in all_pred_params:
                            all_pred_params[key] = []
                        if isinstance(val, np.ndarray):
                            all_pred_params[key].append(val)
                        else:
                            all_pred_params[key].append(np.array(val))
                
                for param_dict in gt_smplx_params:
                    for key, val in param_dict.items():
                        if key not in all_gt_params:
                            all_gt_params[key] = []
                        if isinstance(val, np.ndarray):
                            all_gt_params[key].append(val)
                        else:
                            all_gt_params[key].append(np.array(val))
                
                # 计算各参数的MSE误差
                for param_name in ['body_pose', 'global_orient', 'betas', 'left_hand_pose', 'right_hand_pose']:
                    if param_name in all_pred_params and param_name in all_gt_params:
                        pred_params = np.concatenate(all_pred_params[param_name])  # (N*B, dims)
                        gt_params = np.concatenate(all_gt_params[param_name])      # (N*B, dims)
                        
                        # 计算MSE
                        mse = np.mean((pred_params - gt_params) ** 2)
                        mae = np.mean(np.abs(pred_params - gt_params))
                        
                        eval_results[f'mse_{param_name}'] = float(mse)
                        eval_results[f'mae_{param_name}'] = float(mae)
                        
                        print(f"    - {param_name}: MSE={mse:.6f}, MAE={mae:.6f}")
            
            except Exception as e:
                print(f"  ⚠️  Warning: Failed to compute SMPLX parameter errors: {e}")
        
        return eval_results
