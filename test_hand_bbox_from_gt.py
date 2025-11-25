"""
测试从SMPL-X GT关键点提取手部bbox

思路：
1. 从SMPL-X提取手部3D关键点（左手右手各21个）
2. 使用相机参数投影到2D
3. 使用_create_hand_bbox计算bbox
"""

import torch
import numpy as np
import cv2
import os
import pickle


def create_hand_bbox(hand_keypoints_2d, enlarge_scale=1.3):
    """
    从手部2D关键点创建bbox
    参考: mmpose/datasets/pipelines/ego_hand_crop_transform.py
    
    Args:
        hand_keypoints_2d: (21, 2) numpy array
        enlarge_scale: bbox放大系数
    
    Returns:
        bbox: [x1, y1, x2, y2] (XYXY格式)
    """
    if hand_keypoints_2d.shape[0] == 0:
        return None
    
    # 计算min/max
    bbox = np.zeros(4)
    bbox[0:2] = np.min(hand_keypoints_2d, axis=0)  # x_min, y_min
    bbox[2:4] = np.max(hand_keypoints_2d, axis=0)  # x_max, y_max
    
    # 计算bbox中心和尺寸
    bbox_w = bbox[2] - bbox[0]
    bbox_h = bbox[3] - bbox[1]
    bbox_center = np.array([bbox[0] + bbox_w / 2, bbox[1] + bbox_h / 2])
    bbox_size = max(bbox_w, bbox_h) * enlarge_scale
    
    # 生成正方形bbox
    bbox[0:2] = bbox_center - bbox_size / 2  # x1, y1
    bbox[2:4] = bbox_center + bbox_size / 2  # x2, y2
    
    return bbox


def extract_hand_keypoints_from_smplx(smplx_joints):
    """
    从SMPL-X 127关节提取手部关键点
    
    SMPL-X关节顺序（前55个wholebody）：
    - 左手wrist: 20
    - 左手15个关节: 25-39
    - 右手wrist: 21
    - 右手15个关节: 40-54
    
    手部21关节 = wrist (1) + 手指15个关节 (15) + 5个MCP (5)
    
    Args:
        smplx_joints: (127, 3) numpy array
    
    Returns:
        left_hand_joints: (21, 3)
        right_hand_joints: (21, 3)
    """
    # 提取wrist和手指关节
    left_wrist = smplx_joints[20:21]  # (1, 3)
    left_hand_fingers = smplx_joints[25:40]  # (15, 3)
    
    right_wrist = smplx_joints[21:22]  # (1, 3)
    right_hand_fingers = smplx_joints[40:55]  # (15, 3)
    
    # 注意：SMPL-X的手部只有15个关节（不包含MCP）
    # 如果需要21关节，需要从手部模型推断MCP位置
    # 这里我们只使用wrist + 15个手指关节 = 16个
    left_hand_joints = np.concatenate([left_wrist, left_hand_fingers], axis=0)  # (16, 3)
    right_hand_joints = np.concatenate([right_wrist, right_hand_fingers], axis=0)  # (16, 3)
    
    return left_hand_joints, right_hand_joints


def project_3d_to_2d(joints_3d, cam_R, cam_T, cam_K):
    """
    将3D关节投影到2D图像
    
    Args:
        joints_3d: (N, 3) numpy array，世界坐标系
        cam_R: (3, 3) 旋转矩阵
        cam_T: (3,) 平移向量
        cam_K: (3, 3) 相机内参
    
    Returns:
        joints_2d: (N, 2) numpy array
    """
    # 转换到相机坐标系
    joints_cam = (cam_R @ joints_3d.T).T + cam_T  # (N, 3)
    
    # 投影到图像平面
    joints_2d_homo = (cam_K @ joints_cam.T).T  # (N, 3)
    joints_2d = joints_2d_homo[:, :2] / joints_2d_homo[:, 2:3]  # (N, 2)
    
    return joints_2d


def test_hand_bbox_extraction():
    """测试从特定图像提取手部bbox"""
    
    # 测试图像路径
    test_cases = [
        {
            'name': 'POV view',
            'img_path': 'data/bedlam_processed/ego_syn_train_images_compressed/seq_002669_frame_0115_ego.png',
            'pkl_path': 'data/bedlam_processed/bedlam_ego_syn_train.pkl',
            'view': 'pov'
        },
        {
            'name': '3rd view',
            'img_path': 'data/bedlam_processed/3rd_syn_train_images_compressed/seq_000000_frame_0210_3rd.png',
            'pkl_path': 'data/bedlam_processed/bedlam_3rd_syn_train.pkl',
            'view': '3rd'
        }
    ]
    
    for test_case in test_cases:
        print(f"\n{'='*60}")
        print(f"Testing: {test_case['name']}")
        print(f"Image: {test_case['img_path']}")
        print(f"{'='*60}")
        
        # 检查文件是否存在
        if not os.path.exists(test_case['img_path']):
            print(f"❌ Image not found: {test_case['img_path']}")
            continue
        
        if not os.path.exists(test_case['pkl_path']):
            print(f"❌ PKL not found: {test_case['pkl_path']}")
            continue
        
        # 读取图像
        img = cv2.imread(test_case['img_path'])
        if img is None:
            print(f"❌ Failed to read image")
            continue
        
        img_h, img_w = img.shape[:2]
        print(f"✓ Image loaded: {img_w}x{img_h}")
        
        # 读取PKL数据
        with open(test_case['pkl_path'], 'rb') as f:
            data = pickle.load(f)
        
        # 查找对应的数据项
        img_name = os.path.basename(test_case['img_path'])
        data_item = None
        
        for item in data['data_list']:
            if test_case['view'] == 'pov' and item['pov_img_path'] == img_name:
                data_item = item
                break
            elif test_case['view'] == '3rd' and item['3rd_img_path'] == img_name:
                data_item = item
                break
        
        if data_item is None:
            print(f"❌ Data item not found for {img_name}")
            continue
        
        print(f"✓ Data item found")
        
        # 检查是否有相机参数
        if test_case['view'] == 'pov':
            if 'cam_R_pov' not in data_item or 'cam_T_pov' not in data_item or 'cam_K_pov' not in data_item:
                print(f"❌ Camera parameters not found for POV")
                continue
            cam_R = data_item['cam_R_pov']
            cam_T = data_item['cam_T_pov']
            cam_K = data_item['cam_K_pov']
        else:
            if 'cam_R_3rd' not in data_item or 'cam_T_3rd' not in data_item or 'cam_K_3rd' not in data_item:
                print(f"❌ Camera parameters not found for 3rd")
                continue
            cam_R = data_item['cam_R_3rd']
            cam_T = data_item['cam_T_3rd']
            cam_K = data_item['cam_K_3rd']
        
        print(f"✓ Camera parameters found")
        print(f"  cam_K focal: ({cam_K[0, 0]:.1f}, {cam_K[1, 1]:.1f})")
        print(f"  cam_K center: ({cam_K[0, 2]:.1f}, {cam_K[1, 2]:.1f})")
        
        # 检查SMPL-X关节
        if 'smplx_joints_world' not in data_item:
            print(f"❌ SMPL-X joints not found")
            continue
        
        smplx_joints = data_item['smplx_joints_world']
        print(f"✓ SMPL-X joints shape: {smplx_joints.shape}")
        
        # 提取手部关节
        left_hand_3d, right_hand_3d = extract_hand_keypoints_from_smplx(smplx_joints)
        print(f"✓ Left hand joints: {left_hand_3d.shape}")
        print(f"✓ Right hand joints: {right_hand_3d.shape}")
        
        # 投影到2D
        left_hand_2d = project_3d_to_2d(left_hand_3d, cam_R, cam_T, cam_K)
        right_hand_2d = project_3d_to_2d(right_hand_3d, cam_R, cam_T, cam_K)
        
        print(f"✓ Left hand 2D projection done")
        print(f"  X range: [{left_hand_2d[:, 0].min():.1f}, {left_hand_2d[:, 0].max():.1f}]")
        print(f"  Y range: [{left_hand_2d[:, 1].min():.1f}, {left_hand_2d[:, 1].max():.1f}]")
        
        print(f"✓ Right hand 2D projection done")
        print(f"  X range: [{right_hand_2d[:, 0].min():.1f}, {right_hand_2d[:, 0].max():.1f}]")
        print(f"  Y range: [{right_hand_2d[:, 1].min():.1f}, {right_hand_2d[:, 1].max():.1f}]")
        
        # 检查是否在图像范围内
        left_valid = np.all((left_hand_2d >= 0) & (left_hand_2d[:, 0] < img_w) & (left_hand_2d[:, 1] < img_h))
        right_valid = np.all((right_hand_2d >= 0) & (right_hand_2d[:, 0] < img_w) & (right_hand_2d[:, 1] < img_h))
        
        print(f"  Left hand in image: {left_valid}")
        print(f"  Right hand in image: {right_valid}")
        
        # 计算bbox
        left_bbox = create_hand_bbox(left_hand_2d, enlarge_scale=1.3)
        right_bbox = create_hand_bbox(right_hand_2d, enlarge_scale=1.3)
        
        if left_bbox is not None:
            print(f"✓ Left hand bbox: [{left_bbox[0]:.1f}, {left_bbox[1]:.1f}, {left_bbox[2]:.1f}, {left_bbox[3]:.1f}]")
            print(f"  Size: {left_bbox[2] - left_bbox[0]:.1f} x {left_bbox[3] - left_bbox[1]:.1f}")
        
        if right_bbox is not None:
            print(f"✓ Right hand bbox: [{right_bbox[0]:.1f}, {right_bbox[1]:.1f}, {right_bbox[2]:.1f}, {right_bbox[3]:.1f}]")
            print(f"  Size: {right_bbox[2] - right_bbox[0]:.1f} x {right_bbox[3] - right_bbox[1]:.1f}")
        
        # 可视化
        vis_img = img.copy()
        
        # 绘制2D关键点
        for pt in left_hand_2d:
            if 0 <= pt[0] < img_w and 0 <= pt[1] < img_h:
                cv2.circle(vis_img, (int(pt[0]), int(pt[1])), 3, (0, 255, 0), -1)
        
        for pt in right_hand_2d:
            if 0 <= pt[0] < img_w and 0 <= pt[1] < img_h:
                cv2.circle(vis_img, (int(pt[0]), int(pt[1])), 3, (255, 0, 0), -1)
        
        # 绘制bbox
        if left_bbox is not None:
            x1, y1, x2, y2 = left_bbox.astype(int)
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(vis_img, 'Left', (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        if right_bbox is not None:
            x1, y1, x2, y2 = right_bbox.astype(int)
            cv2.rectangle(vis_img, (x1, y1), (x2, y2), (255, 0, 0), 2)
            cv2.putText(vis_img, 'Right', (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # 保存可视化
        output_name = f"hand_bbox_visualization_{test_case['view']}_{img_name}"
        cv2.imwrite(output_name, vis_img)
        print(f"✓ Visualization saved: {output_name}")


if __name__ == '__main__':
    test_hand_bbox_extraction()
