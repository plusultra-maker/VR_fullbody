#!/usr/bin/env python3
"""
验证 FOV -> Equidistant 图像转换的正确性

功能：
1. 从已处理的 PKL 中读取样本
2. 对每个样本：
   - 在原始 FOV 图像上使用 FOV 投影绘制关节
   - 在转换后的 Equidistant 图像上使用简单的 Equidistant 投影绘制关节
   - 对比两者的关节对齐效果
3. 生成可视化对比图

核心验证逻辑：
- FOV 图像 + FOV 投影 => 关节应该对齐
- Equidistant 图像 + Equidistant 投影 => 关节应该对齐
- 如果转换正确，两种情况下的关节都应该准确对齐手部位置

Usage:
    python verify_equidistant_conversion.py \
        --pkl /path/to/annotations.pkl \
        --fov_img_dir /path/to/original/ego/images \
        --eq_img_dir /path/to/converted/equidistant/images \
        --output_dir /path/to/visualization/output \
        --num_samples 20
"""

import os
import sys
import argparse
import numpy as np
import cv2
import pickle
from pathlib import Path
from tqdm import tqdm

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


# ============================================================================
# 投影参数
# ============================================================================
FOV_F = 326.0       # omnicv 焦距
FOV_W = 1.0         # omnicv FOV 参数
IMG_SIZE = 1024     # 图像尺寸
CX = CY = 512.0     # 图像中心


# ============================================================================
# FOV 投影（用于原始图像）
# ============================================================================
_FOV_LOOKUP_THETA = None
_FOV_LOOKUP_RD = None
_FOV_K = 1.0 / (4 * np.tan(0.5)**2)

def _init_fov_lookup_table(n_points=1000):
    """初始化 FOV 模型的 theta->rd 查找表"""
    global _FOV_LOOKUP_THETA, _FOV_LOOKUP_RD
    
    rd_max = 1.6
    rd_table = np.linspace(0, rd_max, n_points)
    theta_table = np.zeros_like(rd_table)
    
    for i, rd in enumerate(rd_table):
        if rd < 1e-10:
            theta_table[i] = 0.0
        else:
            cos_rd = np.cos(rd)
            sin_rd_sq = np.sin(rd)**2
            denom = np.sqrt(1 + (_FOV_K - 1) * sin_rd_sq)
            cos_theta = cos_rd / denom
            cos_theta = np.clip(cos_theta, -1, 1)
            theta_table[i] = np.arccos(cos_theta)
    
    _FOV_LOOKUP_THETA = theta_table
    _FOV_LOOKUP_RD = rd_table


def project_fisheye_fov(joints_cam, img_w=1024, img_h=1024, f=326.0):
    """FOV 投影（用于原始 omnicv 图像）"""
    global _FOV_LOOKUP_THETA, _FOV_LOOKUP_RD
    
    if _FOV_LOOKUP_THETA is None:
        _init_fov_lookup_table()
    
    x = joints_cam[:, 0]
    y = joints_cam[:, 1]
    z = joints_cam[:, 2]
    
    r_3d = np.sqrt(x**2 + y**2 + z**2)
    safe_r = np.maximum(r_3d, 1e-10)
    
    theta = np.arccos(np.clip(z / safe_r, -1.0, 1.0))
    phi = np.arctan2(y, x)
    
    # FOV 模型：使用查找表
    rd = np.interp(theta, _FOV_LOOKUP_THETA, _FOV_LOOKUP_RD)
    r_2d = f * rd
    
    cx, cy = img_w / 2.0, img_h / 2.0
    u = cx + r_2d * np.cos(phi)
    v = cy + r_2d * np.sin(phi)
    
    is_valid = (z > 1e-3) & (theta <= np.pi / 2)
    
    pixels = np.stack([u, v], axis=1)
    pixels[~is_valid] = [-1, -1]
    
    return pixels


def project_fisheye_equidistant(joints_cam, img_w=1024, img_h=1024, f=326.0):
    """Equidistant 投影（用于转换后的图像）- 简单的线性公式"""
    x = joints_cam[:, 0]
    y = joints_cam[:, 1]
    z = joints_cam[:, 2]
    
    r_3d = np.sqrt(x**2 + y**2 + z**2)
    safe_r = np.maximum(r_3d, 1e-10)
    
    theta = np.arccos(np.clip(z / safe_r, -1.0, 1.0))
    phi = np.arctan2(y, x)
    
    # Equidistant 模型：简单线性公式
    r_2d = f * theta
    
    cx, cy = img_w / 2.0, img_h / 2.0
    u = cx + r_2d * np.cos(phi)
    v = cy + r_2d * np.sin(phi)
    
    is_valid = (z > 1e-3) & (theta <= np.pi / 2)
    
    pixels = np.stack([u, v], axis=1)
    pixels[~is_valid] = [-1, -1]
    
    return pixels


# ============================================================================
# 可视化工具
# ============================================================================
JOINT_COLORS = {
    'body': (0, 255, 0),      # Green
    'left_hand': (255, 0, 0),  # Blue (BGR)
    'right_hand': (0, 0, 255), # Red (BGR)
}

HAND_JOINTS = {
    'left': list(range(25, 40)),   # 左手 15 个关节
    'right': list(range(40, 55)),  # 右手 15 个关节
}

WRIST_JOINTS = {
    'left': 20,
    'right': 21,
}


def draw_joints_on_image(img, joints_2d, joint_type='body', radius=4, thickness=-1):
    """在图像上绘制关节点"""
    img_draw = img.copy()
    color = JOINT_COLORS.get(joint_type, (255, 255, 255))
    
    for i, (u, v) in enumerate(joints_2d):
        if u >= 0 and v >= 0:
            cv2.circle(img_draw, (int(u), int(v)), radius, color, thickness)
    
    return img_draw


def create_comparison_figure(fov_img, eq_img, joints_cam, sample_name, output_path):
    """
    创建对比图：
    - 左上：原始 FOV 图像 + FOV 投影
    - 右上：转换后 Equidistant 图像 + Equidistant 投影
    - 左下：FOV 图像 + Equidistant 投影（应该有误差）
    - 右下：Equidistant 图像 + FOV 投影（应该有误差）
    """
    # 计算两种投影
    joints_2d_fov = project_fisheye_fov(joints_cam)
    joints_2d_eq = project_fisheye_equidistant(joints_cam)
    
    # 分离手部关节
    left_hand_joints = np.concatenate([[WRIST_JOINTS['left']], HAND_JOINTS['left']])
    right_hand_joints = np.concatenate([[WRIST_JOINTS['right']], HAND_JOINTS['right']])
    
    # 在各图上绘制
    def draw_hands(img, joints_2d):
        img_draw = img.copy()
        # 左手
        for idx in left_hand_joints:
            u, v = joints_2d[idx]
            if u >= 0 and v >= 0:
                cv2.circle(img_draw, (int(u), int(v)), 5, JOINT_COLORS['left_hand'], -1)
        # 右手
        for idx in right_hand_joints:
            u, v = joints_2d[idx]
            if u >= 0 and v >= 0:
                cv2.circle(img_draw, (int(u), int(v)), 5, JOINT_COLORS['right_hand'], -1)
        return img_draw
    
    # 四张对比图
    img_fov_fov = draw_hands(fov_img, joints_2d_fov)
    img_eq_eq = draw_hands(eq_img, joints_2d_eq)
    img_fov_eq = draw_hands(fov_img, joints_2d_eq)  # 错误匹配
    img_eq_fov = draw_hands(eq_img, joints_2d_fov)  # 错误匹配
    
    # 添加标题
    def add_title(img, title, is_correct=True):
        img_titled = img.copy()
        color = (0, 255, 0) if is_correct else (0, 0, 255)
        cv2.putText(img_titled, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)
        return img_titled
    
    img_fov_fov = add_title(img_fov_fov, "FOV img + FOV proj (CORRECT)", True)
    img_eq_eq = add_title(img_eq_eq, "EQ img + EQ proj (CORRECT)", True)
    img_fov_eq = add_title(img_fov_eq, "FOV img + EQ proj (WRONG)", False)
    img_eq_fov = add_title(img_eq_fov, "EQ img + FOV proj (WRONG)", False)
    
    # 拼接成 2x2 网格
    top_row = np.hstack([img_fov_fov, img_eq_eq])
    bottom_row = np.hstack([img_fov_eq, img_eq_fov])
    combined = np.vstack([top_row, bottom_row])
    
    # 缩放以节省空间
    scale = 0.5
    combined = cv2.resize(combined, None, fx=scale, fy=scale)
    
    # 保存
    cv2.imwrite(str(output_path), combined)
    
    return combined


def compute_alignment_error(joints_2d, img, method='gradient'):
    """
    计算关节与图像内容的对齐误差
    （简化版本：检查关节位置处的梯度强度）
    """
    # 这里可以添加更复杂的对齐评估逻辑
    pass


# ============================================================================
# 主流程
# ============================================================================
def load_sample_data(pkl_path, smplx_model_dir, device='cuda'):
    """加载样本数据和 SMPLX 模型"""
    import smplx
    import torch
    
    # 加载 PKL
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    # 处理 model_path（smplx 库需要父目录）
    if smplx_model_dir.endswith('/smplx') or smplx_model_dir.endswith('\\smplx'):
        model_path = os.path.dirname(smplx_model_dir)
    else:
        model_path = smplx_model_dir
    
    # 加载 SMPLX 模型
    smplx_model = smplx.create(
        model_path=model_path,
        model_type='smplx',
        gender='female',
        use_face_contour=False,
        num_betas=10,
        num_expression_coeffs=10,
        ext='npz',
        use_pca=False,
        flat_hand_mean=True,
        use_hands=True,
        use_face=True,
    ).to(device)
    
    return data, smplx_model


def get_joints_in_ego_camera(smplx_params, smplx_model, device='cuda'):
    """
    从 SMPLX 参数计算 Ego 相机坐标系下的关节位置
    
    这需要：
    1. SMPLX 前向传播获取关节
    2. 计算 Head 的位置和旋转
    3. 计算相机外参
    4. 将关节转换到相机坐标系
    """
    import torch
    from scipy.spatial.transform import Rotation as R
    
    # 准备 SMPLX 输入
    def to_tensor(x, dtype=torch.float32):
        if isinstance(x, np.ndarray):
            return torch.from_numpy(x).to(dtype).unsqueeze(0).to(device)
        return x
    
    body_pose = smplx_params.get('body_pose', np.zeros(63))
    global_orient = smplx_params.get('global_orient', np.zeros(3))
    transl = smplx_params.get('transl', np.zeros(3))
    betas = smplx_params.get('betas', np.zeros(10))
    left_hand_pose = smplx_params.get('left_hand_pose', np.zeros(45))
    right_hand_pose = smplx_params.get('right_hand_pose', np.zeros(45))
    
    # SMPLX 前向传播
    with torch.no_grad():
        output = smplx_model(
            betas=to_tensor(betas),
            body_pose=to_tensor(body_pose),
            global_orient=to_tensor(global_orient),
            transl=to_tensor(transl),
            left_hand_pose=to_tensor(left_hand_pose),
            right_hand_pose=to_tensor(right_hand_pose),
        )
    
    joints = output.joints[0].cpu().numpy()  # (127, 3)
    
    # 获取 Head 关节位置（index 15）和计算 Head 旋转
    head_pos = joints[15]
    
    # 计算 Head 的全局旋转矩阵
    body_pose_reshaped = body_pose.reshape(-1, 3)
    chain_indices = [2, 5, 8, 11, 14]  # Spine chain to Head
    
    if global_orient is not None:
        current_rot = R.from_rotvec(global_orient).as_matrix()
    else:
        current_rot = np.eye(3)
    
    for idx in chain_indices:
        local_rot = R.from_rotvec(body_pose_reshaped[idx]).as_matrix()
        current_rot = current_rot @ local_rot
    
    head_rot = current_rot
    
    # 计算相机外参
    head_z = head_rot[:, 2]
    cam_pos = head_pos + 0.20 * head_z
    
    cam_z = -head_rot[:, 1]  # Z_cam = -Head_Y
    cam_y = -head_rot[:, 2]  # Y_cam = -Head_Z
    cam_x = -head_rot[:, 0]  # X_cam = -Head_X
    
    R_c2w = np.stack([cam_x, cam_y, cam_z], axis=-1)
    R_w2c = R_c2w.T
    t_w2c = -R_w2c @ cam_pos
    
    # 将关节转换到相机坐标系
    joints_cam = (R_w2c @ joints.T).T + t_w2c
    
    return joints_cam


def main():
    parser = argparse.ArgumentParser(description='Verify FOV to Equidistant conversion')
    parser.add_argument('--pkl', type=str, required=True, help='Path to annotations PKL')
    parser.add_argument('--fov_img_dir', type=str, required=True, help='Original FOV ego images directory')
    parser.add_argument('--eq_img_dir', type=str, required=True, help='Converted Equidistant images directory')
    parser.add_argument('--smplx_model_dir', type=str, 
                        default='/home/boyang_intern/VR_fullbody/data/body_models/smplx',
                        help='SMPLX model directory')
    parser.add_argument('--output_dir', type=str, required=True, help='Output directory for visualizations')
    parser.add_argument('--num_samples', type=int, default=20, help='Number of samples to visualize')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda or cpu)')
    
    args = parser.parse_args()
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 加载数据
    print("Loading data...")
    data, smplx_model = load_sample_data(args.pkl, args.smplx_model_dir, args.device)
    data_list = data.get('data_list', data)
    
    print(f"Found {len(data_list)} samples, visualizing {min(args.num_samples, len(data_list))}")
    
    # 处理样本
    fov_img_dir = Path(args.fov_img_dir)
    eq_img_dir = Path(args.eq_img_dir)
    
    html_content = ['<html><head><title>FOV vs Equidistant Comparison</title></head><body>']
    html_content.append('<h1>FOV to Equidistant Conversion Verification</h1>')
    html_content.append('<p>Blue: Left Hand, Red: Right Hand</p>')
    html_content.append('<p>Top-Left: FOV image + FOV projection (should align)</p>')
    html_content.append('<p>Top-Right: Equidistant image + Equidistant projection (should align)</p>')
    html_content.append('<p>Bottom-Left: FOV image + Equidistant projection (should NOT align)</p>')
    html_content.append('<p>Bottom-Right: Equidistant image + FOV projection (should NOT align)</p>')
    html_content.append('<hr>')
    
    for i, sample in enumerate(tqdm(data_list[:args.num_samples], desc="Processing")):
        pov_img_path = sample.get('pov_img_path', '')
        smplx_params = sample.get('smplx_params', {})
        
        # 查找图像
        fov_img_path = fov_img_dir / pov_img_path
        
        # Equidistant 图像可能是 .jpg 格式
        eq_img_name = Path(pov_img_path).stem + '.jpg'
        eq_img_path = eq_img_dir / eq_img_name
        
        if not eq_img_path.exists():
            # 尝试 .png
            eq_img_name = pov_img_path
            eq_img_path = eq_img_dir / eq_img_name
        
        if not fov_img_path.exists() or not eq_img_path.exists():
            print(f"Skipping {pov_img_path}: images not found")
            continue
        
        # 读取图像
        fov_img = cv2.imread(str(fov_img_path))
        eq_img = cv2.imread(str(eq_img_path))
        
        if fov_img is None or eq_img is None:
            print(f"Skipping {pov_img_path}: failed to read images")
            continue
        
        # 计算相机坐标系下的关节
        try:
            joints_cam = get_joints_in_ego_camera(smplx_params, smplx_model, args.device)
        except Exception as e:
            print(f"Skipping {pov_img_path}: {e}")
            continue
        
        # 创建对比图
        output_path = output_dir / f"comparison_{i:04d}.jpg"
        create_comparison_figure(fov_img, eq_img, joints_cam, pov_img_path, output_path)
        
        # 添加到 HTML
        html_content.append(f'<h3>Sample {i}: {pov_img_path}</h3>')
        html_content.append(f'<img src="{output_path.name}" width="100%">')
        html_content.append('<hr>')
    
    # 保存 HTML
    html_content.append('</body></html>')
    html_path = output_dir / 'index.html'
    with open(html_path, 'w') as f:
        f.write('\n'.join(html_content))
    
    print(f"\nVisualization complete!")
    print(f"  Output: {html_path}")


if __name__ == '__main__':
    main()
