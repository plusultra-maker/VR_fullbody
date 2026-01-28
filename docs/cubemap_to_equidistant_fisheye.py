# -*- coding: utf-8 -*-
"""
Cubemap 直接转换为 Equidistant Fisheye 图像

功能:
1. 监控 PNG 文件夹，检测完成渲染的序列（6个视角完整）
2. 直接从 cubemap 6个面转换为 Equidistant fisheye 图像
3. 无需中间的 equirectangular 全景图，无需 omnicv 库
4. 输出图像完全符合 Equidistant 投影模型 (r = f * theta)

相比原有流程的优势:
- 无需 omnicv 和 py360convert 依赖
- 无需中间的 equirectangular 全景图
- 输出直接符合 Equidistant 投影，无需后续转换
- 更简单、更快速

文件夹结构约定 (与原代码相同):
- PNG_DIR 下有多个子文件夹: seq_000000_pov_front, seq_000000_pov_back, ...
- 每个子文件夹包含该序列该视角的所有帧: frame_000000.png, frame_000001.png, ...

输出:
- FISHEYE_DIR 下直接输出: seq_000000_frame_000000_fisheye.png

Usage:
    python cubemap_to_equidistant_fisheye.py
    python cubemap_to_equidistant_fisheye.py --test  # 测试模式
    python cubemap_to_equidistant_fisheye.py --png_dir D:\\path\\to\\png --fisheye_dir D:\\path\\to\\fisheye
"""

import os
import sys
import time
import argparse
import re
import gc
from pathlib import Path
from collections import defaultdict
import threading
import logging
from multiprocessing import Pool, cpu_count
from concurrent.futures import ThreadPoolExecutor, as_completed
import cv2
import numpy as np

# ==================== 可配置参数 ====================

# 默认路径 (Windows)
DEFAULT_PNG_DIR = r"D:\Boyang\bedlam_render\images\test\png"
DEFAULT_FISHEYE_DIR = r"D:\Boyang\bedlam_render\images\test\fisheye_equidistant"

# ==================== 控制选项 ====================
TEST_MODE = False           # 测试模式: 只处理少量序列
DELETE_6VIEWS = False       # 处理完成后是否删除原始6视角文件夹

# ==================== 视角配置 ====================
REQUIRED_VIEWS = ['front', 'back', 'left', 'right', 'up', 'down']
VIEW_COUNT = len(REQUIRED_VIEWS)

# ==================== Fisheye 转换配置 ====================
FISHEYE_OUT_SHAPE = (1024, 1024)  # 输出图像尺寸
FISHEYE_F = 326.0                 # 焦距 (与原 omnicv 配置一致)
CROP_TO_SQUARE = True             # 是否裁剪 cubemap 面为正方形
CROP_MARGIN = 1                   # 裁剪边距

# 相机朝向配置
# 直接从 cubemap 转换，无需旋转和翻转
# front 面对应 fisheye 图像中心，朝向自然对齐
CAMERA_ROLL = 0
CAMERA_PITCH = 0
CAMERA_YAW = 0
FLIP_HORIZONTAL = False

# ==================== 性能配置 ====================
CONVERSION_WORKERS = 12           # 转换线程数
CHECK_INTERVAL = 2                # 检查间隔(秒)
END_DETECTION_THRESHOLD = 50      # 末尾检测阈值

# ==================== 输出格式配置 ====================
SAVE_AS_JPG = True               # 是否保存为 JPG (节省空间)
JPG_QUALITY = 97                 # JPG 质量 (1-100)

# ====================================================

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('cubemap_to_equidistant.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ==================== Equidistant Fisheye 转换核心 ====================

def crop_center_square(img, margin=1):
    """从图像中心裁剪出正方形区域"""
    h, w = img.shape[:2]
    square_size = h - margin
    start_x = (w - square_size) // 2
    start_y = margin // 2
    cropped = img[start_y:start_y + square_size, start_x:start_x + square_size]
    return cropped


def create_rotation_matrix(roll, pitch, yaw):
    """
    创建旋转矩阵
    
    Args:
        roll, pitch, yaw: 旋转角度（度）
        
    Returns:
        3x3 旋转矩阵
    """
    roll_rad = np.radians(roll)
    pitch_rad = np.radians(pitch)
    yaw_rad = np.radians(yaw)
    
    # Roll (around Z)
    Rz = np.array([
        [np.cos(roll_rad), -np.sin(roll_rad), 0],
        [np.sin(roll_rad), np.cos(roll_rad), 0],
        [0, 0, 1]
    ], dtype=np.float32)
    
    # Pitch (around X)
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(pitch_rad), -np.sin(pitch_rad)],
        [0, np.sin(pitch_rad), np.cos(pitch_rad)]
    ], dtype=np.float32)
    
    # Yaw (around Y)
    Ry = np.array([
        [np.cos(yaw_rad), 0, np.sin(yaw_rad)],
        [0, 1, 0],
        [-np.sin(yaw_rad), 0, np.cos(yaw_rad)]
    ], dtype=np.float32)
    
    # 组合旋转: R = Rz @ Ry @ Rx
    R = Rz @ Ry @ Rx
    return R


def precompute_fisheye_directions(output_size, f, roll=0, pitch=0, yaw=0):
    """
    预计算 fisheye 图像每个像素对应的 3D 方向向量
    
    Returns:
        directions: (H*W, 3) array of unit vectors
        valid_mask: (H, W) boolean array
    """
    cx = cy = output_size / 2.0
    
    # 创建像素坐标网格
    u = np.arange(output_size, dtype=np.float32)
    v = np.arange(output_size, dtype=np.float32)
    u_grid, v_grid = np.meshgrid(u, v)
    
    # 计算到中心的距离和方位角
    dx = u_grid - cx
    dy = v_grid - cy
    r = np.sqrt(dx**2 + dy**2)
    phi = np.arctan2(dy, dx)
    
    # Equidistant 投影逆变换: theta = r / f
    theta = r / f
    
    # 有效区域: theta <= π/2 (180° FOV)
    valid_mask = theta <= np.pi / 2
    
    # 球面坐标转笛卡尔坐标
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)
    
    dir_x = sin_theta * np.cos(phi)
    dir_y = sin_theta * np.sin(phi)
    dir_z = cos_theta
    
    # 重塑为 (N, 3)
    directions = np.stack([dir_x.flatten(), dir_y.flatten(), dir_z.flatten()], axis=1)
    
    # 应用旋转
    if roll != 0 or pitch != 0 or yaw != 0:
        R = create_rotation_matrix(roll, pitch, yaw)
        directions = directions @ R.T
    
    return directions.astype(np.float32), valid_mask


def sample_cubemap_bilinear(face, px_float, py_float):
    """
    双线性插值采样单个 cubemap 面
    
    Args:
        face: 单个面的图像 (H, W, 3)
        px_float: x 坐标数组 (浮点)
        py_float: y 坐标数组 (浮点)
        
    Returns:
        采样的颜色 (N, 3)
    """
    H, W = face.shape[:2]
    
    # 裁剪到有效范围
    px_float = np.clip(px_float, 0, W - 1.001)
    py_float = np.clip(py_float, 0, H - 1.001)
    
    # 获取四个邻近像素的坐标
    px0 = np.floor(px_float).astype(int)
    py0 = np.floor(py_float).astype(int)
    px1 = np.minimum(px0 + 1, W - 1)
    py1 = np.minimum(py0 + 1, H - 1)
    
    # 计算插值权重
    wx = px_float - px0
    wy = py_float - py0
    
    # 双线性插值
    c00 = face[py0, px0].astype(np.float32)
    c01 = face[py0, px1].astype(np.float32)
    c10 = face[py1, px0].astype(np.float32)
    c11 = face[py1, px1].astype(np.float32)
    
    # 扩展维度以支持广播
    wx = wx[:, np.newaxis]
    wy = wy[:, np.newaxis]
    
    colors = (c00 * (1 - wx) * (1 - wy) +
              c01 * wx * (1 - wy) +
              c10 * (1 - wx) * wy +
              c11 * wx * wy)
    
    return colors.astype(np.uint8)


def sample_cubemap_vectorized(cube_faces, directions):
    """
    向量化的 cubemap 采样（带双线性插值）
    
    Args:
        cube_faces: dict of 6 face images {'front', 'back', 'left', 'right', 'up', 'down'}
        directions: (N, 3) array of unit vectors [x, y, z]
        
    Returns:
        (N, 3) array of BGR colors
    
    坐标系约定:
    - front: +Z 方向
    - back: -Z 方向
    - left: -X 方向
    - right: +X 方向
    - up: -Y 方向 (上下翻转)
    - down: +Y 方向 (上下翻转)
    
    面选择优先级 (消除边界黑线):
    - Z轴面 (front/back) 优先级最高: abs_z >= abs_x 且 abs_z >= abs_y
    - X轴面 (right/left) 次优先级: abs_x >= abs_y (排除Z轴已处理的)
    - Y轴面 (up/down) 最低优先级: 处理剩余像素
    """
    x = directions[:, 0]
    y = directions[:, 1]
    z = directions[:, 2]
    
    abs_x = np.abs(x)
    abs_y = np.abs(y)
    abs_z = np.abs(z)
    
    face_size = list(cube_faces.values())[0].shape[0]
    N = len(directions)
    colors = np.zeros((N, 3), dtype=np.uint8)
    
    # Front (+Z) - 最高优先级
    mask = (abs_z >= abs_x) & (abs_z >= abs_y) & (z > 0)
    if np.any(mask):
        u = x[mask] / abs_z[mask]
        v = y[mask] / abs_z[mask]
        px = (u + 1) * 0.5 * (face_size - 1)
        py = (v + 1) * 0.5 * (face_size - 1)
        colors[mask] = sample_cubemap_bilinear(cube_faces['front'], px, py)
    
    # Back (-Z) - 最高优先级
    mask = (abs_z >= abs_x) & (abs_z >= abs_y) & (z <= 0)
    if np.any(mask):
        u = -x[mask] / abs_z[mask]
        v = y[mask] / abs_z[mask]
        px = (u + 1) * 0.5 * (face_size - 1)
        py = (v + 1) * 0.5 * (face_size - 1)
        colors[mask] = sample_cubemap_bilinear(cube_faces['back'], px, py)
    
    # Right (+X) - 次优先级，使用 >= 确保边界覆盖
    mask = (abs_x >= abs_y) & (abs_x > abs_z) & (x > 0)
    if np.any(mask):
        u = -z[mask] / abs_x[mask]
        v = y[mask] / abs_x[mask]
        px = (u + 1) * 0.5 * (face_size - 1)
        py = (v + 1) * 0.5 * (face_size - 1)
        colors[mask] = sample_cubemap_bilinear(cube_faces['right'], px, py)
    
    # Left (-X) - 次优先级，使用 >= 确保边界覆盖
    mask = (abs_x >= abs_y) & (abs_x > abs_z) & (x <= 0)
    if np.any(mask):
        u = z[mask] / abs_x[mask]
        v = y[mask] / abs_x[mask]
        px = (u + 1) * 0.5 * (face_size - 1)
        py = (v + 1) * 0.5 * (face_size - 1)
        colors[mask] = sample_cubemap_bilinear(cube_faces['left'], px, py)
    
    # Up (-Y) - 最低优先级，处理剩余像素 (abs_y > abs_z 且 abs_y > abs_x 的已被排除)
    # 这里只需 y <= 0 即可，因为 abs_x >= abs_y 的已被 Right/Left 处理
    mask = (abs_y > abs_x) & (abs_y > abs_z) & (y <= 0)
    if np.any(mask):
        u = x[mask] / abs_y[mask]
        v = -z[mask] / abs_y[mask]
        px = (u + 1) * 0.5 * (face_size - 1)
        # 上下翻转：将 v 从 [-1, 1] 映射到 [face_size-1, 0]
        py = (1 - v) * 0.5 * (face_size - 1)  # 翻转
        colors[mask] = sample_cubemap_bilinear(cube_faces['up'], px, py)
    
    # Down (+Y) - 最低优先级，处理剩余像素
    mask = (abs_y > abs_x) & (abs_y > abs_z) & (y > 0)
    if np.any(mask):
        u = x[mask] / abs_y[mask]
        v = z[mask] / abs_y[mask]
        px = (u + 1) * 0.5 * (face_size - 1)
        # 上下翻转：将 v 从 [-1, 1] 映射到 [face_size-1, 0]
        py = (1 - v) * 0.5 * (face_size - 1)  # 翻转
        colors[mask] = sample_cubemap_bilinear(cube_faces['down'], px, py)
    
    return colors


class CubemapToFisheyeConverter:
    """Cubemap 到 Equidistant Fisheye 转换器"""
    
    def __init__(self, output_size=1024, f=326.0, 
                 roll=0, pitch=0, yaw=225, flip_horizontal=True):
        """
        初始化转换器
        
        预计算方向向量和有效掩码，避免每帧重复计算
        """
        self.output_size = output_size
        self.f = f
        self.flip_horizontal = flip_horizontal
        
        # 预计算方向向量
        logger.info(f"预计算 fisheye 方向向量 (size={output_size}, f={f})...")
        self.directions, self.valid_mask = precompute_fisheye_directions(
            output_size, f, roll, pitch, yaw
        )
        logger.info("方向向量预计算完成")
    
    def convert(self, cube_faces):
        """
        将 cubemap 转换为 Equidistant fisheye
        
        Args:
            cube_faces: dict of 6 face images
            
        Returns:
            fisheye image (output_size, output_size, 3)
        """
        # 采样
        colors = sample_cubemap_vectorized(cube_faces, self.directions)
        
        # 重塑
        fisheye = colors.reshape(self.output_size, self.output_size, 3)
        
        # 无效区域设为黑色
        fisheye[~self.valid_mask] = 0
        
        # 水平翻转
        if self.flip_horizontal:
            fisheye = cv2.flip(fisheye, 1)
        
        return fisheye


# ==================== 序列处理器 ====================

class SequenceProcessor:
    """序列处理器"""
    
    def __init__(self, png_dir, fisheye_dir,
                 test_mode=TEST_MODE, test_count=0, delete_6views=DELETE_6VIEWS,
                 save_as_jpg=SAVE_AS_JPG, jpg_quality=JPG_QUALITY,
                 workers=CONVERSION_WORKERS):
        self.png_dir = Path(png_dir)
        self.fisheye_dir = Path(fisheye_dir)
        
        self.test_mode = test_mode
        self.test_count = test_count
        self.delete_6views = delete_6views
        self.save_as_jpg = save_as_jpg
        self.jpg_quality = jpg_quality
        self.workers = workers
        
        # 确保输出目录存在
        self.fisheye_dir.mkdir(parents=True, exist_ok=True)
        
        # 已处理的序列集合
        self.processed_seqs = set()
        self.processed_seqs_lock = threading.Lock()
        
        # 末尾检测计数器
        self.no_larger_seq_count = 0
        
        # 正则表达式匹配子文件夹名称: seq_000000_pov_front
        self.pov_dir_pattern = re.compile(r'seq_(\d+)_pov_(\w+)$')
        
        # 创建转换器
        self.converter = CubemapToFisheyeConverter(
            output_size=FISHEYE_OUT_SHAPE[0],
            f=FISHEYE_F,
            roll=CAMERA_ROLL,
            pitch=CAMERA_PITCH,
            yaw=CAMERA_YAW,
            flip_horizontal=FLIP_HORIZONTAL
        )
    
    def get_available_sequences(self):
        """获取 PNG 目录下所有已创建的序列及其视角"""
        sequences = defaultdict(set)
        
        if not self.png_dir.exists():
            return sequences
        
        for dirname in os.listdir(self.png_dir):
            dir_path = self.png_dir / dirname
            
            if not dir_path.is_dir():
                continue
            
            match = self.pov_dir_pattern.match(dirname)
            if match:
                seq_num = match.group(1)
                view_name = match.group(2)
                sequences[seq_num].add(view_name)
        
        return sequences
    
    def has_all_views(self, seq_num, sequences):
        """检查序列是否有所有6个视角"""
        if seq_num not in sequences:
            return False
        
        current_views = sequences[seq_num]
        return all(view in current_views for view in REQUIRED_VIEWS)
    
    def get_complete_sequences(self):
        """获取所有完整的序列（有全部6个视角）"""
        sequences = self.get_available_sequences()
        complete = [seq for seq in sequences if self.has_all_views(seq, sequences)]
        return sorted(complete)
    
    def get_frames_for_sequence(self, seq_num):
        """获取序列的所有帧 ID (含负数)"""
        # 挑选一个存在的视角文件夹来获取帧列表
        view_dir = None
        current_view = None
        for view in REQUIRED_VIEWS:
            temp_dir = self.png_dir / f"seq_{seq_num}_pov_{view}"
            if temp_dir.exists():
                view_dir = temp_dir
                current_view = view
                break
                    
        if not view_dir:
            logger.warning(f"序列 {seq_num} 的任何视角文件夹都不存在")
            return []
        
        # 匹配模式: seq_000000_pov_back_-0001.png 或 seq_000000_pov_back_0002.png
        # 提取最后一部分作为 frame_id
        pattern = re.compile(rf'seq_{seq_num}_pov_{current_view}_([-]?\d+)\.png$', re.IGNORECASE)
        
        frame_ids = []
        for f in os.listdir(view_dir):
            match = pattern.match(f)
            if match:
                frame_ids.append(match.group(1))
        
        if not frame_ids:
            logger.warning(f"序列 {seq_num} 在 {view_dir.name} 中没有找到匹配格式的 .png 文件")
            return []
            
        return sorted(frame_ids, key=lambda x: int(x))
    
    def load_cubemap_frame(self, seq_num, frame_id):
        """加载一帧的所有 cubemap 面"""
        cube_faces = {}
        
        for view in REQUIRED_VIEWS:
            view_dir = self.png_dir / f"seq_{seq_num}_pov_{view}"
            # 文件名包含视角名称: seq_000000_pov_back_-0001.png
            img_filename = f"seq_{seq_num}_pov_{view}_{frame_id}.png"
            img_path = view_dir / img_filename
            
            if not img_path.exists():
                return None, f"文件不存在: {img_path}"
            
            # 使用更鲁棒的读取方式
            try:
                img = cv2.imdecode(np.fromfile(str(img_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            except Exception:
                img = None
                
            if img is None:
                img = cv2.imread(str(img_path))
                
            if img is None:
                return None, f"无法读取: {img_path}"
            
            # 裁剪为正方形
            if CROP_TO_SQUARE:
                img = crop_center_square(img, margin=CROP_MARGIN)
            
            cube_faces[view] = img
        
        return cube_faces, None
    
    def process_frame(self, seq_num, frame_id):
        """处理单帧"""
        try:
            # 加载 cubemap
            cube_faces, error = self.load_cubemap_frame(seq_num, frame_id)
            if error:
                return False, error
            
            # 转换为 fisheye
            fisheye = self.converter.convert(cube_faces)
            
            # 释放 cubemap 内存
            del cube_faces
            
            # 保存结果，输出文件名保持简洁
            if self.save_as_jpg:
                output_filename = f"seq_{seq_num}_frame_{frame_id}_fisheye.jpg"
                output_path = self.fisheye_dir / output_filename
                cv2.imwrite(str(output_path), fisheye, [cv2.IMWRITE_JPEG_QUALITY, self.jpg_quality])
            else:
                output_filename = f"seq_{seq_num}_frame_{frame_id}_fisheye.png"
                output_path = self.fisheye_dir / output_filename
                cv2.imwrite(str(output_path), fisheye)
            
            # 释放内存
            del fisheye
            
            return True, None
            
        except Exception as e:
            return False, str(e)
    
    def process_sequence(self, seq_num):
        """处理整个序列"""
        frame_ids = self.get_frames_for_sequence(seq_num)
        if not frame_ids:
            logger.warning(f"序列 {seq_num} 没有找到帧")
            return 0, 0
        
        logger.info(f"处理序列 {seq_num}: {len(frame_ids)} 帧")
        
        success_count = 0
        fail_count = 0
        
        # 使用线程池并行处理
        with ThreadPoolExecutor(max_workers=self.workers) as executor:
            futures = {}
            for fid in frame_ids:
                future = executor.submit(self.process_frame, seq_num, fid)
                futures[future] = fid
            
            for future in as_completed(futures):
                fid = futures[future]
                success, error = future.result()
                if success:
                    success_count += 1
                else:
                    fail_count += 1
                    logger.error(f"  帧 {fid} 失败: {error}")
        logger.info(f"序列 {seq_num} 完成: 成功={success_count}, 失败={fail_count}")
        
        # 删除原始文件夹 (如果配置了)
        if self.delete_6views and fail_count == 0:
            for view in REQUIRED_VIEWS:
                view_dir = self.png_dir / f"seq_{seq_num}_pov_{view}"
                if view_dir.exists():
                    import shutil
                    shutil.rmtree(view_dir)
                    logger.info(f"  已删除: {view_dir}")
        
        return success_count, fail_count
    
    def run_batch(self):
        """批量处理所有完整序列"""
        complete_seqs = self.get_complete_sequences()
        
        if not complete_seqs:
            logger.info("没有找到完整的序列")
            return
        
        logger.info(f"找到 {len(complete_seqs)} 个完整序列")
        
        if self.test_mode or self.test_count > 0:
            count = self.test_count if self.test_count > 0 else 2
            complete_seqs = complete_seqs[:count]
            logger.info(f"测试/限额模式: 只处理前 {len(complete_seqs)} 个序列")
        
        total_success = 0
        total_fail = 0
        
        start_time = time.time()
        
        for i, seq_num in enumerate(complete_seqs):
            logger.info(f"\n[{i+1}/{len(complete_seqs)}] 处理序列 {seq_num}")
            success, fail = self.process_sequence(seq_num)
            total_success += success
            total_fail += fail
        
        elapsed = time.time() - start_time
        
        logger.info("\n" + "=" * 60)
        logger.info("批量处理完成!")
        logger.info(f"  序列数: {len(complete_seqs)}")
        logger.info(f"  成功帧数: {total_success}")
        logger.info(f"  失败帧数: {total_fail}")
        logger.info(f"  总耗时: {elapsed:.1f}s ({elapsed/60:.1f}min)")
        if total_success > 0:
            logger.info(f"  平均速度: {total_success/elapsed:.1f} 帧/秒")
        logger.info("=" * 60)
    
    def run_monitor(self):
        """
        监控模式: 持续监控新序列并处理
        
        与原代码类似的行为：
        1. 找到具有完整6个视角的最小序号
        2. 如果存在更大的完整序列，说明最小序列已完全渲染，可以处理
        3. 如果不存在更大的完整序列，累计检测次数
        4. 当累计检测次数达到阈值，说明到末尾了，处理最小序列后结束
        """
        logger.info("开始监控模式...")
        logger.info(f"PNG 目录: {self.png_dir}")
        logger.info(f"输出目录: {self.fisheye_dir}")
        
        while True:
            # 获取完整序列
            sequences = self.get_available_sequences()
            complete_seqs = [seq for seq in sequences if self.has_all_views(seq, sequences)]
            
            if not complete_seqs:
                logger.debug("没有完整序列，等待...")
                time.sleep(CHECK_INTERVAL)
                continue
            
            # 找到未处理的最小序列
            min_seq = None
            for seq in sorted(complete_seqs):
                if seq not in self.processed_seqs:
                    min_seq = seq
                    break
            
            if min_seq is None:
                logger.debug("所有序列都已处理，等待新序列...")
                time.sleep(CHECK_INTERVAL)
                continue
            
            # 增加对 test_count 的支持
            if (self.test_mode or self.test_count > 0) and len(self.processed_seqs) >= (self.test_count if self.test_count > 0 else 2):
                logger.info(f"达到测试限制数目，监控停止")
                break
            
            # 检查是否存在更大的完整序列
            has_larger = any(int(seq) > int(min_seq) for seq in complete_seqs if seq not in self.processed_seqs)
            
            if has_larger:
                # 存在更大的序列，说明当前序列已完成渲染
                self.no_larger_seq_count = 0
                logger.info(f"检测到完整序列 {min_seq}，开始处理...")
                self.process_sequence(min_seq)
                self.processed_seqs.add(min_seq)
            else:
                # 不存在更大的序列，可能是末尾
                self.no_larger_seq_count += 1
                
                if self.no_larger_seq_count >= END_DETECTION_THRESHOLD:
                    logger.info(f"连续 {END_DETECTION_THRESHOLD} 次未检测到更大序列，处理最后一个序列并退出...")
                    self.process_sequence(min_seq)
                    self.processed_seqs.add(min_seq)
                    break
                else:
                    logger.debug(f"等待更多序列... ({self.no_larger_seq_count}/{END_DETECTION_THRESHOLD})")
                    time.sleep(CHECK_INTERVAL)
        
        logger.info("监控模式结束")


def main():
    parser = argparse.ArgumentParser(
        description='直接从 Cubemap 转换为 Equidistant Fisheye 图像',
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument(
        '--png_dir',
        type=str,
        default=DEFAULT_PNG_DIR,
        help=f'Cubemap PNG 图像根目录. 默认: {DEFAULT_PNG_DIR}'
    )
    parser.add_argument(
        '--fisheye_dir',
        type=str,
        default=DEFAULT_FISHEYE_DIR,
        help=f'Fisheye 图像输出目录. 默认: {DEFAULT_FISHEYE_DIR}'
    )
    parser.add_argument(
        '--test',
        action='store_true',
        default=TEST_MODE,
        help='测试模式: 只处理前2个序列'
    )
    parser.add_argument(
        '--test_count',
        type=int,
        default=0,
        help='测试数量: 只处理前 N 个序列'
    )
    parser.add_argument(
        '--delete_6views',
        action='store_true',
        default=DELETE_6VIEWS,
        help='处理完成后删除原始的6个视角文件夹 (节省空间)'
    )
    parser.add_argument(
        '--batch',
        action='store_true',
        help='批量模式: 处理所有现有完整序列后退出 (默认为监控模式)'
    )
    parser.add_argument(
        '--save_png',
        action='store_true',
        help='保存为 PNG 格式 (默认为 JPG)'
    )
    parser.add_argument(
        '--jpg_quality',
        type=int,
        default=JPG_QUALITY,
        help=f'JPG 质量 (1-100). 默认: {JPG_QUALITY}'
    )
    parser.add_argument(
        '--workers',
        type=int,
        default=CONVERSION_WORKERS,
        help=f'并行工作线程数. 默认: {CONVERSION_WORKERS}'
    )
    
    args = parser.parse_args()
    
    # 本地配置变量
    save_as_jpg = not args.save_png
    jpg_quality = args.jpg_quality
    workers = args.workers
    
    logger.info("=" * 60)
    logger.info("Cubemap to Equidistant Fisheye 转换器")
    logger.info("=" * 60)
    logger.info(f"PNG 目录: {args.png_dir}")
    logger.info(f"输出目录: {args.fisheye_dir}")
    logger.info(f"输出格式: {'JPG (质量={})'.format(jpg_quality) if save_as_jpg else 'PNG'}")
    logger.info(f"工作线程: {workers}")
    logger.info(f"模式: {'批量' if args.batch else '监控'}")
    if args.test_count > 0:
        logger.info(f"限额: 只处理 {args.test_count} 个序列")
    logger.info("")
    
    processor = SequenceProcessor(
        args.png_dir,
        args.fisheye_dir,
        test_mode=args.test,
        test_count=args.test_count,
        delete_6views=args.delete_6views,
        save_as_jpg=save_as_jpg,
        jpg_quality=jpg_quality,
        workers=workers
    )
    
    if args.batch:
        processor.run_batch()
    else:
        processor.run_monitor()


if __name__ == '__main__':
    main()


# ==================== 使用示例 ====================
#
# 1. 默认配置（监控模式）:
#    python cubemap_to_equidistant_fisheye.py
#
# 2. 批量处理所有现有序列:
#    python cubemap_to_equidistant_fisheye.py --batch
#
# 3. 测试模式:
#    python cubemap_to_equidistant_fisheye.py --batch --test
#
# 4. 自定义路径:
#    python cubemap_to_equidistant_fisheye.py \
#      --png_dir D:\render\png \
#      --fisheye_dir D:\render\fisheye \
#      --batch
#
# 5. 保存为 PNG 格式:
#    python cubemap_to_equidistant_fisheye.py --batch --save_png
#
# 6. 处理后删除原始文件:
#    python cubemap_to_equidistant_fisheye.py --batch --delete_6views
#
# ==================== 文件夹结构 ====================
#
# 输入 (PNG_DIR):
#   png/
#   ├── seq_000000_pov_front/
#   │   ├── frame_000000.png
#   │   ├── frame_000001.png
#   │   └── ...
#   ├── seq_000000_pov_back/
#   ├── seq_000000_pov_left/
#   ├── seq_000000_pov_right/
#   ├── seq_000000_pov_up/
#   ├── seq_000000_pov_down/
#   ├── seq_000001_pov_front/
#   └── ...
#
# 输出 (FISHEYE_DIR):
#   fisheye_equidistant/
#   ├── seq_000000_frame_000000_fisheye.jpg
#   ├── seq_000000_frame_000001_fisheye.jpg
#   ├── seq_000001_frame_000000_fisheye.jpg
#   └── ...
#
# ==================== 与原代码对比 ====================
#
# 原流程:
#   6视角 cubemap → equirectangular 全景 → FOV fisheye → (需要) convert_fov_to_equidistant
#
# 新流程:
#   6视角 cubemap → Equidistant fisheye (直接完成!)
#
# 优势:
#   1. 无需 omnicv 和 py360convert 库
#   2. 无需中间文件 (全景图)
#   3. 输出直接符合 Equidistant 投影
#   4. 代码更简单、依赖更少
#   5. 性能相当或更好
#
# ====================================================
