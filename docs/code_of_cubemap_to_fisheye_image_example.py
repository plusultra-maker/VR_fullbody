# -*- coding: utf-8 -*-
"""
自动化处理和上传脚本
功能:
1. 监控PNG文件夹,检测完成渲染的序列
2. 自动执行 cubemap -> equirectangular 转换
3. 自动执行 equirectangular -> fisheye 转换
4. 打包并上传fisheye图像到服务器
5. 清理已上传的本地文件

服务器配置通过SSH配置文件读取 (用户主目录/.ssh/config)
使用别名: taku-g1
"""

import os
import sys
import time
import subprocess
import shutil
import argparse
import re
import gc
from pathlib import Path
from collections import defaultdict
import threading
import logging
from multiprocessing import Pool, cpu_count
import cv2
import numpy as np
import py360convert
from omnicv import fisheyeImgConv

# ==================== 可配置参数 ====================

# 默认路径
DEFAULT_PNG_DIR = r"D:\Boyang\bedlam_render\images\test\png"
DEFAULT_EQUI_DIR = r"D:\Boyang\bedlam_render\images\test\equirectangular_output"
DEFAULT_FISHEYE_DIR = r"D:\Boyang\bedlam_render\images\test\fisheye_output"
DEFAULT_TEMP_DIR = r"D:\Boyang\bedlam_render\images\test\temp_upload"

# ==================== 控制选项 ====================
# 测试模式: 如果为True, 则不进行任何删除和上传操作
TEST_MODE = False

# 详细控制 (仅在 TEST_MODE = False 时生效)
KEEP_EQUI = False           # 是否保留中间的全景视角 (equirectangular)
DELETE_6VIEWS = True        # 是否删除原始6视角文件夹
UPLOAD_FISHEYE = False      # 是否上传最后的fisheye压缩包
DELETE_FISHEYE_LOCAL = False # 上传成功后是否删除本地fisheye文件及压缩包
# ====================================================

# 脚本路径
SCRIPT_DIR = Path(__file__).parent
CUBEMAP_SCRIPT = SCRIPT_DIR / "cubemap2equirectangular.py"
FISHEYE_SCRIPT = SCRIPT_DIR / "equirectangular2fisheye.py"

# 视角配置
REQUIRED_VIEWS = ['front', 'back', 'left', 'right', 'up', 'down']
VIEW_COUNT = len(REQUIRED_VIEWS)

# 检查频率(秒)
CHECK_INTERVAL = 2

# 末尾检测机制: 连续多少次没有发现更大的完整序列则认为到末尾
END_DETECTION_THRESHOLD = 50

# 上传重试配置
MAX_UPLOAD_RETRIES = 3  # 上传失败的最大重试次数
UPLOAD_RETRY_DELAY = 5  # 重试延迟(秒),会指数增长

# 上传线程数
UPLOAD_THREADS = 2

# 转换线程配置
CONVERSION_WORKERS = 12

# 内存管理配置
MIN_AVAILABLE_MEMORY_MB = 2000  # 最少可用内存阈值(MB) - 低于此值时减少工作进程数
MIN_REQUIRED_WORKERS = 2  # 最少保持的工作进程数，避免过度减少

# Cubemap转换配置
CUBEMAP_TO_EQUI_CONFIG = {
    'front': 'F',
    'back': 'B',
    'left': 'L',
    'right': 'R',
    'up': 'U',
    'down': 'D'
}
EQUI_HEIGHT = 1024
EQUI_WIDTH = 2048
CROP_TO_SQUARE = True
CROP_MARGIN = 1

# Fisheye转换配置 (FOV模型)
FISHEYE_MODEL = 'FOV'
FISHEYE_OUT_SHAPE = (1024, 1024)
FISHEYE_F = 326
FISHEYE_W = 1.0
FISHEYE_ANGLES = (0, 0, 225)

# 服务器配置
# 使用SSH配置中的别名,会自动读取对应的HostName, User, IdentityFile等
# SSH配置路径: 用户主目录/.ssh/config (如 C:\Users\98391\.ssh\config)
# 配置内容示例:
# Host taku-g1
#   HostName 10.21.40.1
#   User boyang_intern
#   IdentityFile 路径/id_rsa_boyang
DEFAULT_SERVER_ALIAS = "taku-g1"
DEFAULT_SERVER_PATH = "/home/boyang_intern/images/rp_seq_ego"

# ====================================================

# 内存管理函数
def get_available_memory_mb():
    """获取系统可用内存(MB)"""
    try:
        import psutil
        return psutil.virtual_memory().available / (1024 * 1024)
    except ImportError:
        # 如果没有psutil，使用简单的估算
        try:
            import os
            if hasattr(os, 'sysconf'):
                # Linux系统
                return os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_AVPHYS_PAGES') / (1024 * 1024)
        except:
            pass
        return float('inf')  # 无法获取，默认返回无穷大（不限制）

def get_safe_worker_count():
    """
    根据可用内存动态调整工作进程数
    
    Returns:
        int: 安全的工作进程数
    """
    available_mem = get_available_memory_mb()
    
    if available_mem < MIN_AVAILABLE_MEMORY_MB:
        # 内存不足，减少工作进程数
        reduced_workers = max(MIN_REQUIRED_WORKERS, CONVERSION_WORKERS // 2)
        logger.warning(f"系统可用内存不足 ({available_mem:.0f}MB < {MIN_AVAILABLE_MEMORY_MB}MB)，"
                      f"降低工作进程数从 {CONVERSION_WORKERS} 到 {reduced_workers}")
        return reduced_workers
    
    return CONVERSION_WORKERS

# ====================================================

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('auto_process_upload.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


# ==================== 转换辅助函数 ====================

def crop_center_square(img, margin=1):
    """从图像中心裁剪出正方形区域"""
    h, w = img.shape[:2]
    square_size = h - margin
    start_x = (w - square_size) // 2
    start_y = margin // 2
    cropped = img[start_y:start_y + square_size, start_x:start_x + square_size]
    return cropped


def process_cubemap_frame(task_data):
    """
    处理单个帧的cubemap->equirectangular转换（用于多进程）
    
    Args:
        task_data: (seq_num, frame_num, face_paths, output_dir)
    
    Returns:
        (success, seq_num, frame_num, output_path, message)
    """
    seq_num, frame_num, face_paths, output_dir = task_data
    
    try:
        # 读取六个面的图像
        cube_faces = {}
        
        for face, path in face_paths.items():
            img = cv2.imread(str(path))
            if img is None:
                return (False, seq_num, frame_num, None, f"Could not read image '{path}'")
            
            # 裁剪为正方形
            if CROP_TO_SQUARE:
                img = crop_center_square(img, margin=CROP_MARGIN)
            
            cube_faces[face] = img
        
        try:
            # 转换为等距柱状投影
            equi_img = py360convert.c2e(cube_faces, h=EQUI_HEIGHT, w=EQUI_WIDTH, 
                                         mode='bilinear', cube_format='dict')
            
            # 保存结果
            output_filename = f"seq_{seq_num}_frame_{frame_num}_equirectangular.png"
            output_path = Path(output_dir) / output_filename
            cv2.imwrite(str(output_path), equi_img)
            
            return (True, seq_num, frame_num, str(output_path), "Success")
        
        finally:
            # 立即释放内存
            del cube_faces, equi_img
            gc.collect()  # 强制垃圾回收
    
    except Exception as e:
        return (False, seq_num, frame_num, None, str(e))


def process_fisheye_frame(task_data):
    """
    处理单个帧的equirectangular->fisheye转换（用于多进程）
    
    Args:
        task_data: (seq_num, frame_num, input_path, output_dir)
    
    Returns:
        (success, seq_num, frame_num, output_path, message)
    """
    seq_num, frame_num, input_path, output_dir = task_data
    
    try:
        # 创建mapper对象（每个进程独立创建）
        mapper = fisheyeImgConv()
        
        # 读取等距柱状图像
        equi_img = cv2.imread(str(input_path))
        if equi_img is None:
            return (False, seq_num, frame_num, None, "Could not read equirectangular image")
        
        try:
            # 转换为鱼眼 - 使用FOV模型
            # 参数说明: 
            # - outShape: 输出图像尺寸 (H, W)
            # - f: 焦距
            # - w_: FOV模型的畸变系数 w
            # - angles: 相机旋转角度 [roll, pitch, yaw]
            fisheye_img = mapper.equirect2Fisheye_FOV(
                equi_img,
                outShape=FISHEYE_OUT_SHAPE,
                f=FISHEYE_F,
                w_=FISHEYE_W,
                angles=FISHEYE_ANGLES
            )
            
            # 水平翻转
            fisheye_img = cv2.flip(fisheye_img, 1)
            
            # 保存结果
            output_filename = f"seq_{seq_num}_frame_{frame_num}_fisheye.png"
            output_path = Path(output_dir) / output_filename
            cv2.imwrite(str(output_path), fisheye_img)
            
            return (True, seq_num, frame_num, str(output_path), "Success")
        
        finally:
            # 立即释放内存
            del equi_img, fisheye_img, mapper
            gc.collect()  # 强制垃圾回收
    
    except Exception as e:
        return (False, seq_num, frame_num, None, str(e))


def process_complete_frame(task_data):
    """
    全流程处理单个帧: 6视角 -> (内存) -> Equirectangular -> (内存) -> Fisheye -> 保存
    避免中间文件的读写,显著减少IO
    
    Args:
        task_data: (seq_num, frame_num, face_paths, equi_dir, fisheye_dir, keep_equi)
    
    Returns:
        (success, seq_num, frame_num, message)
    """
    seq_num, frame_num, face_paths, equi_dir, fisheye_dir, keep_equi = task_data
    
    try:
        # 1. 读取六个面的图像
        cube_faces = {}
        
        for face, path in face_paths.items():
            img = cv2.imread(str(path))
            if img is None:
                return (False, seq_num, frame_num, f"Could not read image '{path}'")
            
            # 裁剪为正方形
            if CROP_TO_SQUARE:
                img = crop_center_square(img, margin=CROP_MARGIN)
            
            cube_faces[face] = img
        
        try:
            # 2. 转换为等距柱状投影
            equi_img = py360convert.c2e(cube_faces, h=EQUI_HEIGHT, w=EQUI_WIDTH, 
                                         mode='bilinear', cube_format='dict')
            
            # 立即释放cubemap内存
            del cube_faces
            
            # 3. (可选) 保存等距柱状图像
            if keep_equi and equi_dir:
                equi_filename = f"seq_{seq_num}_frame_{frame_num}_equirectangular.png"
                equi_path = Path(equi_dir) / equi_filename
                cv2.imwrite(str(equi_path), equi_img)
            
            # 4. 转换为鱼眼 - 使用FOV模型
            mapper = fisheyeImgConv()
            fisheye_img = mapper.equirect2Fisheye_FOV(
                equi_img,
                outShape=FISHEYE_OUT_SHAPE,
                f=FISHEYE_F,
                w_=FISHEYE_W,
                angles=FISHEYE_ANGLES
            )
            
            # 立即释放equi内存
            del equi_img, mapper
            
            # 5. 水平翻转并保存
            fisheye_img = cv2.flip(fisheye_img, 1)
            
            output_filename = f"seq_{seq_num}_frame_{frame_num}_fisheye.png"
            output_path = Path(fisheye_dir) / output_filename
            cv2.imwrite(str(output_path), fisheye_img)
            
            # 释放fisheye内存
            del fisheye_img
            gc.collect()
            
            return (True, seq_num, frame_num, "Success")
            
        except Exception as e:
            return (False, seq_num, frame_num, str(e))
            
    except Exception as e:
        return (False, seq_num, frame_num, str(e))


# ====================================================


class SequenceProcessor:
    """序列处理器"""
    
    def __init__(self, png_dir, equi_dir, fisheye_dir, temp_dir,
                 server_alias, server_path, 
                 test_mode=TEST_MODE, keep_equi=KEEP_EQUI, 
                 delete_6views=DELETE_6VIEWS, upload_fisheye=UPLOAD_FISHEYE,
                 delete_fisheye_local=DELETE_FISHEYE_LOCAL):
        self.png_dir = Path(png_dir)
        self.equi_dir = Path(equi_dir)
        self.fisheye_dir = Path(fisheye_dir)
        self.temp_dir = Path(temp_dir)
        
        self.server_alias = server_alias
        self.server_path = server_path
        
        # 控制选项
        self.test_mode = test_mode
        self.keep_equi = keep_equi
        self.delete_6views = delete_6views
        self.upload_fisheye = upload_fisheye
        self.delete_fisheye_local = delete_fisheye_local
        
        # 确保输出目录存在
        self.equi_dir.mkdir(parents=True, exist_ok=True)
        self.fisheye_dir.mkdir(parents=True, exist_ok=True)
        self.temp_dir.mkdir(parents=True, exist_ok=True)
        
        # 已处理的序列集合
        self.processed_seqs = set()
        self.processed_seqs_lock = threading.Lock()
        
        # 上传失败的序列集合 (记录人工介入的)
        self.failed_uploads = set()
        self.failed_uploads_lock = threading.Lock()
        
        # 末尾检测计数器: 连续多少次没有发现更大的完整序列
        self.no_larger_seq_count = 0
        
        # 用于匹配子文件夹名称: seq_000000_pov_front
        self.pov_dir_pattern = re.compile(r'seq_(\d+)_pov_(\w+)$')
    
    def get_available_sequences(self):
        """获取PNG目录下所有已创建的序列及其视角"""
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
        """
        检查序列是否有所有6个视角
        
        Args:
            seq_num: 序列号
            sequences: 所有序列字典
        
        Returns:
            bool: 是否有全部6个视角
        """
        if seq_num not in sequences:
            return False
        
        current_views = sequences[seq_num]
        return all(view in current_views for view in REQUIRED_VIEWS)
    
    def get_min_complete_sequence(self):
        """
        获取具有完整6个视角的最小序号
        
        Returns:
            str or None: 最小序号的seq, 如果没有则返回None
        """
        sequences = self.get_available_sequences()
        
        if not sequences:
            return None
        
        # 找到所有具有完整6个视角的序列
        complete_seqs = [seq_num for seq_num in sequences 
                        if self.has_all_views(seq_num, sequences)]
        
        if not complete_seqs:
            return None
        
        # 返回最小的完整序列
        return min(complete_seqs)
    
    def has_larger_complete_sequence(self, seq_num):
        """
        检查是否存在更大序号的完整序列
        
        Args:
            seq_num: 当前序列号 (字符串)
        
        Returns:
            bool: 是否存在更大的完整序列
        """
        sequences = self.get_available_sequences()
        
        # 找到所有具有完整6个视角的序列
        complete_seqs = [seq_num_item for seq_num_item in sequences 
                        if self.has_all_views(seq_num_item, sequences)]
        
        if not complete_seqs:
            return False
        
        # 检查是否存在更大的序列
        current_num = int(seq_num)
        for other_seq in complete_seqs:
            if int(other_seq) > current_num:
                return True
        
        return False
    
    def get_next_sequence_to_process(self):
        """
        获取下一个需要处理的序列
        
        检测逻辑:
        1. 找到具有完整6个视角的最小序号
        2. 如果存在更大的完整序列,则说明最小序列已经完全渲染,可以处理
        3. 如果不存在更大的完整序列,累计检测次数
        4. 当累计检测次数达到阈值,说明到末尾了,处理最小序列后结束
        
        Returns:
            tuple: (seq_num, is_end) 或 None
                - seq_num: 需要处理的序列号
                - is_end: 是否是末尾序列(处理完后脚本结束)
        """
        min_complete_seq = self.get_min_complete_sequence()
        
        # 没有完整的序列
        if min_complete_seq is None:
            self.no_larger_seq_count = 0
            return None
        
        # 已经处理过这个序列了
        with self.processed_seqs_lock:
            if min_complete_seq in self.processed_seqs:
                self.no_larger_seq_count = 0
                return None
        
        # 检查是否存在更大的完整序列
        has_larger = self.has_larger_complete_sequence(min_complete_seq)
        
        if has_larger:
            # 存在更大的完整序列,说明当前序列已经完全渲染,可以处理
            self.no_larger_seq_count = 0
            logger.info(f"发现完整序列 seq_{min_complete_seq} 可以处理")
            return (min_complete_seq, False)
        else:
            # 不存在更大的完整序列,累计检测次数
            self.no_larger_seq_count += 1
            logger.debug(f"未发现更大的完整序列,检测计数: {self.no_larger_seq_count}/{END_DETECTION_THRESHOLD}")
            
            # 如果累计检测次数达到阈值,说明到末尾了
            if self.no_larger_seq_count >= END_DETECTION_THRESHOLD:
                logger.info(f"连续 {END_DETECTION_THRESHOLD} 次未发现更大的序列,认为到末尾,处理最小序列 seq_{min_complete_seq}")
                return (min_complete_seq, True)
            
            return None
    
    def run_cubemap_conversion(self, seq_num):
        """
        运行立方体贴图到等距柱状投影的转换（多进程加速）
        
        改进说明:
        - 允许部分帧失败（成功率>80%即可）
        - 原因：内存不足时某些帧可能失败，但不应中止整个序列
        - 只要有足够的帧完成，该序列就可以继续处理
        """
        logger.info(f"开始转换序列 {seq_num}: cubemap -> equirectangular (多进程模式)")
        
        try:
            # 收集该序列的所有6视角的图像
            sequences = defaultdict(lambda: defaultdict(dict))
            
            for dirname in os.listdir(self.png_dir):
                dir_path = self.png_dir / dirname
                
                if not dir_path.is_dir():
                    continue
                
                # 匹配: seq_000000_pov_front
                match = re.match(r'seq_(\d+)_pov_(\w+)$', dirname)
                if not match:
                    continue
                
                found_seq_num = match.group(1)
                view_name = match.group(2)
                
                # 只处理当前序列
                if found_seq_num != seq_num:
                    continue
                
                # 检查视角名称
                if view_name not in CUBEMAP_TO_EQUI_CONFIG:
                    continue
                
                face = CUBEMAP_TO_EQUI_CONFIG[view_name]
                
                # 收集该视角文件夹中的所有图像
                for filename in os.listdir(dir_path):
                    if not filename.lower().endswith('.png'):
                        continue
                    
                    # 从文件名提取帧编号
                    frame_match = re.match(r'seq_\d+_pov_\w+_(-?\d+)\.png$', filename)
                    if frame_match:
                        frame_num = frame_match.group(1)
                        image_path = dir_path / filename
                        sequences[seq_num][frame_num][face] = image_path
            
            # 准备任务列表
            tasks = []
            for frame_num in sorted(sequences[seq_num].keys()):
                face_paths = sequences[seq_num][frame_num]
                
                # 检查是否有完整的6个面
                if len(face_paths) != 6:
                    logger.warning(f"序列 {seq_num} frame {frame_num} 只有 {len(face_paths)}/6 个面,跳过")
                    continue
                
                task = (seq_num, frame_num, face_paths, str(self.equi_dir))
                tasks.append(task)
            
            if not tasks:
                logger.error(f"序列 {seq_num} 没有找到完整的帧数据")
                return False
            
            # 根据可用内存动态调整工作进程数
            safe_workers = get_safe_worker_count()
            logger.info(f"序列 {seq_num} 共 {len(tasks)} 帧待转换,使用 {safe_workers} 个工作进程")
            
            # 多进程处理
            total_converted = 0
            total_failed = 0
            failed_frames = []
            
            with Pool(processes=safe_workers) as pool:
                for success, found_seq, frame_num, output_path, message in pool.imap_unordered(process_cubemap_frame, tasks):
                    if success:
                        total_converted += 1
                    else:
                        total_failed += 1
                        failed_frames.append((frame_num, message))
                        logger.warning(f"帧转换失败: seq_{found_seq} frame {frame_num}: {message}")
            
            # 池处理完毕，立即进行垃圾回收
            gc.collect()
            
            logger.info(f"序列 {seq_num} equirectangular 转换完成: {total_converted}/{len(tasks)} 帧成功")
            
            # 计算成功率 (允许失败率<20%，即成功率>80%)
            success_rate = total_converted / len(tasks) if len(tasks) > 0 else 0
            MIN_SUCCESS_RATE = 0.8  # 最低成功率80%
            
            if success_rate >= MIN_SUCCESS_RATE:
                logger.info(f"序列 {seq_num} cubemap转换成功率 {success_rate*100:.1f}% ≥ {MIN_SUCCESS_RATE*100:.0f}%, 允许继续处理")
                return True
            else:
                logger.error(f"序列 {seq_num} cubemap转换成功率 {success_rate*100:.1f}% < {MIN_SUCCESS_RATE*100:.0f}%, 转换失败过多")
                return False
        
        except Exception as e:
            logger.error(f"序列 {seq_num} cubemap 转换异常: {e}")
            return False
    
    def get_equirectangular_images_for_seq(self, seq_num):
        """获取指定序列的所有等距柱状图像"""
        pattern = f"seq_{seq_num}_frame_*_equirectangular.png"
        return list(self.equi_dir.glob(pattern))
    
    def run_fisheye_conversion(self, seq_num):
        """
        运行等距柱状投影到鱼眼图像的转换（多进程加速）
        
        改进说明:
        - 允许部分帧失败（成功率>80%即可）
        - 原因：内存不足时某些帧可能失败，但不应中止整个序列
        - 只要有足够的帧完成，该序列就可以继续处理
        """
        logger.info(f"开始转换序列 {seq_num}: equirectangular -> fisheye (多进程模式)")
        
        try:
            # 获取该序列的所有equirectangular图像
            pattern = f"seq_{seq_num}_frame_*_equirectangular.png"
            equi_images = list(self.equi_dir.glob(pattern))
            
            if not equi_images:
                logger.error(f"序列 {seq_num} 没有找到equirectangular图像")
                return None
            
            # 为当前序列创建输出目录
            seq_fisheye_dir = self.fisheye_dir / f"seq_{seq_num}"
            seq_fisheye_dir.mkdir(exist_ok=True)
            
            # 准备任务列表
            tasks = []
            for img_path in equi_images:
                # 从文件名提取帧编号: seq_000000_frame_0000_equirectangular.png
                match = re.match(r'seq_(\d+)_frame_(-?\d+)_equirectangular\.png$', img_path.name)
                if match:
                    frame_num = match.group(2)
                    task = (seq_num, frame_num, str(img_path), str(seq_fisheye_dir))
                    tasks.append(task)
            
            # 根据可用内存动态调整工作进程数
            safe_workers = get_safe_worker_count()
            logger.info(f"序列 {seq_num} 共 {len(tasks)} 帧待转换,使用 {safe_workers} 个工作进程")
            
            # 多进程处理
            total_converted = 0
            total_failed = 0
            failed_frames = []
            
            with Pool(processes=safe_workers) as pool:
                for success, found_seq, frame_num, output_path, message in pool.imap_unordered(process_fisheye_frame, tasks):
                    if success:
                        total_converted += 1
                    else:
                        total_failed += 1
                        failed_frames.append((frame_num, message))
                        logger.warning(f"帧转换失败: seq_{found_seq} frame {frame_num}: {message}")
            
            # 池处理完毕，立即进行垃圾回收
            gc.collect()
            
            logger.info(f"序列 {seq_num} fisheye 转换完成: {total_converted}/{len(tasks)} 帧成功")
            
            # 计算成功率 (允许失败率<20%，即成功率>80%)
            success_rate = total_converted / len(tasks) if len(tasks) > 0 else 0
            MIN_SUCCESS_RATE = 0.8  # 最低成功率80%
            
            if success_rate >= MIN_SUCCESS_RATE:
                logger.info(f"序列 {seq_num} 成功率 {success_rate*100:.1f}% ≥ {MIN_SUCCESS_RATE*100:.0f}%, 允许继续处理")
                # 即使有部分帧失败，也返回目录以便继续处理
                return seq_fisheye_dir
            else:
                logger.error(f"序列 {seq_num} 成功率 {success_rate*100:.1f}% < {MIN_SUCCESS_RATE*100:.0f}%, 转换失败过多")
                return None
        
        except Exception as e:
            logger.error(f"序列 {seq_num} fisheye 转换异常: {e}")
            return None
    
    def package_and_upload(self, seq_num, fisheye_dir):
        """打包并上传鱼眼图像到服务器（包含重试机制）"""
        logger.info(f"开始打包序列 {seq_num} 的 fisheye 图像")
        
        # 创建压缩包
        archive_name = f"seq_{seq_num}_fisheye"
        archive_path = self.temp_dir / archive_name
        
        try:
            # 使用shutil创建zip压缩包
            shutil.make_archive(str(archive_path), 'zip', fisheye_dir)
            zip_file = archive_path.with_suffix('.zip')
            
            logger.info(f"压缩包创建完成: {zip_file}")
            
            # 上传到服务器（包含重试）
            return self._upload_with_retry(seq_num, zip_file)
            
        except Exception as e:
            logger.error(f"序列 {seq_num} 打包异常: {e}")
            return None
    
    def _upload_with_retry(self, seq_num, zip_file, retry_count=0):
        """
        带重试的上传函数
        
        Args:
            seq_num: 序列号
            zip_file: 压缩包路径
            retry_count: 当前重试次数
        
        Returns:
            zip_file 如果成功，None 如果失败
        """
        logger.info(f"开始上传序列 {seq_num} 到服务器 ({self.server_alias}:{self.server_path})")
        
        # 使用SSH配置中的别名进行SCP
        remote_path = f"{self.server_alias}:{self.server_path}/"
        
        scp_cmd = [
            "scp",
            str(zip_file),
            remote_path
        ]
        
        logger.info(f"执行命令: {' '.join(scp_cmd)}")
        
        try:
            result = subprocess.run(scp_cmd, capture_output=True, text=True, check=True, timeout=300)
            logger.info(f"序列 {seq_num} 上传完成")
            logger.info(f"远程文件地址: {remote_path}{zip_file.name}")
            return zip_file
        
        except subprocess.TimeoutExpired:
            error_msg = f"序列 {seq_num} 上传超时 (300秒)"
            logger.error(error_msg)
            
            # 重试逻辑
            if retry_count < MAX_UPLOAD_RETRIES:
                retry_delay = UPLOAD_RETRY_DELAY * (2 ** retry_count)  # 指数退避
                logger.warning(f"将在 {retry_delay} 秒后进行第 {retry_count + 1} 次重试...")
                time.sleep(retry_delay)
                return self._upload_with_retry(seq_num, zip_file, retry_count + 1)
            else:
                logger.error(f"序列 {seq_num} 达到最大重试次数 ({MAX_UPLOAD_RETRIES}),放弃上传")
                with self.failed_uploads_lock:
                    self.failed_uploads.add(seq_num)
                self._log_failed_upload(seq_num, error_msg)
                return None
        
        except subprocess.CalledProcessError as e:
            error_msg = f"序列 {seq_num} SCP命令执行失败: {e.stderr}"
            logger.error(error_msg)
            
            # 判断是否可重试的错误
            is_transient = any(keyword in e.stderr.lower() for keyword in 
                             ['connection reset', 'connection refused', 'timeout', 'broken pipe', 'connection lost'])
            
            if is_transient and retry_count < MAX_UPLOAD_RETRIES:
                retry_delay = UPLOAD_RETRY_DELAY * (2 ** retry_count)
                logger.warning(f"检测到临时网络错误,将在 {retry_delay} 秒后进行第 {retry_count + 1} 次重试...")
                time.sleep(retry_delay)
                return self._upload_with_retry(seq_num, zip_file, retry_count + 1)
            elif is_transient:
                logger.error(f"序列 {seq_num} 达到最大重试次数 ({MAX_UPLOAD_RETRIES}),放弃上传")
                with self.failed_uploads_lock:
                    self.failed_uploads.add(seq_num)
                self._log_failed_upload(seq_num, error_msg)
                return None
            else:
                # 永久性错误（如权限问题、路径不存在）
                logger.error(f"序列 {seq_num} 遇到永久性错误,不再重试: {e.stderr}")
                with self.failed_uploads_lock:
                    self.failed_uploads.add(seq_num)
                self._log_failed_upload(seq_num, f"永久错误: {e.stderr}")
                return None
        
        except Exception as e:
            error_msg = f"序列 {seq_num} 上传异常: {e}"
            logger.error(error_msg)
            
            if retry_count < MAX_UPLOAD_RETRIES:
                retry_delay = UPLOAD_RETRY_DELAY * (2 ** retry_count)
                logger.warning(f"将在 {retry_delay} 秒后进行第 {retry_count + 1} 次重试...")
                time.sleep(retry_delay)
                return self._upload_with_retry(seq_num, zip_file, retry_count + 1)
            else:
                logger.error(f"序列 {seq_num} 达到最大重试次数 ({MAX_UPLOAD_RETRIES}),放弃上传")
                with self.failed_uploads_lock:
                    self.failed_uploads.add(seq_num)
                self._log_failed_upload(seq_num, error_msg)
                return None
    
    def _log_failed_upload(self, seq_num, error_msg):
        """记录失败的上传到文件,供人工恢复"""
        try:
            failed_log_path = Path('failed_uploads.log')
            with open(failed_log_path, 'a', encoding='utf-8') as f:
                f.write(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] seq_{seq_num}: {error_msg}\n")
            logger.info(f"已记录失败信息到 {failed_log_path}")
        except Exception as e:
            logger.error(f"记录失败信息时出错: {e}")
    
    def cleanup_after_upload(self, seq_num, zip_file, fisheye_dir):
        """根据配置清理本地文件"""
        if self.test_mode:
            logger.info(f"测试模式: 跳过序列 {seq_num} 的清理操作")
            return

        logger.info(f"开始清理序列 {seq_num} 的本地文件")
        
        try:
            # 1. 清理 equirectangular 图像
            if not self.keep_equi:
                pattern = f"seq_{seq_num}_frame_*_equirectangular.png"
                equi_images = list(self.equi_dir.glob(pattern))
                for img in equi_images:
                    img.unlink()
                logger.info(f"已删除 {len(equi_images)} 个 equirectangular 图像")
            else:
                logger.info(f"保留 equirectangular 图像")

            # 2. 清理原始的6个视角文件夹
            if self.delete_6views:
                for view in REQUIRED_VIEWS:
                    view_dir = self.png_dir / f"seq_{seq_num}_pov_{view}"
                    if view_dir.exists():
                        shutil.rmtree(view_dir)
                        logger.info(f"已删除原始视角目录: {view_dir}")
            else:
                logger.info(f"保留原始6视角目录")

            # 3. 清理 fisheye 图像及压缩包
            if self.delete_fisheye_local:
                # 删除压缩包
                if zip_file and zip_file.exists():
                    zip_file.unlink()
                    logger.info(f"已删除压缩包: {zip_file}")
                
                # 删除fisheye图像目录
                if fisheye_dir and fisheye_dir.exists():
                    shutil.rmtree(fisheye_dir)
                    logger.info(f"已删除 fisheye 目录: {fisheye_dir}")
            else:
                logger.info(f"保留本地 fisheye 文件")
            
            logger.info(f"序列 {seq_num} 清理流程执行完毕")
            
        except Exception as e:
            logger.error(f"清理序列 {seq_num} 时出错: {e}")
    
    def handle_completed_conversion(self, seq_num, fisheye_dir):
        """
        处理完成的转换：打包上传并清理
        """
        logger.info(f"开始处理序列 {seq_num} 的后续操作")
        
        try:
            zip_file = None
            upload_success = False

            if self.test_mode:
                logger.info(f"测试模式: 跳过打包和上传操作")
                upload_success = True # 模拟成功以便继续
            elif not self.upload_fisheye:
                logger.info(f"配置要求: 跳过上传操作")
                upload_success = True # 模拟成功
            else:
                # 正常打包并上传
                zip_file = self.package_and_upload(seq_num, fisheye_dir)
                if zip_file is not None:
                    logger.info(f"序列 {seq_num} 上传成功")
                    upload_success = True
                else:
                    logger.warning(f"序列 {seq_num} 上传最终失败")
                    upload_success = False
            
            # 清理本地文件 (cleanup_after_upload 内部会处理 test_mode)
            try:
                self.cleanup_after_upload(seq_num, zip_file, fisheye_dir)
            except Exception as e:
                logger.error(f"序列 {seq_num} 清理时出错: {e}")
            
            # 始终标记序列为已处理
            with self.processed_seqs_lock:
                self.processed_seqs.add(seq_num)
            
            if upload_success:
                logger.info(f"序列 {seq_num} 处理完成 (上传成功)")
            else:
                logger.warning(f"序列 {seq_num} 处理完成 (上传失败,已在 failed_uploads.log 中记录)")
        
        except Exception as e:
            logger.error(f"处理序列 {seq_num} 时出错: {e}")
            # 即使出异常,也标记为已处理,避免无限重试
            with self.processed_seqs_lock:
                self.processed_seqs.add(seq_num)
    
    def run_combined_processing(self, seq_num):
        """
        运行合并的转换流程 (6 views -> fisheye)
        
        Returns:
            fisheye_dir (Path) or None
        """
        logger.info(f"开始处理序列 {seq_num}: 6 views -> fisheye (合并流程, 内存中处理)")
        
        try:
            # 收集该序列的所有6视角的图像
            sequences = defaultdict(lambda: defaultdict(dict))
            
            for dirname in os.listdir(self.png_dir):
                dir_path = self.png_dir / dirname
                
                if not dir_path.is_dir():
                    continue
                
                # 匹配: seq_000000_pov_front
                match = re.match(r'seq_(\d+)_pov_(\w+)$', dirname)
                if not match:
                    continue
                
                found_seq_num = match.group(1)
                view_name = match.group(2)
                
                # 只处理当前序列
                if found_seq_num != seq_num:
                    continue
                
                # 检查视角名称
                if view_name not in CUBEMAP_TO_EQUI_CONFIG:
                    continue
                
                face = CUBEMAP_TO_EQUI_CONFIG[view_name]
                
                # 收集该视角文件夹中的所有图像
                for filename in os.listdir(dir_path):
                    if not filename.lower().endswith('.png'):
                        continue
                    
                    # 从文件名提取帧编号
                    frame_match = re.match(r'seq_\d+_pov_\w+_(-?\d+)\.png$', filename)
                    if frame_match:
                        frame_num = frame_match.group(1)
                        image_path = dir_path / filename
                        sequences[seq_num][frame_num][face] = image_path
            
            # 为当前序列创建输出目录
            seq_fisheye_dir = self.fisheye_dir / f"seq_{seq_num}"
            seq_fisheye_dir.mkdir(exist_ok=True)
            
            # 准备任务列表
            tasks = []
            for frame_num in sorted(sequences[seq_num].keys()):
                face_paths = sequences[seq_num][frame_num]
                
                # 检查是否有完整的6个面
                if len(face_paths) != 6:
                    logger.warning(f"序列 {seq_num} frame {frame_num} 只有 {len(face_paths)}/6 个面,跳过")
                    continue
                
                # task_data: (seq_num, frame_num, face_paths, equi_dir, fisheye_dir, keep_equi)
                task = (seq_num, frame_num, face_paths, str(self.equi_dir), str(seq_fisheye_dir), self.keep_equi)
                tasks.append(task)
            
            if not tasks:
                logger.error(f"序列 {seq_num} 没有找到完整的帧数据")
                return None
            
            # 根据可用内存动态调整工作进程数
            safe_workers = get_safe_worker_count()
            logger.info(f"序列 {seq_num} 共 {len(tasks)} 帧待处理,使用 {safe_workers} 个工作进程")
            
            # 多进程处理
            total_converted = 0
            total_failed = 0
            
            with Pool(processes=safe_workers) as pool:
                for success, found_seq, frame_num, message in pool.imap_unordered(process_complete_frame, tasks):
                    if success:
                        total_converted += 1
                    else:
                        total_failed += 1
                        logger.warning(f"帧处理失败: seq_{found_seq} frame {frame_num}: {message}")
            
            # 池处理完毕，立即进行垃圾回收
            gc.collect()
            
            logger.info(f"序列 {seq_num} 处理完成: {total_converted}/{len(tasks)} 帧成功")
            
            # 计算成功率 (允许失败率<20%，即成功率>80%)
            success_rate = total_converted / len(tasks) if len(tasks) > 0 else 0
            MIN_SUCCESS_RATE = 0.8  # 最低成功率80%
            
            if success_rate >= MIN_SUCCESS_RATE:
                logger.info(f"序列 {seq_num} 成功率 {success_rate*100:.1f}% ≥ {MIN_SUCCESS_RATE*100:.0f}%, 允许继续处理")
                return seq_fisheye_dir
            else:
                logger.error(f"序列 {seq_num} 成功率 {success_rate*100:.1f}% < {MIN_SUCCESS_RATE*100:.0f}%, 失败过多")
                return None
        
        except Exception as e:
            logger.error(f"序列 {seq_num} 处理异常: {e}")
            return None

    def run(self, use_threading=False):
        """
        主运行循环
        
        架构说明:
        - 单线程检测 + 单线程打包上传 (避免进程竞争)
        - 多进程转换 (cubemap和fisheye转换使用Pool并行)
        - 理由: 转换很快(多进程并行),上传比较快,所以主线程足以处理
        
        流程:
        1. 主线程: 检测完整序列
        2. 主线程: 使用 cubemap 转换 (启动多进程Pool)
        3. 主线程: 使用 fisheye 转换 (启动多进程Pool)
        4. 主线程: 打包+上传 (单线程,很快)
        5. 主线程: 清理 
        6. 重复 1-5
        """
        logger.info("=" * 60)
        logger.info("自动处理脚本启动")
        logger.info("=" * 60)
        logger.info(f"监控目录: {self.png_dir}")
        logger.info(f"等距柱状输出目录: {self.equi_dir}")
        logger.info(f"鱼眼输出目录: {self.fisheye_dir}")
        logger.info(f"临时文件目录: {self.temp_dir}")
        logger.info(f"服务器别名: {self.server_alias}")
        logger.info(f"远程路径: {self.server_path}")
        logger.info(f"检查间隔: {CHECK_INTERVAL}秒")
        logger.info(f"末尾检测阈值: {END_DETECTION_THRESHOLD}次检查")
        logger.info(f"转换工作进程数: {CONVERSION_WORKERS} (cubemap和fisheye转换并行)")
        logger.info("=" * 60)
        logger.info("架构: 单线程检测+打包上传 + 多进程转换")
        logger.info("=" * 60)
        
        end_reached = False
        
        try:
            while True:
                # 获取下一个需要处理的序列
                result = self.get_next_sequence_to_process()
                
                if result:
                    seq_num, is_end = result
                    
                    logger.info(f"处理序列 {seq_num}...")
                    
                    # 1. 合并处理: 6 views -> Fisheye (内存中处理)
                    fisheye_dir = self.run_combined_processing(seq_num)
                    if not fisheye_dir:
                        logger.error(f"序列 {seq_num} 处理失败: 转换失败")
                        with self.processed_seqs_lock:
                            self.processed_seqs.add(seq_num)
                        
                        if is_end:
                            end_reached = True
                            break
                        continue
                    
                    # 3. 打包上传清理 (单线程,主线程处理)
                    self.handle_completed_conversion(seq_num, fisheye_dir)
                    
                    # 检查是否到末尾
                    if is_end:
                        end_reached = True
                        logger.info("末尾序列已处理完毕,脚本结束")
                        break
                
                else:
                    logger.info(f"等待新序列... (已处理: {len(self.processed_seqs)} 个序列, 末尾计数: {self.no_larger_seq_count}/{END_DETECTION_THRESHOLD})")
                    time.sleep(CHECK_INTERVAL)
        
        except KeyboardInterrupt:
            logger.info("\n收到中断信号,正在关闭...")
        
        finally:
            logger.info("=" * 60)
            logger.info(f"脚本已安全退出 (已处理 {len(self.processed_seqs)} 个序列)")
            logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='自动化处理渲染序列并上传到服务器(taku-g1)',
        formatter_class=argparse.RawTextHelpFormatter
    )
    
    parser.add_argument(
        '--png_dir',
        type=str,
        default=DEFAULT_PNG_DIR,
        help=f'PNG图像根目录. 默认: {DEFAULT_PNG_DIR}'
    )
    parser.add_argument(
        '--equi_dir',
        type=str,
        default=DEFAULT_EQUI_DIR,
        help=f'等距柱状图像输出目录. 默认: {DEFAULT_EQUI_DIR}'
    )
    parser.add_argument(
        '--fisheye_dir',
        type=str,
        default=DEFAULT_FISHEYE_DIR,
        help=f'鱼眼图像输出目录. 默认: {DEFAULT_FISHEYE_DIR}'
    )
    parser.add_argument(
        '--temp_dir',
        type=str,
        default=DEFAULT_TEMP_DIR,
        help=f'临时文件目录. 默认: {DEFAULT_TEMP_DIR}'
    )
    parser.add_argument(
        '--server_alias',
        type=str,
        default=DEFAULT_SERVER_ALIAS,
        help=f'SSH配置中的服务器别名. 默认: {DEFAULT_SERVER_ALIAS}'
    )
    parser.add_argument(
        '--server_path',
        type=str,
        default=DEFAULT_SERVER_PATH,
        help=f'服务器上传路径. 默认: {DEFAULT_SERVER_PATH}'
    )
    
    # 新增控制选项
    parser.add_argument(
        '--test',
        action='store_true',
        default=TEST_MODE,
        help='测试模式: 不进行任何删除和上传操作'
    )
    parser.add_argument(
        '--keep_equi',
        action='store_true',
        default=KEEP_EQUI,
        help='保留中间生成的全景(equirectangular)图像'
    )
    parser.add_argument(
        '--delete_6views',
        action='store_true',
        default=DELETE_6VIEWS,
        help='处理完成后删除原始的6个视角文件夹'
    )
    parser.add_argument(
        '--upload',
        action='store_true',
        default=UPLOAD_FISHEYE,
        help='上传最终生成的鱼眼(fisheye)图像'
    )
    parser.add_argument(
        '--delete_local',
        action='store_true',
        default=DELETE_FISHEYE_LOCAL,
        help='上传成功后删除本地的鱼眼图像'
    )
    
    args = parser.parse_args()
    
    processor = SequenceProcessor(
        args.png_dir,
        args.equi_dir,
        args.fisheye_dir,
        args.temp_dir,
        args.server_alias,
        args.server_path,
        test_mode=args.test,
        keep_equi=args.keep_equi,
        delete_6views=args.delete_6views,
        upload_fisheye=args.upload,
        delete_fisheye_local=args.delete_local
    )
    
    processor.run()


if __name__ == '__main__':
    main()

# ==================== 使用示例 ====================
#
# 1. 默认配置（推荐）:
#    python auto_process_upload.py
#
# 2. 测试模式 (不删除不上传):
#    python auto_process_upload.py --test
#
# 3. 正式运行 (保留全景图, 删除6views, 上传鱼眼并删除本地):
#    python auto_process_upload.py --keep_equi --delete_6views --upload --delete_local
#
# 4. 自定义PNG目录:
#    python auto_process_upload.py --png_dir D:\render\png
#
# 3. 自定义所有路径:
#    python auto_process_upload.py \
#      --png_dir D:\render\png \
#      --equi_dir D:\render\equi \
#      --fisheye_dir D:\render\fisheye \
#      --temp_dir D:\render\temp
#
# ==================== 性能优化总结 ====================
#
# 架构: 单线程检测+上传 + 多进程转换
#
# 1. 检测和上传 (主线程, 单线程):
#    - 检测完整序列 (轻量级操作)
#    - 打包fisheye文件夹为zip (快速)
#    - SCP上传到服务器 (网络限制,主要瓶颈)
#    - 清理本地文件
#    - 单线程足以处理,避免竞争条件
#
# 2. cubemap -> equirectangular 转换:
#    - 自动使用 {CONVERSION_WORKERS} 个工作进程 (CPU_COUNT - 1)
#    - 支持单序列内多帧并行处理
#    - 采用 multiprocessing.Pool + imap_unordered 实现
#    - 预期性能: 7倍加速 (在8核系统上)
#
# 3. equirectangular -> fisheye 转换:
#    - 自动使用 {CONVERSION_WORKERS} 个工作进程
#    - 支持单序列内多帧并行处理
#    - 采用 multiprocessing.Pool + imap_unordered 实现
#    - 预期性能: 7倍加速 (在8核系统上)
#
# 为什么不使用多线程上传?
# - 转换速度快(多进程并行),已足以追上上传速度
# - 主线程完成转换后,上传都比较快
# - 单线程避免文件竞争问题(如zip文件被多个线程访问)
# - 代码简洁性更好,调试更容易
#
# ==================== 工作流程 ====================
#
# 1. 脚本监控PNG目录下所有 seq_*_pov_* 的文件夹
# 2. 找到具有完整6个视角(front/back/left/right/up/down)的最小序号
# 3. 检查是否存在更大序号的完整序列:
#    - 如果存在: 最小序列已完全渲染,立即处理
#    - 如果不存在: 继续等待
# 4. 当连续 {END_DETECTION_THRESHOLD} 次未发现更大序列时,认为到末尾
# 5. 处理末尾序列后脚本自动结束
# 6. 处理流程: 
#    - cubemap -> equirectangular (多进程并行,用户不需配置)
#    - equirectangular -> fisheye (多进程并行,用户不需配置)
#    - 打包上传 -> 清理本地
#
# ==================== 序列号特性 ====================
#
# - 序列号不一定从0开始,可以从任意值开始
# - 序列号不必连续,中间可能有空缺
# - 序列号保证单调递增
# - 脚本按找到的最小完整序列号顺序处理
#
# ==================== SSH配置 ====================
#
# SSH配置文件应该位于用户主目录的 .ssh/config
# 配置示例:
#
#    Host taku-g1
#      HostName 10.21.40.1
#      User boyang_intern
#      IdentityFile ~/.ssh/id_rsa_boyang
#
# 脚本会自动使用该配置进行SCP传输
# ====================================================
