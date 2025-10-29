#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
大文件夹传输脚本 - Windows to Linux via rsync over SSH
用途: 将本地大型文件夹分割压缩后传输至远程服务器
特性: 断点续传、自动重试、进度显示、验证完整性
"""

import os
import sys
import subprocess
import tarfile
import time
import math
from pathlib import Path
from typing import List, Tuple

# ==================== 配置参数 ====================
# 本地路径 (Windows)
SOURCE_DIR = r"C:\Users\98391\Desktop\Boyang\my_bedlam_render\image\png"
ARCHIVE_DIR = r"C:\Users\98391\Desktop\Boyang\archives"

# SSH 配置路径 (Windows)
SSH_CONFIG_PATH = r"C:\Users\98391\.ssh\config"

# 远程路径 (Linux)
REMOTE_HOST = "taku-g1"  # 使用 SSH config 别名（也可以用 IP: 10.21.40.1）
REMOTE_USER = "boyang_intern"
REMOTE_DIR = "/home/boyang_intern/images/highbmi_image_3rd"

# 分割与重试参数
NUM_PARTS = 5  # 分割成几个部分 (可调整: 2-10)
MAX_RETRIES = 5  # 最大重试次数
RETRY_DELAY = 10  # 重试间隔 (秒)
SIZE_TOLERANCE_MB = 1  # 文件大小验证容差 (MB)

# 调试模式 (设为 True 显示完整命令和详细输出)
DEBUG_MODE = True

# SSH 连接选项
SSH_OPTIONS = [
    "ServerAliveInterval=10",
    "ServerAliveCountMax=3",
    "ConnectTimeout=15",
    "TCPKeepAlive=yes",
    "StrictHostKeyChecking=no"
]

# 压缩包命名前缀
ARCHIVE_PREFIX = "highbmi_image_3rd"

# ==================== 工具函数 ====================

def windows_to_git_bash_path(windows_path: str) -> str:
    """
    将 Windows 路径转换为 Git Bash 格式
    C:/path -> /c/path
    """
    # 处理反斜杠
    path = windows_path.replace('\\', '/')
    
    # 处理盘符 (C: -> /c)
    if len(path) >= 2 and path[1] == ':':
        drive = path[0].lower()
        path = f"/{drive}{path[2:]}"
    
    return path


def get_subfolders(source_dir: str) -> List[str]:
    """
    获取源目录下的所有子文件夹 (仅一级子目录)
    """
    if not os.path.exists(source_dir):
        raise FileNotFoundError(f"源目录不存在: {source_dir}")
    
    subfolders = []
    for item in os.listdir(source_dir):
        item_path = os.path.join(source_dir, item)
        if os.path.isdir(item_path):
            subfolders.append(item)
    
    if not subfolders:
        raise ValueError(f"源目录无子文件夹: {source_dir}")
    
    print(f"✓ 检测到 {len(subfolders)} 个子文件夹")
    return sorted(subfolders)


def split_into_parts(subfolders: List[str], num_parts: int) -> List[List[str]]:
    """
    将子文件夹列表均匀分割成 num_parts 部分
    """
    total = len(subfolders)
    size_per_part = math.ceil(total / num_parts)
    
    parts = []
    for i in range(num_parts):
        start = i * size_per_part
        end = min(start + size_per_part, total)
        if start < total:
            parts.append(subfolders[start:end])
    
    return parts


def create_tarball(source_dir: str, subfolders: List[str], output_path: str) -> Tuple[bool, int]:
    """
    创建 tar.gz 压缩包
    
    Args:
        source_dir: 源目录路径
        subfolders: 要压缩的子文件夹列表
        output_path: 输出压缩包路径
    
    Returns:
        (成功标志, 压缩包大小)
    """
    print(f"  → 开始压缩 {len(subfolders)} 个子文件夹...")
    
    try:
        with tarfile.open(output_path, "w:gz") as tar:
            for idx, subfolder in enumerate(subfolders, 1):
                subfolder_path = os.path.join(source_dir, subfolder)
                # arcname 保留相对路径结构
                tar.add(subfolder_path, arcname=subfolder)
                
                if idx % 100 == 0:
                    print(f"    已处理: {idx}/{len(subfolders)}")
        
        size_bytes = os.path.getsize(output_path)
        size_gb = size_bytes / (1024**3)
        print(f"  ✓ 压缩完成: {size_gb:.2f} GB ({size_bytes} bytes)")
        return True, size_bytes
    
    except Exception as e:
        print(f"  ✗ 压缩失败: {e}")
        if os.path.exists(output_path):
            os.remove(output_path)
        return False, 0


def get_remote_file_size(remote_path: str) -> int:
    """
    通过 SSH 获取远程文件大小 (bytes)
    """
    ssh_opts = " ".join([f"-o {opt}" for opt in SSH_OPTIONS])
    
    # 指定 SSH config 文件路径（Git Bash 格式）
    ssh_config_git = windows_to_git_bash_path(SSH_CONFIG_PATH)
    
    cmd = (
        f'bash -c "'
        f"ssh {ssh_opts} -F {ssh_config_git} "
        f"{REMOTE_USER}@{REMOTE_HOST} "
        f"'stat -c %s {remote_path} 2>/dev/null || echo 0'"
        f'"'
    )
    
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=30
        )
        
        if result.returncode == 0:
            size_str = result.stdout.strip()
            return int(size_str) if size_str.isdigit() else 0
        else:
            return 0
    
    except Exception as e:
        print(f"    警告: 无法获取远程文件大小 - {e}")
        return 0


def test_ssh_connection() -> bool:
    """
    测试 SSH 连接是否正常
    """
    print("\n[预检] 测试 SSH 连接...")
    
    # 检查 SSH config 是否存在
    if os.path.exists(SSH_CONFIG_PATH):
        print(f"✓ 找到 SSH config: {SSH_CONFIG_PATH}")
    else:
        print(f"⚠ SSH config 未找到: {SSH_CONFIG_PATH}")
        print(f"  将使用默认 SSH 配置")
    
    ssh_opts = " ".join([f"-o {opt}" for opt in SSH_OPTIONS])
    ssh_config_git = windows_to_git_bash_path(SSH_CONFIG_PATH)
    
    cmd = (
        f'bash -c "'
        f"ssh {ssh_opts} -F {ssh_config_git} "
        f"{REMOTE_USER}@{REMOTE_HOST} "
        f"'echo SSH_CONNECTION_OK'"
        f'"'
    )
    
    if DEBUG_MODE:
        print(f"  [DEBUG] SSH 测试命令:")
        print(f"  {cmd}\n")
    
    try:
        result = subprocess.run(
            cmd,
            shell=True,
            capture_output=True,
            text=True,
            timeout=30
        )
        
        if DEBUG_MODE:
            print(f"  [DEBUG] 返回码: {result.returncode}")
            print(f"  [DEBUG] stdout: {result.stdout.strip()}")
            print(f"  [DEBUG] stderr: {result.stderr.strip()}\n")
        
        if result.returncode == 0 and "SSH_CONNECTION_OK" in result.stdout:
            print("✓ SSH 连接正常\n")
            return True
        else:
            print(f"✗ SSH 连接失败")
            print(f"  返回码: {result.returncode}")
            if result.stderr:
                print(f"  错误信息: {result.stderr}")
            return False
    
    except Exception as e:
        print(f"✗ SSH 连接测试异常: {e}")
        return False


def transfer_with_rsync(local_path: str, remote_path: str, local_size: int) -> bool:
    """
    使用 rsync 传输文件 (带重试和进度显示)
    
    Args:
        local_path: 本地文件路径 (Windows)
        remote_path: 远程目标路径
        local_size: 本地文件大小 (用于验证)
    
    Returns:
        传输是否成功
    """
    local_git = windows_to_git_bash_path(local_path)
    
    # 修复：SSH 选项需要每个独立用 -o 连接
    ssh_opts = " ".join([f"-o {opt}" for opt in SSH_OPTIONS])
    
    # 使用 SSH config 文件（Git Bash 格式）
    ssh_config_git = windows_to_git_bash_path(SSH_CONFIG_PATH)
    
    # 构建 rsync 命令
    rsync_cmd = (
        f'bash -c "'
        f"rsync -avz --progress --partial "
        f"-e 'ssh {ssh_opts} -F {ssh_config_git}' "
        f"{local_git} "
        f"{REMOTE_USER}@{REMOTE_HOST}:{remote_path}"
        f'"'
    )
    
    for attempt in range(1, MAX_RETRIES + 1):
        print(f"  → 传输尝试 {attempt}/{MAX_RETRIES}...")
        
        # 调试模式：显示完整命令
        if DEBUG_MODE:
            print(f"\n  [DEBUG] 完整 rsync 命令:")
            print(f"  {rsync_cmd}\n")
        
        try:
            # 执行 rsync (实时输出)
            process = subprocess.Popen(
                rsync_cmd,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                universal_newlines=True
            )
            
            # 过滤并显示输出
            for line in process.stdout:
                line = line.strip()
                # 调试模式显示所有输出
                if DEBUG_MODE:
                    if line:
                        print(f"    {line}")
                else:
                    # 过滤冗余信息
                    if line and not any(skip in line.lower() for skip in ['rekeying', 'sending incremental']):
                        # 只显示关键进度信息
                        if any(key in line for key in ['%', 'sent', 'received', 'total size']):
                            print(f"    {line}")
            
            process.wait()
            
            if process.returncode == 0:
                print(f"  ✓ rsync 传输完成")
                
                # 验证文件大小
                print(f"  → 验证远程文件完整性...")
                remote_file = f"{remote_path}/{os.path.basename(local_path)}"
                remote_size = get_remote_file_size(remote_file)
                
                size_diff_mb = abs(local_size - remote_size) / (1024**2)
                
                if remote_size == 0:
                    print(f"    警告: 无法获取远程文件大小，跳过验证")
                    return True  # 假设成功
                
                if size_diff_mb <= SIZE_TOLERANCE_MB:
                    print(f"  ✓ 验证通过: 本地 {local_size} bytes, 远程 {remote_size} bytes (差异 {size_diff_mb:.2f} MB)")
                    return True
                else:
                    print(f"  ✗ 验证失败: 大小不匹配 (差异 {size_diff_mb:.2f} MB)")
                    if attempt < MAX_RETRIES:
                        print(f"    等待 {RETRY_DELAY} 秒后重试...")
                        time.sleep(RETRY_DELAY)
                        continue
                    else:
                        return False
            
            else:
                print(f"  ✗ rsync 失败 (退出码: {process.returncode})")
                if attempt < MAX_RETRIES:
                    print(f"    等待 {RETRY_DELAY} 秒后重试...")
                    time.sleep(RETRY_DELAY)
                else:
                    return False
        
        except subprocess.TimeoutExpired:
            print(f"  ✗ 传输超时")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY)
            else:
                return False
        
        except Exception as e:
            print(f"  ✗ 传输异常: {e}")
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAY)
            else:
                return False
    
    return False


def main():
    """
    主流程
    """
    print("=" * 70)
    print("大文件夹传输脚本启动")
    print("=" * 70)
    print(f"源目录: {SOURCE_DIR}")
    print(f"目标: {REMOTE_USER}@{REMOTE_HOST}:{REMOTE_DIR}")
    print(f"分割数: {NUM_PARTS} parts")
    print("=" * 70)
    
    # 检查环境
    if not os.path.exists(SOURCE_DIR):
        print(f"✗ 错误: 源目录不存在 - {SOURCE_DIR}")
        sys.exit(1)
    
    # 创建归档目录
    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    print(f"✓ 归档目录: {ARCHIVE_DIR}")
    
    # 测试 SSH 连接
    if not test_ssh_connection():
        print("\n提示: SSH 连接失败，请检查:")
        print("  1. VPN 是否已连接")
        print("  2. 是否能手动 SSH 连接: ssh " + REMOTE_USER + "@" + REMOTE_HOST)
        print("  3. 检查 ~/.ssh/config 配置")
        print("  4. 或手动指定正确的密钥路径在脚本顶部")
        sys.exit(1)
    
    # 获取子文件夹
    print("\n[1/4] 扫描子文件夹...")
    try:
        subfolders = get_subfolders(SOURCE_DIR)
    except Exception as e:
        print(f"✗ 错误: {e}")
        sys.exit(1)
    
    # 分割
    print(f"\n[2/4] 分割子文件夹 (每部分约 {math.ceil(len(subfolders)/NUM_PARTS)} 个)...")
    parts = split_into_parts(subfolders, NUM_PARTS)
    
    for i, part in enumerate(parts, 1):
        print(f"  Part {i}: {len(part)} 个子文件夹")
    
    # 压缩与传输
    print(f"\n[3/4] 开始压缩与传输...")
    
    for part_idx, part_folders in enumerate(parts, 1):
        print(f"\n{'='*70}")
        print(f"处理 Part {part_idx}/{len(parts)}")
        print(f"{'='*70}")
        
        # 压缩包路径
        archive_name = f"{ARCHIVE_PREFIX}_part{part_idx}.tar.gz"
        archive_path = os.path.join(ARCHIVE_DIR, archive_name)
        
        # 检查本地是否已有压缩包
        if os.path.exists(archive_path):
            local_size = os.path.getsize(archive_path)
            size_gb = local_size / (1024**3)
            print(f"✓ 发现已有压缩包: {archive_name} ({size_gb:.2f} GB)")
            print(f"  跳过压缩，直接传输...")
        else:
            # 创建压缩包
            print(f"→ 创建压缩包: {archive_name}")
            success, local_size = create_tarball(SOURCE_DIR, part_folders, archive_path)
            
            if not success:
                print(f"✗ Part {part_idx} 压缩失败，中止脚本")
                sys.exit(1)
        
        # 传输
        print(f"→ 开始传输: {archive_name}")
        transfer_success = transfer_with_rsync(archive_path, REMOTE_DIR, local_size)
        
        if transfer_success:
            print(f"✓ Part {part_idx} 传输成功")
            
            # 删除本地压缩包节省空间
            print(f"→ 删除本地压缩包: {archive_name}")
            try:
                os.remove(archive_path)
                print(f"✓ 已删除本地文件")
            except Exception as e:
                print(f"警告: 删除失败 - {e}")
        else:
            print(f"✗ Part {part_idx} 传输失败")
            print(f"提示: 重新运行脚本将自动续传此 part")
            sys.exit(1)
    
    # 完成
    print(f"\n{'='*70}")
    print(f"[4/4] 传输完成！")
    print(f"{'='*70}")
    print(f"✓ 所有 {len(parts)} 个 parts 已成功传输")
    print(f"→ 服务器端解压命令:")
    print(f"   cd {REMOTE_DIR}")
    print(f"   for f in {ARCHIVE_PREFIX}_part*.tar.gz; do tar -xzf \"$f\"; done")
    print(f"   # 验证后可删除压缩包: rm {ARCHIVE_PREFIX}_part*.tar.gz")
    print("=" * 70)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n✗ 用户中断，脚本退出")
        print("提示: 重新运行脚本将自动续传")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ 未预期错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
