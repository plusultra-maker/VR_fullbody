#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
大文件夹传输脚本 - Windows to Linux via SCP (Pure Python)
用途: 将本地大型文件夹分割压缩后传输至远程服务器
特性: 断点续传、自动重试、进度显示、验证完整性
依赖: paramiko, scp (纯 Python 实现，无需 Git Bash)
"""

import os
import sys
import tarfile
import time
import math
from pathlib import Path
from typing import List, Tuple

try:
    import paramiko
    from scp import SCPClient
except ImportError:
    print("✗ 缺少依赖库，请先安装:")
    print("  pip install paramiko scp")
    sys.exit(1)

# ==================== 配置参数 ====================
# 本地路径 (Windows)
SOURCE_DIR = r"C:\Users\98391\Desktop\Boyang\my_bedlam_render\image\png"
ARCHIVE_DIR = r"C:\Users\98391\Desktop\Boyang\archives"

# SSH 连接配置
REMOTE_HOST = "10.21.40.1"  # 直接用 IP
REMOTE_PORT = 22
REMOTE_USER = "boyang_intern"
SSH_KEY_PATH = r"C:\Users\98391\.ssh\id_rsa_boyang"
REMOTE_DIR = "/home/boyang_intern/images/highbmi_image_3rd"

# 分割与重试参数
NUM_PARTS = 5  # 分割成几个部分 (可调整: 2-10)
MAX_RETRIES = 5  # 最大重试次数
RETRY_DELAY = 10  # 重试间隔 (秒)
SIZE_TOLERANCE_MB = 1  # 文件大小验证容差 (MB)

# 调试模式 (设为 True 显示详细输出)
DEBUG_MODE = False  # 改为 False 减少输出

# 压缩包命名前缀
ARCHIVE_PREFIX = "highbmi_image_3rd"

# 全局 SSH 客户端
ssh_client = None

# ==================== 工具函数 ====================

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


def create_ssh_client() -> paramiko.SSHClient:
    """
    创建并连接 SSH 客户端
    """
    print("\n[预检] 建立 SSH 连接...")
    
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
        # 尝试使用密钥连接
        if os.path.exists(SSH_KEY_PATH):
            print(f"✓ 使用密钥: {SSH_KEY_PATH}")
            client.connect(
                hostname=REMOTE_HOST,
                port=REMOTE_PORT,
                username=REMOTE_USER,
                key_filename=SSH_KEY_PATH,
                timeout=60,
                banner_timeout=60,
                auth_timeout=60,
                # 添加心跳保活
                look_for_keys=False,
                allow_agent=False
            )
            
            # 设置传输层心跳
            transport = client.get_transport()
            transport.set_keepalive(30)  # 每 30 秒发送心跳
            
        else:
            print(f"✗ 密钥文件不存在: {SSH_KEY_PATH}")
            return None
        
        # 测试连接
        stdin, stdout, stderr = client.exec_command("echo SSH_CONNECTION_OK")
        output = stdout.read().decode().strip()
        
        if output == "SSH_CONNECTION_OK":
            print(f"✓ SSH 连接成功: {REMOTE_USER}@{REMOTE_HOST}\n")
            return client
        else:
            print("✗ SSH 连接测试失败")
            client.close()
            return None
    
    except Exception as e:
        print(f"✗ SSH 连接失败: {e}")
        return None


def get_remote_file_size(client: paramiko.SSHClient, remote_path: str) -> int:
    """
    通过 SSH 获取远程文件大小 (bytes)
    """
    try:
        stdin, stdout, stderr = client.exec_command(f"stat -c %s '{remote_path}' 2>/dev/null || echo 0")
        size_str = stdout.read().decode().strip()
        return int(size_str) if size_str.isdigit() else 0
    except Exception as e:
        if DEBUG_MODE:
            print(f"    警告: 无法获取远程文件大小 - {e}")
        return 0


def progress_callback(filename, size, sent):
    """
    SCP 传输进度回调 (带速度显示)
    """
    if size > 0:
        percent = (sent / size) * 100
        gb_sent = sent / (1024**3)
        gb_total = size / (1024**3)
        
        # 计算速度
        if not hasattr(progress_callback, 'last_time'):
            progress_callback.last_time = time.time()
            progress_callback.last_sent = 0
        
        current_time = time.time()
        time_diff = current_time - progress_callback.last_time
        
        # 每秒更新一次
        if time_diff >= 1.0:
            bytes_diff = sent - progress_callback.last_sent
            speed_mbps = (bytes_diff / (1024**2)) / time_diff
            
            # 估算剩余时间
            if speed_mbps > 0:
                remaining_bytes = size - sent
                eta_seconds = remaining_bytes / (speed_mbps * 1024**2)
                eta_minutes = eta_seconds / 60
                eta_str = f"ETA: {int(eta_minutes)}m{int(eta_seconds % 60)}s" if eta_minutes < 60 else f"ETA: {eta_minutes/60:.1f}h"
            else:
                eta_str = "ETA: --"
            
            print(f"    进度: {percent:.1f}% ({gb_sent:.2f}/{gb_total:.2f} GB) | 速度: {speed_mbps:.2f} MB/s | {eta_str}    ", end='\r')
            
            progress_callback.last_time = current_time
            progress_callback.last_sent = sent


def transfer_with_scp(client: paramiko.SSHClient, local_path: str, remote_path: str, local_size: int) -> bool:
    """
    使用 SCP 传输文件 (带重试和进度显示)
    
    Args:
        client: SSH 客户端
        local_path: 本地文件路径
        remote_path: 远程目标目录路径
        local_size: 本地文件大小 (用于验证)
    
    Returns:
        传输是否成功
    """
    filename = os.path.basename(local_path)
    remote_file_path = f"{remote_path}/{filename}"
    
    for attempt in range(1, MAX_RETRIES + 1):
        print(f"  → 传输尝试 {attempt}/{MAX_RETRIES}...")
        
        try:
            # 检查是否需要续传
            print(f"    检查远程文件状态...")
            remote_size = get_remote_file_size(client, remote_file_path)
            
            if remote_size > 0:
                size_diff_mb = abs(local_size - remote_size) / (1024**2)
                if size_diff_mb <= SIZE_TOLERANCE_MB:
                    print(f"  ✓ 文件已存在且完整 ({remote_size} bytes)，跳过传输")
                    return True
                else:
                    print(f"    远程文件不完整: {remote_size}/{local_size} bytes (差异 {size_diff_mb:.2f} MB)")
                    print(f"    删除远程不完整文件...")
                    # 删除远程不完整文件
                    client.exec_command(f"rm -f '{remote_file_path}'")
                    time.sleep(1)
            else:
                print(f"    远程文件不存在，开始传输...")
            
            # 使用 SCP 传输
            print(f"    正在传输: {filename} ({local_size / (1024**3):.2f} GB)")
            print(f"    传输目标: {remote_path}")
            print(f"    传输开始时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
            print()
            
            # 重置进度回调的状态
            if hasattr(progress_callback, 'last_time'):
                delattr(progress_callback, 'last_time')
            if hasattr(progress_callback, 'last_sent'):
                delattr(progress_callback, 'last_sent')
            
            start_time = time.time()
            
            with SCPClient(client.get_transport(), progress=progress_callback, socket_timeout=600) as scp:
                scp.put(local_path, remote_path)
            
            elapsed_time = time.time() - start_time
            avg_speed = local_size / (1024**2) / elapsed_time if elapsed_time > 0 else 0
            
            print(f"\n  ✓ SCP 传输完成 (耗时: {elapsed_time/60:.1f} 分钟, 平均速度: {avg_speed:.2f} MB/s)")
            
            # 验证文件大小
            print(f"  → 验证远程文件完整性...")
            time.sleep(1)  # 等待文件写入完成
            remote_size = get_remote_file_size(client, remote_file_path)
            
            if remote_size == 0:
                print(f"    警告: 无法获取远程文件大小")
                if attempt < MAX_RETRIES:
                    print(f"    等待 {RETRY_DELAY} 秒后重试...")
                    time.sleep(RETRY_DELAY)
                    continue
                else:
                    return False
            
            size_diff_mb = abs(local_size - remote_size) / (1024**2)
            
            if size_diff_mb <= SIZE_TOLERANCE_MB:
                print(f"  ✓ 验证通过: 本地 {local_size} bytes, 远程 {remote_size} bytes (差异 {size_diff_mb:.2f} MB)")
                return True
            else:
                print(f"  ✗ 验证失败: 大小不匹配 (差异 {size_diff_mb:.2f} MB)")
                if attempt < MAX_RETRIES:
                    print(f"    等待 {RETRY_DELAY} 秒后重试...")
                    time.sleep(RETRY_DELAY)
                else:
                    return False
        
        except Exception as e:
            print(f"\n  ✗ 传输异常: {e}")
            
            # 检查是否是连接问题
            if "timed out" in str(e).lower() or "connection" in str(e).lower():
                print(f"    检测到连接问题，尝试重新建立 SSH 连接...")
                try:
                    client.close()
                    time.sleep(5)
                    # 重新连接
                    client.connect(
                        hostname=REMOTE_HOST,
                        port=REMOTE_PORT,
                        username=REMOTE_USER,
                        key_filename=SSH_KEY_PATH,
                        timeout=60,
                        banner_timeout=60,
                        auth_timeout=60,
                        look_for_keys=False,
                        allow_agent=False
                    )
                    transport = client.get_transport()
                    transport.set_keepalive(30)
                    print(f"    ✓ SSH 重新连接成功")
                except Exception as reconnect_error:
                    print(f"    ✗ 重新连接失败: {reconnect_error}")
            
            if attempt < MAX_RETRIES:
                print(f"    等待 {RETRY_DELAY} 秒后重试...")
                time.sleep(RETRY_DELAY)
            else:
                return False
    
    return False


def main():
    """
    主流程
    """
    global ssh_client
    
    print("=" * 70)
    print("大文件夹传输脚本启动 (Pure Python + SCP)")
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
    
    # 建立 SSH 连接
    ssh_client = create_ssh_client()
    if not ssh_client:
        print("\n提示: SSH 连接失败，请检查:")
        print("  1. VPN 是否已连接")
        print("  2. SSH 密钥路径是否正确: " + SSH_KEY_PATH)
        print("  3. 远程主机地址: " + REMOTE_HOST)
        sys.exit(1)
    
    try:
        # 确保远程目录存在
        print(f"→ 确保远程目录存在: {REMOTE_DIR}")
        ssh_client.exec_command(f"mkdir -p '{REMOTE_DIR}'")
        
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
            transfer_success = transfer_with_scp(ssh_client, archive_path, REMOTE_DIR, local_size)
            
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
    
    finally:
        # 关闭 SSH 连接
        if ssh_client:
            ssh_client.close()
            print("\n✓ SSH 连接已关闭")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n✗ 用户中断，脚本退出")
        print("提示: 重新运行脚本将自动续传")
        if ssh_client:
            ssh_client.close()
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ 未预期错误: {e}")
        import traceback
        traceback.print_exc()
        if ssh_client:
            ssh_client.close()
        sys.exit(1)
