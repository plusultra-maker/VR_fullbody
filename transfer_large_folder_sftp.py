#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
大文件夹传输脚本 - Windows to Linux via SFTP (Pure Python)
用途: 将本地大型文件夹分割压缩后传输至远程服务器
特性: 真正的断点续传、自动重试、进度显示、验证完整性
依赖: paramiko (纯 Python 实现，无需 Git Bash)
优势: SFTP 支持断点续传，传输中断后可从断点继续，不用重新开始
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
except ImportError:
    print("✗ 缺少依赖库，请先安装:")
    print("  pip install paramiko")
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
MAX_RETRIES = 10  # 最大重试次数（增加到10次，因为支持断点续传）
RETRY_DELAY = 10  # 重试间隔 (秒)
SIZE_TOLERANCE_MB = 1  # 文件大小验证容差 (MB)

# 自动重启参数
AUTO_RESTART = True  # 传输中断后自动重启
MAX_AUTO_RESTARTS = 50  # 最大自动重启次数（防止无限循环）
RESTART_DELAY = 15  # 重启前等待时间 (秒)

# SFTP 传输参数
CHUNK_SIZE = 262144  # 每次读写的块大小 (256KB，优化提速，之前是 32KB)
PROGRESS_UPDATE_INTERVAL = 2.0  # 进度更新间隔 (秒，减少计算开销)

# 调试模式
DEBUG_MODE = False

# 压缩包命名前缀
ARCHIVE_PREFIX = "highbmi_image_3rd"

# 全局 SSH 客户端
ssh_client = None
sftp_client = None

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
    """
    print(f"  → 开始压缩 {len(subfolders)} 个子文件夹...")
    
    try:
        with tarfile.open(output_path, "w:gz") as tar:
            for idx, subfolder in enumerate(subfolders, 1):
                subfolder_path = os.path.join(source_dir, subfolder)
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


def create_ssh_client() -> Tuple[paramiko.SSHClient, paramiko.SFTPClient]:
    """
    创建并连接 SSH 和 SFTP 客户端
    """
    print("\n[预检] 建立 SSH 连接...")
    
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    
    try:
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
                look_for_keys=False,
                allow_agent=False
            )
            
            # 设置传输层心跳
            transport = client.get_transport()
            transport.set_keepalive(30)  # 每 30 秒发送心跳
            
        else:
            print(f"✗ 密钥文件不存在: {SSH_KEY_PATH}")
            return None, None
        
        # 测试连接
        stdin, stdout, stderr = client.exec_command("echo SSH_CONNECTION_OK")
        output = stdout.read().decode().strip()
        
        if output == "SSH_CONNECTION_OK":
            print(f"✓ SSH 连接成功: {REMOTE_USER}@{REMOTE_HOST}")
            
            # 创建 SFTP 客户端
            sftp = client.open_sftp()
            print(f"✓ SFTP 连接建立\n")
            return client, sftp
        else:
            print("✗ SSH 连接测试失败")
            client.close()
            return None, None
    
    except Exception as e:
        print(f"✗ SSH 连接失败: {e}")
        return None, None


def get_remote_file_size(sftp: paramiko.SFTPClient, remote_path: str) -> int:
    """
    通过 SFTP 获取远程文件大小 (bytes)
    """
    try:
        stat = sftp.stat(remote_path)
        return stat.st_size
    except FileNotFoundError:
        return 0
    except Exception as e:
        if DEBUG_MODE:
            print(f"    警告: 无法获取远程文件大小 - {e}")
        return 0


def transfer_with_sftp_resume(sftp: paramiko.SFTPClient, local_path: str, remote_path: str, local_size: int) -> bool:
    """
    使用 SFTP 传输文件 (支持断点续传)
    
    Args:
        sftp: SFTP 客户端
        local_path: 本地文件路径
        remote_path: 远程文件路径
        local_size: 本地文件大小
    
    Returns:
        传输是否成功
    """
    try:
        # 检查远程文件是否存在
        remote_size = get_remote_file_size(sftp, remote_path)
        
        if remote_size > 0:
            size_diff_mb = abs(local_size - remote_size) / (1024**2)
            if size_diff_mb <= SIZE_TOLERANCE_MB:
                print(f"  ✓ 文件已存在且完整 ({remote_size} bytes)，跳过传输")
                return True
            elif remote_size < local_size:
                print(f"    检测到未完成的传输: {remote_size}/{local_size} bytes ({remote_size*100/local_size:.1f}%)")
                print(f"    将从 {remote_size/(1024**3):.2f} GB 处继续传输...")
                start_pos = remote_size
            else:
                print(f"    远程文件大小异常 ({remote_size} > {local_size})，删除重传...")
                sftp.remove(remote_path)
                start_pos = 0
        else:
            print(f"    远程文件不存在，开始全新传输...")
            start_pos = 0
        
        # 打开本地文件
        with open(local_path, 'rb') as local_file:
            # 如果是续传，跳到断点位置
            if start_pos > 0:
                local_file.seek(start_pos)
            
            # 打开远程文件（追加模式如果是续传，否则写入模式）
            if start_pos > 0:
                remote_file = sftp.file(remote_path, 'ab')
            else:
                remote_file = sftp.file(remote_path, 'wb')
            
            try:
                # 传输数据
                bytes_sent = start_pos
                last_update_time = time.time()
                last_update_bytes = bytes_sent
                start_time = time.time()
                
                print(f"    传输开始时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
                print()
                
                while True:
                    chunk = local_file.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    
                    remote_file.write(chunk)
                    bytes_sent += len(chunk)
                    
                    # 更新进度
                    current_time = time.time()
                    if current_time - last_update_time >= PROGRESS_UPDATE_INTERVAL:
                        elapsed = current_time - last_update_time
                        bytes_diff = bytes_sent - last_update_bytes
                        speed_mbps = (bytes_diff / (1024**2)) / elapsed if elapsed > 0 else 0
                        
                        percent = (bytes_sent / local_size) * 100
                        gb_sent = bytes_sent / (1024**3)
                        gb_total = local_size / (1024**3)
                        
                        # 估算剩余时间
                        if speed_mbps > 0:
                            remaining_bytes = local_size - bytes_sent
                            eta_seconds = remaining_bytes / (speed_mbps * 1024**2)
                            eta_minutes = eta_seconds / 60
                            if eta_minutes < 60:
                                eta_str = f"ETA: {int(eta_minutes)}m{int(eta_seconds % 60)}s"
                            else:
                                eta_str = f"ETA: {eta_minutes/60:.1f}h"
                        else:
                            eta_str = "ETA: 计算中..."
                        
                        print(f"    进度: {percent:.1f}% ({gb_sent:.2f}/{gb_total:.2f} GB) | 速度: {speed_mbps:.2f} MB/s | {eta_str}    ", end='\r')
                        
                        last_update_time = current_time
                        last_update_bytes = bytes_sent
                
                remote_file.flush()
                
                # 传输完成统计
                total_elapsed = time.time() - start_time
                avg_speed = (bytes_sent - start_pos) / (1024**2) / total_elapsed if total_elapsed > 0 else 0
                
                print(f"\n  ✓ SFTP 传输完成 (耗时: {total_elapsed/60:.1f} 分钟, 平均速度: {avg_speed:.2f} MB/s)")
                
            finally:
                remote_file.close()
        
        return True
    
    except Exception as e:
        print(f"\n  ✗ 传输异常: {e}")
        if DEBUG_MODE:
            import traceback
            traceback.print_exc()
        return False


def transfer_file_with_retry(ssh: paramiko.SSHClient, sftp: paramiko.SFTPClient, 
                              local_path: str, remote_dir: str, local_size: int) -> bool:
    """
    带重试和自动重连的文件传输
    """
    filename = os.path.basename(local_path)
    remote_path = f"{remote_dir}/{filename}"
    
    for attempt in range(1, MAX_RETRIES + 1):
        print(f"  → 传输尝试 {attempt}/{MAX_RETRIES}...")
        print(f"    本地文件: {local_path} ({local_size/(1024**3):.2f} GB)")
        print(f"    远程路径: {remote_path}")
        
        try:
            # 尝试传输
            success = transfer_with_sftp_resume(sftp, local_path, remote_path, local_size)
            
            if success:
                # 验证文件大小
                print(f"  → 验证远程文件完整性...")
                time.sleep(2)  # 等待文件系统刷新
                remote_size = get_remote_file_size(sftp, remote_path)
                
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
                        continue
                    else:
                        return False
            else:
                if attempt < MAX_RETRIES:
                    print(f"    等待 {RETRY_DELAY} 秒后重试...")
                    time.sleep(RETRY_DELAY)
                else:
                    return False
        
        except Exception as e:
            print(f"\n  ✗ 传输过程异常: {e}")
            
            # 检查是否需要重新连接
            if "socket" in str(e).lower() or "connection" in str(e).lower() or "transport" in str(e).lower() or "eof" in str(e).lower():
                print(f"    检测到连接问题，尝试重新建立连接...")
                try:
                    # 关闭旧连接
                    try:
                        sftp.close()
                    except:
                        pass
                    try:
                        ssh.close()
                    except:
                        pass
                    
                    time.sleep(5)
                    
                    # 重新连接
                    print(f"    正在重新连接到 {REMOTE_HOST}...")
                    new_ssh, new_sftp = create_ssh_client()
                    
                    if new_ssh and new_sftp:
                        print(f"    ✓ 重新连接成功，将继续传输...")
                        # 更新全局变量
                        globals()['ssh_client'] = new_ssh
                        globals()['sftp_client'] = new_sftp
                        # 更新本地变量以便继续使用
                        ssh = new_ssh
                        sftp = new_sftp
                    else:
                        print(f"    ✗ 重新连接失败")
                        if attempt < MAX_RETRIES:
                            time.sleep(RETRY_DELAY)
                            continue
                        else:
                            return False
                
                except Exception as reconnect_error:
                    print(f"    ✗ 重新连接异常: {reconnect_error}")
                    if attempt < MAX_RETRIES:
                        time.sleep(RETRY_DELAY)
                        continue
                    else:
                        return False
            else:
                if attempt < MAX_RETRIES:
                    print(f"    等待 {RETRY_DELAY} 秒后重试...")
                    time.sleep(RETRY_DELAY)
                else:
                    return False
    
    return False


def run_transfer_task():
    """
    执行传输任务（供自动重启调用）
    """
    global ssh_client, sftp_client
    
    # 建立 SSH 和 SFTP 连接
    ssh_client, sftp_client = create_ssh_client()
    if not ssh_client or not sftp_client:
        print("\n提示: SSH/SFTP 连接失败，请检查:")
        print("  1. VPN 是否已连接")
        print("  2. SSH 密钥路径是否正确: " + SSH_KEY_PATH)
        print("  3. 远程主机地址: " + REMOTE_HOST)
        return False
    
    try:
        # 确保远程目录存在
        print(f"→ 确保远程目录存在: {REMOTE_DIR}")
        try:
            sftp_client.stat(REMOTE_DIR)
        except FileNotFoundError:
            sftp_client.mkdir(REMOTE_DIR)
        
        # 获取子文件夹
        print("\n[1/4] 扫描子文件夹...")
        try:
            subfolders = get_subfolders(SOURCE_DIR)
        except Exception as e:
            print(f"✗ 错误: {e}")
            return False
        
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
                    return False
            
            # 传输
            print(f"→ 开始传输: {archive_name}")
            transfer_success = transfer_file_with_retry(ssh_client, sftp_client, archive_path, REMOTE_DIR, local_size)
            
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
                return False
        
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
        return True
    
    finally:
        # 关闭连接
        if sftp_client:
            try:
                sftp_client.close()
            except:
                pass
        if ssh_client:
            try:
                ssh_client.close()
            except:
                pass


def main():
    """
    主流程（带自动重启）
    """
    print("=" * 70)
    print("大文件夹传输脚本启动 (Pure Python + SFTP 断点续传)")
    print("=" * 70)
    print(f"源目录: {SOURCE_DIR}")
    print(f"目标: {REMOTE_USER}@{REMOTE_HOST}:{REMOTE_DIR}")
    print(f"分割数: {NUM_PARTS} parts")
    print(f"特性: 支持断点续传，传输中断后自动从断点继续")
    if AUTO_RESTART:
        print(f"自动重启: 已启用 (最多 {MAX_AUTO_RESTARTS} 次)")
    print("=" * 70)
    
    # 检查环境
    if not os.path.exists(SOURCE_DIR):
        print(f"✗ 错误: 源目录不存在 - {SOURCE_DIR}")
        sys.exit(1)
    
    # 创建归档目录
    os.makedirs(ARCHIVE_DIR, exist_ok=True)
    print(f"✓ 归档目录: {ARCHIVE_DIR}")
    
    # 自动重启循环
    restart_count = 0
    
    while True:
        try:
            if restart_count > 0:
                print(f"\n{'='*70}")
                print(f"🔄 自动重启传输任务 (第 {restart_count} 次)")
                print(f"{'='*70}\n")
            
            # 执行传输任务
            success = run_transfer_task()
            
            if success:
                # 传输成功，退出循环
                print("\n✓ 所有任务完成，脚本正常退出")
                break
            else:
                # 传输失败
                if AUTO_RESTART and restart_count < MAX_AUTO_RESTARTS:
                    restart_count += 1
                    print(f"\n⚠ 传输任务失败，将在 {RESTART_DELAY} 秒后自动重启...")
                    print(f"   重启次数: {restart_count}/{MAX_AUTO_RESTARTS}")
                    print(f"   由于支持断点续传，重启后将从断点继续")
                    time.sleep(RESTART_DELAY)
                else:
                    if restart_count >= MAX_AUTO_RESTARTS:
                        print(f"\n✗ 已达到最大自动重启次数 ({MAX_AUTO_RESTARTS})，脚本退出")
                    else:
                        print(f"\n✗ 传输失败，脚本退出")
                    print(f"提示: 手动重新运行脚本将自动从断点继续传输")
                    sys.exit(1)
        
        except KeyboardInterrupt:
            print("\n\n✗ 用户中断，脚本退出")
            print("提示: 重新运行脚本将自动从断点继续传输")
            sys.exit(1)
        
        except Exception as e:
            print(f"\n✗ 未预期错误: {e}")
            import traceback
            traceback.print_exc()
            
            if AUTO_RESTART and restart_count < MAX_AUTO_RESTARTS:
                restart_count += 1
                print(f"\n⚠ 检测到异常，将在 {RESTART_DELAY} 秒后自动重启...")
                print(f"   重启次数: {restart_count}/{MAX_AUTO_RESTARTS}")
                time.sleep(RESTART_DELAY)
            else:
                if restart_count >= MAX_AUTO_RESTARTS:
                    print(f"\n✗ 已达到最大自动重启次数 ({MAX_AUTO_RESTARTS})，脚本退出")
                sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n✗ 用户按 Ctrl+C 中断，脚本退出")
        print("提示: 重新运行脚本将自动从断点继续传输")
        sys.exit(1)
    except Exception as e:
        print(f"\n✗ 主程序异常: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
