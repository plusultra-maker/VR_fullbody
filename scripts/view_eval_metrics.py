#!/usr/bin/env python3
"""
快速查看训练过程中的评估指标脚本

用法:
    python scripts/view_eval_metrics.py --log-dir work_dirs/bedlam_dual_view_debug/20251024_020706
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict
import numpy as np


def parse_json_log(log_file):
    """解析mmpose的json日志文件"""
    metrics = defaultdict(list)
    
    with open(log_file, 'r') as f:
        for line in f:
            try:
                data = json.loads(line.strip())
                if data:
                    # 提取所有指标
                    for key, value in data.items():
                        if isinstance(value, (int, float)):
                            metrics[key].append((data.get('epoch', -1), value))
            except json.JSONDecodeError:
                continue
    
    return metrics


def print_metrics_summary(metrics):
    """打印指标汇总"""
    
    print("\n" + "="*80)
    print("📊 EVALUATION METRICS SUMMARY".center(80))
    print("="*80 + "\n")
    
    # 分类指标
    categories = {
        '3D关节误差': ['mpjpe', 'pa-mpjpe'],
        'SMPLX参数误差': [k for k in metrics.keys() if k.startswith('mse_') or k.startswith('mae_')],
        '训练损失': [k for k in metrics.keys() if 'loss' in k and not k.startswith('val/')],
        '验证损失': [k for k in metrics.keys() if k.startswith('val/')],
    }
    
    for category, keys in categories.items():
        keys = [k for k in keys if k in metrics]
        if not keys:
            continue
        
        print(f"\n{category}:")
        print("-" * 80)
        
        for key in keys:
            values = metrics[key]
            if values:
                epochs, vals = zip(*values)
                vals = np.array(vals)
                
                print(f"  {key:40s} | 最小: {vals.min():10.6f} | 最大: {vals.max():10.6f} | 最终: {vals[-1]:10.6f}")


def plot_metrics(metrics, output_file=None):
    """绘制指标趋势图"""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("❌ 需要安装 matplotlib: pip install matplotlib")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Training Metrics Overview', fontsize=16)
    
    # 1. MPJPE
    ax = axes[0, 0]
    if 'mpjpe' in metrics:
        epochs, vals = zip(*metrics['mpjpe'])
        ax.plot(epochs, vals, 'b-o', label='MPJPE')
        ax.set_ylabel('MPJPE (mm)')
        ax.set_title('3D Joint Position Error')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    # 2. PA-MPJPE
    ax = axes[0, 1]
    if 'pa-mpjpe' in metrics:
        epochs, vals = zip(*metrics['pa-mpjpe'])
        ax.plot(epochs, vals, 'g-o', label='PA-MPJPE')
        ax.set_ylabel('PA-MPJPE (mm)')
        ax.set_title('Procrustes-Aligned MPJPE')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    # 3. 损失曲线
    ax = axes[1, 0]
    loss_keys = [k for k in metrics.keys() if 'loss' in k and not k.startswith('val/')]
    for key in loss_keys[:3]:  # 只画前3个
        epochs, vals = zip(*metrics[key])
        ax.plot(epochs, vals, label=key, marker='o', markersize=3)
    ax.set_ylabel('Loss')
    ax.set_title('Training Losses')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    # 4. SMPLX参数误差
    ax = axes[1, 1]
    param_keys = [k for k in metrics.keys() if k.startswith('mse_')]
    for key in param_keys:
        epochs, vals = zip(*metrics[key])
        ax.plot(epochs, vals, label=key.replace('mse_', ''), marker='o', markersize=3)
    ax.set_ylabel('MSE')
    ax.set_title('SMPLX Parameter Error')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if output_file:
        plt.savefig(output_file, dpi=150)
        print(f"✅ 图表已保存到: {output_file}")
    else:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description='查看训练指标')
    parser.add_argument('--log-dir', type=str, required=True, help='工作目录路径')
    parser.add_argument('--plot', action='store_true', help='绘制图表')
    parser.add_argument('--output', type=str, help='图表输出文件')
    args = parser.parse_args()
    
    log_dir = Path(args.log_dir)
    log_file = list(log_dir.glob('*.log.json'))
    
    if not log_file:
        print(f"❌ 找不到json日志文件在: {log_dir}")
        return
    
    log_file = log_file[0]
    print(f"📂 加载日志文件: {log_file}")
    
    metrics = parse_json_log(log_file)
    
    if not metrics:
        print("❌ 没有找到任何指标")
        return
    
    print_metrics_summary(metrics)
    
    if args.plot:
        output_file = args.output or str(log_dir / 'metrics.png')
        plot_metrics(metrics, output_file)


if __name__ == '__main__':
    main()
