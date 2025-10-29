#!/usr/bin/env python3
"""
为已有的BEDLAM dual-view PKL文件添加bbox信息

功能：
1. 读取现有的PKL文件（train.pkl, val.pkl, test.pkl）
2. 使用MMDetection为每条数据的3rd view图片检测bbox
3. 应用SMPLer-X风格的bbox处理
4. 将bbox_3rd和bbox_3rd_raw字段添加到每条数据中
5. 支持checkpoint恢复，避免重复处理

用法：
python add_bbox_to_existing_pkl.py \
    --input_pkl data/bedlam_dual/annotations/train.pkl \
    --output_pkl data/bedlam_dual/annotations/train_with_bbox.pkl \
    --img_root data/bedlam_dual \
    --gpu_id 0
"""

import os
import sys
import pickle
import numpy as np
import torch
import cv2
from tqdm import tqdm
import argparse
from pathlib import Path

# 添加mmpose路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../..'))

try:
    from mmdet.apis import init_detector, inference_detector
    import mmdet
except ImportError:
    print("错误: 需要安装mmdetection")
    print("请运行: mim install mmdet")
    sys.exit(1)


def sanitize_bbox(bbox, img_width, img_height):
    """清理bbox，确保在图像范围内"""
    x, y, w, h = bbox
    x = max(0, min(x, img_width - 1))
    y = max(0, min(y, img_height - 1))
    w = max(1, min(w, img_width - x))
    h = max(1, min(h, img_height - y))
    return [x, y, w, h]


def process_bbox(bbox, img_width, img_height, aspect_ratio=0.75, scale=1.25):
    """
    处理bbox，应用SMPLer-X的处理流程：
    1. Sanitize：确保在图像范围内
    2. 调整长宽比到指定比例（默认0.75，即3:4）
    3. 扩展bbox（默认1.25倍）
    
    Args:
        bbox: [x, y, w, h] 格式的bbox
        img_width: 图像宽度
        img_height: 图像高度
        aspect_ratio: 目标宽高比 (w/h)
        scale: 扩展倍数
    
    Returns:
        processed_bbox: [x, y, w, h] 处理后的bbox
    """
    x, y, w, h = bbox
    
    # Step 1: Sanitize
    x, y, w, h = sanitize_bbox([x, y, w, h], img_width, img_height)
    
    # Step 2: 调整长宽比
    current_ratio = w / h if h > 0 else 1.0
    
    if current_ratio > aspect_ratio:
        # bbox太宽，增加高度
        new_h = w / aspect_ratio
        diff = new_h - h
        y = y - diff / 2
        h = new_h
    else:
        # bbox太高，增加宽度
        new_w = h * aspect_ratio
        diff = new_w - w
        x = x - diff / 2
        w = new_w
    
    # Step 3: 扩展bbox
    center_x = x + w / 2
    center_y = y + h / 2
    w = w * scale
    h = h * scale
    x = center_x - w / 2
    y = center_y - h / 2
    
    # 再次sanitize
    x, y, w, h = sanitize_bbox([x, y, w, h], img_width, img_height)
    
    return [x, y, w, h]


def detect_person_bbox(detector, img_path, conf_thr=0.5, device='cuda:0'):
    """
    使用MMDetection检测人物bbox
    
    Args:
        detector: MMDetection模型
        img_path: 图像路径
        conf_thr: 置信度阈值
        device: 设备
    
    Returns:
        tuple: (bbox, reason) 
            - bbox: [x1, y1, x2, y2, score] 格式，如果检测失败返回None
            - reason: 失败原因 ('success', 'no_detection', 'low_confidence', 'img_read_error', 'inference_error')
    """
    try:
        # 读取图像
        img = cv2.imread(img_path)
        if img is None:
            return None, 'img_read_error'
        
        img_height, img_width = img.shape[:2]
        
        # 推理
        result = inference_detector(detector, img)
        
        # MMDet 3.x 返回DetDataSample对象
        if hasattr(result, 'pred_instances'):
            pred_instances = result.pred_instances
            bboxes = pred_instances.bboxes.cpu().numpy()  # (N, 4) XYXY格式
            scores = pred_instances.scores.cpu().numpy()  # (N,)
            labels = pred_instances.labels.cpu().numpy()  # (N,)
        else:
            # 旧版本返回列表
            bboxes = result[0]  # COCO person类别是0
            if len(bboxes) == 0:
                return None, 'no_detection'
            scores = bboxes[:, 4]
            bboxes = bboxes[:, :4]
            labels = np.zeros(len(bboxes), dtype=np.int32)
        
        # 过滤出person类别（label=0）且置信度高于阈值的bbox
        person_mask = (labels == 0) & (scores >= conf_thr)
        
        if not person_mask.any():
            # 检查是否有person但置信度低
            person_low_conf = (labels == 0) & (scores < conf_thr)
            if person_low_conf.any():
                return None, 'low_confidence'
            else:
                return None, 'no_detection'
        
        person_bboxes = bboxes[person_mask]
        person_scores = scores[person_mask]
        
        # 选择置信度最高的bbox
        best_idx = np.argmax(person_scores)
        best_bbox = person_bboxes[best_idx]
        best_score = person_scores[best_idx]
        
        # 返回 [x1, y1, x2, y2, score]
        bbox = [float(best_bbox[0]), float(best_bbox[1]), 
                float(best_bbox[2]), float(best_bbox[3]), 
                float(best_score)]
        return bbox, 'success'
    
    except Exception as e:
        print(f"错误: 处理图像 {img_path} 时出错: {e}")
        return None, 'inference_error'


def xyxy_to_xywh(bbox):
    """将XYXY格式转换为XYWH格式"""
    x1, y1, x2, y2, score = bbox
    return [x1, y1, x2 - x1, y2 - y1]


def add_bbox_to_pkl(input_pkl, output_pkl, img_root, detector, 
                    conf_thr=0.5, bbox_ratio=1.25, 
                    checkpoint_path=None, save_interval=1000):
    """
    为PKL文件中的每条数据添加bbox
    
    Args:
        input_pkl: 输入PKL文件路径
        output_pkl: 输出PKL文件路径
        img_root: 图像根目录
        detector: MMDetection检测器
        conf_thr: 检测置信度阈值
        bbox_ratio: bbox扩展比例
        checkpoint_path: checkpoint保存路径
        save_interval: checkpoint保存间隔
    """
    # 读取输入PKL
    print(f"读取PKL文件: {input_pkl}")
    with open(input_pkl, 'rb') as f:
        data = pickle.load(f)
    
    data_list = data['data_list']
    total = len(data_list)
    print(f"共有 {total} 条数据")
    
    # 尝试加载checkpoint
    start_idx = 0
    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"发现checkpoint: {checkpoint_path}")
        with open(checkpoint_path, 'rb') as f:
            checkpoint = pickle.load(f)
            processed_data_list = checkpoint['data_list']
            start_idx = checkpoint['last_idx'] + 1
            print(f"从第 {start_idx} 条数据继续处理")
            
            # 替换已处理的数据
            data_list[:start_idx] = processed_data_list
    
    # 统计信息
    success_count = 0
    fail_count = 0
    fail_reasons = {
        'no_detection': 0,      # 未检测到person
        'low_confidence': 0,    # 置信度低于阈值
        'img_read_error': 0,    # 图像读取失败
        'inference_error': 0    # 推理异常
    }
    failed_cases = []  # 记录所有失败案例的详细信息
    
    # 处理数据
    pbar = tqdm(range(start_idx, total), desc="添加bbox")
    
    for idx in pbar:
        item = data_list[idx]
        
        # 构建3rd view图像的完整路径
        img_3rd_path = os.path.join(img_root, 'images_3rd', item['3rd_img_path'])
        
        # 检测bbox
        bbox_raw, reason = detect_person_bbox(detector, img_3rd_path, conf_thr)
        
        if bbox_raw is not None:
            # 读取图像尺寸
            img = cv2.imread(img_3rd_path)
            if img is None:
                item['bbox_3rd'] = None
                item['bbox_3rd_raw'] = None
                fail_count += 1
                fail_reasons['img_read_error'] += 1
                continue
            
            img_height, img_width = img.shape[:2]
            
            # 转换为XYWH格式
            bbox_xywh = xyxy_to_xywh(bbox_raw)
            
            # 处理bbox
            bbox_processed = process_bbox(
                bbox_xywh, 
                img_width, 
                img_height, 
                aspect_ratio=0.75, 
                scale=bbox_ratio
            )
            
            # 保存到数据中
            item['bbox_3rd'] = bbox_processed  # [x, y, w, h]
            item['bbox_3rd_raw'] = bbox_raw    # [x1, y1, x2, y2, score]
            item['bbox_detection_failed'] = False
            item['bbox_failure_reason'] = None
            
            success_count += 1
        else:
            # 检测失败，记录原因
            fail_reasons[reason] += 1
            
            # 记录失败案例的详细信息
            failed_cases.append({
                'idx': idx,
                'pov_img_path': item['pov_img_path'],
                '3rd_img_path': item['3rd_img_path'],
                'reason': reason,
                'img_full_path': img_3rd_path
            })
            
            # 在数据中添加失败标记
            item['bbox_detection_failed'] = True
            item['bbox_failure_reason'] = reason
            
            # 检测失败，使用整张图像作为bbox
            img = cv2.imread(img_3rd_path)
            if img is not None:
                img_height, img_width = img.shape[:2]
                item['bbox_3rd'] = [0, 0, img_width, img_height]
                item['bbox_3rd_raw'] = None
            else:
                item['bbox_3rd'] = None
                item['bbox_3rd_raw'] = None
                fail_reasons['img_read_error'] += 1
            
            fail_count += 1
        
        # 更新进度条
        pbar.set_postfix({
            '成功': success_count,
            '失败': fail_count,
            '成功率': f'{success_count/(success_count+fail_count)*100:.1f}%' if (success_count+fail_count) > 0 else '0%'
        })
        
        # 定期保存checkpoint
        if checkpoint_path and (idx + 1) % save_interval == 0:
            checkpoint_data = {
                'data_list': data_list[:idx+1],
                'last_idx': idx,
                'success_count': success_count,
                'fail_count': fail_count
            }
            with open(checkpoint_path, 'wb') as f:
                pickle.dump(checkpoint_data, f)
            print(f"\nCheckpoint已保存: {checkpoint_path} (已处理 {idx+1}/{total})")
    
    # 保存最终结果
    print(f"\n保存结果到: {output_pkl}")
    output_data = {'data_list': data_list}
    with open(output_pkl, 'wb') as f:
        pickle.dump(output_data, f)
    
    # 保存失败案例列表
    if len(failed_cases) > 0:
        failed_cases_path = output_pkl.replace('.pkl', '_failed_cases.txt')
        with open(failed_cases_path, 'w') as f:
            f.write(f"# Bbox检测失败案例列表\n")
            f.write(f"# 总数: {len(failed_cases)}/{total} ({len(failed_cases)/total*100:.2f}%)\n")
            f.write(f"# 生成时间: {output_pkl}\n\n")
            
            # 按原因分组
            for reason_key in ['no_detection', 'low_confidence', 'img_read_error', 'inference_error']:
                cases = [c for c in failed_cases if c['reason'] == reason_key]
                if len(cases) > 0:
                    f.write(f"\n## {reason_key.upper()} ({len(cases)} cases)\n")
                    f.write("-" * 80 + "\n")
                    for case in cases:
                        f.write(f"索引: {case['idx']}\n")
                        f.write(f"  3rd图像: {case['3rd_img_path']}\n")
                        f.write(f"  POV图像: {case['pov_img_path']}\n")
                        f.write(f"  完整路径: {case['img_full_path']}\n\n")
        
        print(f"失败案例列表已保存到: {failed_cases_path}")
    
    print(f"\n完成!")
    print(f"  总数: {total}")
    print(f"  成功: {success_count} ({success_count/total*100:.1f}%)")
    print(f"  失败: {fail_count} ({fail_count/total*100:.1f}%)")
    
    if fail_count > 0:
        print(f"\n失败原因统计:")
        print(f"  - 未检测到person: {fail_reasons['no_detection']} ({fail_reasons['no_detection']/fail_count*100:.1f}%)")
        print(f"  - 置信度过低(<{conf_thr}): {fail_reasons['low_confidence']} ({fail_reasons['low_confidence']/fail_count*100:.1f}%)")
        print(f"  - 图像读取失败: {fail_reasons['img_read_error']} ({fail_reasons['img_read_error']/fail_count*100:.1f}%)")
        print(f"  - 推理异常: {fail_reasons['inference_error']} ({fail_reasons['inference_error']/fail_count*100:.1f}%)")
        print(f"\n💡 提示: 失败案例已标记 'bbox_detection_failed'=True 字段")
        print(f"   训练时可以通过此字段过滤这些样本")
    
    # 删除checkpoint
    if checkpoint_path and os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
        print(f"\nCheckpoint已删除: {checkpoint_path}")


def main():
    parser = argparse.ArgumentParser(description='为已有PKL添加bbox')
    parser.add_argument('--input_pkl', type=str, required=True,
                        help='输入PKL文件路径')
    parser.add_argument('--output_pkl', type=str, required=True,
                        help='输出PKL文件路径')
    parser.add_argument('--img_root', type=str, required=True,
                        help='图像根目录（包含images_3rd文件夹）')
    parser.add_argument('--det_config', type=str, default=None,
                        help='检测器配置文件（默认使用内置配置）')
    parser.add_argument('--det_checkpoint', type=str, default=None,
                        help='检测器权重文件（默认使用内置权重）')
    parser.add_argument('--conf_thr', type=float, default=0.5,
                        help='检测置信度阈值')
    parser.add_argument('--bbox_ratio', type=float, default=1.25,
                        help='bbox扩展比例')
    parser.add_argument('--gpu_id', type=int, default=0,
                        help='使用的GPU ID')
    parser.add_argument('--save_interval', type=int, default=1000,
                        help='Checkpoint保存间隔')
    parser.add_argument('--resume', action='store_true',
                        help='从checkpoint恢复')
    
    args = parser.parse_args()
    
    # 设置设备
    device = f'cuda:{args.gpu_id}' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")
    
    # 初始化检测器
    if args.det_config is None or args.det_checkpoint is None:
        # 使用默认配置
        pretrained_dir = os.path.join(os.path.dirname(__file__), 
                                      '../../pretrained_models/mmdet')
        det_config = os.path.join(pretrained_dir, 'mmdet_faster_rcnn_r50_fpn_coco.py')
        det_checkpoint = os.path.join(pretrained_dir, 
                                      'faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth')
        
        print(f"使用默认检测器配置:")
        print(f"  Config: {det_config}")
        print(f"  Checkpoint: {det_checkpoint}")
    else:
        det_config = args.det_config
        det_checkpoint = args.det_checkpoint
    
    # 检查文件是否存在
    if not os.path.exists(det_config):
        print(f"错误: 检测器配置文件不存在: {det_config}")
        sys.exit(1)
    if not os.path.exists(det_checkpoint):
        print(f"错误: 检测器权重文件不存在: {det_checkpoint}")
        sys.exit(1)
    
    print("初始化检测器...")
    detector = init_detector(det_config, det_checkpoint, device=device)
    print("检测器初始化完成")
    
    # 准备checkpoint路径
    checkpoint_path = None
    if args.resume:
        checkpoint_dir = os.path.join(os.path.dirname(args.output_pkl), 'checkpoints')
        os.makedirs(checkpoint_dir, exist_ok=True)
        checkpoint_filename = os.path.basename(args.output_pkl).replace('.pkl', '_checkpoint.pkl')
        checkpoint_path = os.path.join(checkpoint_dir, checkpoint_filename)
        print(f"Checkpoint路径: {checkpoint_path}")
    
    # 处理PKL文件
    add_bbox_to_pkl(
        input_pkl=args.input_pkl,
        output_pkl=args.output_pkl,
        img_root=args.img_root,
        detector=detector,
        conf_thr=args.conf_thr,
        bbox_ratio=args.bbox_ratio,
        checkpoint_path=checkpoint_path,
        save_interval=args.save_interval
    )


if __name__ == '__main__':
    main()
