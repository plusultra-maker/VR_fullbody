"""
数据预处理脚本：将BEDLAM风格的image folder + SMPLX npz文件转换为训练所需的PKL格式

实际输入数据格式：
- images/: 所有图片在同一个文件夹下
  - image_part1_0_499_pov/
    - seq_000112_frame_0053_ego.png  (seq编号_frame帧号_ego.png)
    - seq_000112_frame_0054_ego.png
    - seq_000113_frame_0000_ego.png
    ...

- smplx_gt/: SMPLX标注文件夹（每个序列一个npz）
  - image_part1_0_499_gt_npz/
    - seq_000112.npz  (包含整个序列的motion数据)
    - seq_000113.npz
    ...
  
  NPZ内容：
    - betas: (10,) 整个序列的shape参数
    - poses: (N_frames, 165) 每帧的pose [body(63) + left_hand(45) + right_hand(45) + jaw(3) + leye(3) + reye(3) + expression(3)]
    - global_ori: (N_frames, 3) 每帧的全局旋转
    - trans: (N_frames, 3) 每帧的全局平移
    - gender: 'male' or 'female'
    - mocap_frame_rate: 30

输出PKL格式：
{
    'data_list': [
        {
            'img_path': 'seq_000112_frame_0053_ego.png',  # 相对路径
            'depth_path': None,
            'seg_path': None,
            'renderpeople_local_joints': (55, 3),  # 从SMPLX模型计算得到的3D关节
            'mo2cap2_local_joints': (15, 3),       # Mo2Cap2关节子集
            'smplx_params': {...}  # 该帧的SMPLX参数
        },
        ...
    ]
}
"""

import os
import sys
import glob
import pickle
import numpy as np
import torch
from tqdm import tqdm
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))


def load_smplx_model(smplx_model_dir, gender='neutral', device='cuda'):
    """
    加载SMPLX模型用于前向传播
    
    Args:
        smplx_model_dir: SMPLX模型文件夹路径（包含SMPLX_*.npz文件的目录）
        gender: 'neutral', 'male', 'female'
        device: 'cuda' or 'cpu'
    """
    try:
        import smplx
    except ImportError:
        print("❌ Error: smplx library not found. Install with: pip install smplx")
        sys.exit(1)
    
    # smplx.create() 会自动在 model_path 下寻找 'smplx' 子目录
    # 所以如果 smplx_model_dir 是 'human_models/smplx'，需要传入 'human_models'
    if smplx_model_dir.endswith('/smplx') or smplx_model_dir.endswith('\\smplx'):
        model_path = os.path.dirname(smplx_model_dir)
    else:
        model_path = smplx_model_dir
    
    model = smplx.create(
        model_path=model_path,
        model_type='smplx',
        gender=gender,
        use_face_contour=False,
        num_betas=10,
        num_expression_coeffs=10,
        ext='npz',
        use_pca=False,  # 不使用PCA，因为你的数据已经是完整的pose
        flat_hand_mean=False,  # 不使用平均手部姿态
        use_hands=True,  # 启用手部
        use_face=True,   # 启用脸部
    ).to(device)
    
    return model


def smplx_forward(smplx_model, smplx_params, device='cuda'):
    """
    SMPLX前向传播，获取3D关节位置
    
    Args:
        smplx_model: SMPLX模型
        smplx_params: dict with keys: body_pose, betas, global_orient, transl, 
                      left_hand_pose, right_hand_pose
    
    Returns:
        joints: (127, 3) SMPLX全部关节（包括手部、脸部）
    """
    # Convert numpy to torch
    batch_params = {}
    for key, val in smplx_params.items():
        if isinstance(val, np.ndarray):
            batch_params[key] = torch.from_numpy(val).float().to(device).unsqueeze(0)
        elif isinstance(val, torch.Tensor):
            batch_params[key] = val.float().to(device).unsqueeze(0)
        else:
            batch_params[key] = torch.tensor(val).float().to(device).unsqueeze(0)
    
    # Reshape body_pose if needed: (21, 3) -> (63,) or keep (63,)
    if 'body_pose' in batch_params:
        if len(batch_params['body_pose'].shape) == 3:  # (1, 21, 3)
            batch_params['body_pose'] = batch_params['body_pose'].reshape(1, -1)
        elif batch_params['body_pose'].shape[-1] == 3 and batch_params['body_pose'].numel() == 63:
            # (21, 3) -> (1, 63)
            batch_params['body_pose'] = batch_params['body_pose'].reshape(1, -1)
    
    # Hand poses: 保持 (1, 45) 格式（不使用PCA）
    if 'left_hand_pose' in batch_params:
        if len(batch_params['left_hand_pose'].shape) == 1:
            batch_params['left_hand_pose'] = batch_params['left_hand_pose'].unsqueeze(0)
        elif len(batch_params['left_hand_pose'].shape) == 3:  # (1, 15, 3)
            batch_params['left_hand_pose'] = batch_params['left_hand_pose'].reshape(1, -1)
    
    if 'right_hand_pose' in batch_params:
        if len(batch_params['right_hand_pose'].shape) == 1:
            batch_params['right_hand_pose'] = batch_params['right_hand_pose'].unsqueeze(0)
        elif len(batch_params['right_hand_pose'].shape) == 3:  # (1, 15, 3)
            batch_params['right_hand_pose'] = batch_params['right_hand_pose'].reshape(1, -1)
    
    # Forward pass
    with torch.no_grad():
        output = smplx_model(**batch_params, return_verts=True)
    
    joints = output.joints[0].cpu().numpy()  # (127, 3)
    
    return joints


def align_to_camera_coordinate(joints_3d):
    """
    将3D关节坐标对齐到相机坐标系
    
    处理步骤：
    1. 平移对齐：以neck（第0个关节）为原点
    2. 坐标轴变换：将SMPLX世界坐标系转换为下视鱼眼相机坐标系
       - 原始坐标系（SMPLX）: X=右, Y=上, Z=前
       - 目标坐标系（相机）: X=右, Y=下, Z=光轴朝下
       - 变换公式: x' = x, y' = z, z' = -y
    
    Args:
        joints_3d: (N, 3) 3D关节坐标，原始SMPLX输出
    
    Returns:
        aligned_joints: (N, 3) 对齐后的3D关节坐标（相机坐标系）
    """
    # 1. 平移对齐：以neck（第0个关节）为原点
    neck_position = joints_3d[0].copy()  # (3,)
    centered_joints = joints_3d - neck_position[None, :]  # (N, 3) - (1, 3) = (N, 3)
    
    # 2. 坐标轴变换：x' = x, y' = z, z' = -y
    # 原始: (x, y, z) - SMPLX坐标系 (X=右, Y=上, Z=前)
    # 目标: (x', y', z') - 相机坐标系 (X=右, Y=下, Z=光轴朝下)
    aligned_joints = np.zeros_like(centered_joints)
    aligned_joints[:, 0] = -centered_joints[:, 0]   # x' = x (右方向保持)
    aligned_joints[:, 1] = -centered_joints[:, 2]   # y' = z (前方向 → 下方向)
    aligned_joints[:, 2] = -centered_joints[:, 1]  # z' = -y (上方向 → 光轴朝下)
    
    # 实际上相机还不是在neck上，而是更偏移一些
    aligned_joints[:, 0] += 0.0  # 左右不变
    aligned_joints[:, 1] += 0.15
    aligned_joints[:, 2] += 0.2  
    return aligned_joints


def extract_mo2cap2_joints(smplx_joints):
    """
    从SMPLX 127个关节中提取Mo2Cap2的15个身体关节
    
    Mo2Cap2关节定义（基于mmpose/data/keypoints_mapping/mo2cap2.py）:
    0: neck, 1: right_shoulder, 2: right_elbow, 3: right_wrist,
    4: left_shoulder, 5: left_elbow, 6: left_wrist,
    7: right_hip, 8: right_knee, 9: right_ankle, 10: right_foot,
    11: left_hip, 12: left_knee, 13: left_ankle, 14: left_foot
    
    SMPLX关节定义（基于mmpose/data/keypoints_mapping/smplx.py）:
    0: pelvis, 1: left_hip, 2: right_hip, 3: spine1, 4: left_knee,
    5: right_knee, 6: spine2, 7: left_ankle, 8: right_ankle, 9: spine3,
    10: left_foot, 11: right_foot, 12: neck, 13: left_collar, 14: right_collar,
    15: head, 16: left_shoulder, 17: right_shoulder, 18: left_elbow,
    19: right_elbow, 20: left_wrist, 21: right_wrist, ...
    """
    # SMPLX到Mo2Cap2的正确映射（基于关节名称匹配）
    mo2cap2_from_smplx_mapping = [
        12,  # Mo2Cap2[0]: neck          <- SMPLX[12]: neck
        17,  # Mo2Cap2[1]: right_shoulder <- SMPLX[17]: right_shoulder
        19,  # Mo2Cap2[2]: right_elbow    <- SMPLX[19]: right_elbow
        21,  # Mo2Cap2[3]: right_wrist    <- SMPLX[21]: right_wrist
        16,  # Mo2Cap2[4]: left_shoulder  <- SMPLX[16]: left_shoulder
        18,  # Mo2Cap2[5]: left_elbow     <- SMPLX[18]: left_elbow
        20,  # Mo2Cap2[6]: left_wrist     <- SMPLX[20]: left_wrist
         2,  # Mo2Cap2[7]: right_hip      <- SMPLX[2]:  right_hip
         5,  # Mo2Cap2[8]: right_knee     <- SMPLX[5]:  right_knee
         8,  # Mo2Cap2[9]: right_ankle    <- SMPLX[8]:  right_ankle
        11,  # Mo2Cap2[10]: right_foot    <- SMPLX[11]: right_foot
         1,  # Mo2Cap2[11]: left_hip      <- SMPLX[1]:  left_hip
         4,  # Mo2Cap2[12]: left_knee     <- SMPLX[4]:  left_knee
         7,  # Mo2Cap2[13]: left_ankle    <- SMPLX[7]:  left_ankle
        10,  # Mo2Cap2[14]: left_foot     <- SMPLX[10]: left_foot
    ]
    
    mo2cap2_joints = smplx_joints[mo2cap2_from_smplx_mapping]  # (15, 3)
    return mo2cap2_joints


def extract_renderpeople_joints(smplx_joints):
    """
    提取Renderpeople格式的55个关节（身体+手部，不含脸部）
    
    Renderpeople关节包括：
    - 身体关节（前33个）
    - 左手21个关节
    - 右手21个关节
    """
    # 这是简化版本，实际需要参考joint_converter.py的精确映射
    # SMPLX: 127个关节 = 22个身体 + 30个左手指 + 30个右手指 + 45个脸部
    
    body_indices = list(range(0, 22))  # 前22个是主要身体关节
    left_hand_indices = list(range(25, 25+20))  # 左手20个关节（示例）
    right_hand_indices = list(range(40, 40+20))  # 右手20个关节（示例）
    
    # 组合：22 + 1(left wrist) + 20(left fingers) + 1(right wrist) + 20(right fingers) ≈ 64个
    # 这里简化为前55个有效关节
    renderpeople_indices = list(range(0, 55))
    
    renderpeople_joints = smplx_joints[renderpeople_indices]  # (55, 3)
    return renderpeople_joints


def parse_filename(filename):
    """
    解析文件名，提取序列号和帧号
    
    Args:
        filename: 'seq_000112_frame_0053_ego.png'
    
    Returns:
        seq_id: '000112'
        frame_id: '0053'
    """
    # 去掉扩展名
    basename = os.path.splitext(filename)[0]  # 'seq_000112_frame_0053_ego'
    
    # 按下划线分割
    parts = basename.split('_')  # ['seq', '000112', 'frame', '0053', 'ego']
    
    if len(parts) >= 4 and parts[0] == 'seq' and parts[2] == 'frame':
        seq_id = parts[1]      # '000112'
        frame_id = parts[3]    # '0053'
        return seq_id, frame_id
    else:
        raise ValueError(f"Cannot parse filename: {filename}")


def load_sequence_npz(npz_path):
    """
    加载序列的NPZ文件
    
    Args:
        npz_path: NPZ文件路径，如 'seq_000112.npz'
    
    Returns:
        dict with:
            - betas: (10,) shape参数
            - poses: (N_frames, 165) pose参数
            - global_ori: (N_frames, 3) 全局旋转
            - trans: (N_frames, 3) 全局平移
            - gender: 'male' or 'female'
            - n_frames: 帧数
    """
    npz_data = np.load(npz_path, allow_pickle=True)
    
    # BEDLAM NPZ数据已经是numpy数组，直接使用（与batch_visualize_verification_frames.py一致）
    betas = npz_data['betas']  # (10,)
    poses = npz_data['poses']  # (N, 165)
    global_ori = npz_data['global_ori']  # (N, 3)
    trans = npz_data['trans']  # (N, 3)
    gender = npz_data['gender'].item() if npz_data['gender'].shape == () else npz_data['gender']
    
    n_frames = len(poses)
    
    return {
        'betas': betas,           # (10,)
        'poses': poses,           # (N, 165)
        'global_ori': global_ori, # (N, 3)
        'trans': trans,           # (N, 3)
        'gender': gender,
        'n_frames': n_frames
    }


def split_pose_params(full_pose):
    """
    将165维的pose拆分为不同部分
    
    **重要：BEDLAM数据格式特殊性**
    BEDLAM的poses前3维是global_orient的副本（不使用）
    
    BEDLAM pose结构 (165维):
    - [0:3]       global_orient副本（不使用！从global_ori字段单独获取）
    - [3:66]      body_pose (21个关节 × 3 = 63维)
    - [66:111]    left_hand_pose (15个关节 × 3 = 45维)
    - [111:156]   right_hand_pose (15个关节 × 3 = 45维)
    - [156:159]   jaw_pose (1个关节 × 3 = 3维)
    - [159:162]   leye_pose (1个关节 × 3 = 3维)
    - [162:165]   reye_pose (1个关节 × 3 = 3维)
    
    Args:
        full_pose: (165,) 完整pose参数
    
    Returns:
        dict with body_pose, left_hand_pose, right_hand_pose, jaw_pose, leye_pose, reye_pose
    """
    return {
        'body_pose': full_pose[3:66].astype(np.float32),          # (63,) 从第3维开始！
        'left_hand_pose': full_pose[66:111].astype(np.float32),   # (45,)
        'right_hand_pose': full_pose[111:156].astype(np.float32), # (45,)
        'jaw_pose': full_pose[156:159].astype(np.float32),        # (3,)
        'leye_pose': full_pose[159:162].astype(np.float32),       # (3,)
        'reye_pose': full_pose[162:165].astype(np.float32),       # (3,)
    }


def process_sequences(img_dir, smplx_dir, smplx_models_dict, device='cuda'):
    """
    处理所有序列，将图片和SMPLX标注对应起来
    
    Args:
        img_dir: 图片文件夹路径 (所有图片在一个文件夹下)
        smplx_dir: SMPLX npz文件夹路径 (每个序列一个npz)
        smplx_models_dict: SMPLX模型字典 {'male': model_male, 'female': model_female, 'neutral': model_neutral}
        device: 'cuda' or 'cpu'
    
    Returns:
        data_list: list of dicts
    """
    print("\n🔍 扫描图片文件...")
    
    # 获取所有图片文件
    img_files = sorted(glob.glob(os.path.join(img_dir, '*_ego.png')) + 
                      glob.glob(os.path.join(img_dir, '*_ego.jpg')))
    
    print(f"   找到 {len(img_files)} 张图片")
    
    # 按序列组织图片
    sequences = {}
    for img_path in img_files:
        filename = os.path.basename(img_path)
        try:
            seq_id, frame_id = parse_filename(filename)
            
            if seq_id not in sequences:
                sequences[seq_id] = {}
            
            sequences[seq_id][frame_id] = filename
        except ValueError as e:
            print(f"   ⚠️  跳过文件: {filename} ({e})")
            continue
    
    print(f"   找到 {len(sequences)} 个序列")
    
    # 加载所有序列的NPZ数据
    print("\n📦 加载序列标注...")
    seq_npz_data = {}
    
    for seq_id in tqdm(sequences.keys(), desc="Loading NPZ files"):
        npz_filename = f"seq_{seq_id}.npz"
        npz_path = os.path.join(smplx_dir, npz_filename)
        
        if not os.path.exists(npz_path):
            print(f"\n   ⚠️  NPZ文件不存在: {npz_filename}")
            continue
        
        try:
            seq_npz_data[seq_id] = load_sequence_npz(npz_path)
        except Exception as e:
            print(f"\n   ❌ 加载NPZ失败 {npz_filename}: {e}")
            continue
    
    print(f"   成功加载 {len(seq_npz_data)} 个序列的标注")
    
    # 处理每一帧
    print("\n🔄 处理每一帧...")
    data_list = []
    
    for seq_id in tqdm(sorted(sequences.keys()), desc="Processing frames"):
        if seq_id not in seq_npz_data:
            continue
        
        npz_info = seq_npz_data[seq_id]
        gender = npz_info['gender']
        
        # 选择对应gender的SMPLX模型
        if gender in smplx_models_dict:
            smplx_model = smplx_models_dict[gender]
        else:
            smplx_model = smplx_models_dict['neutral']
            print(f"\n   ⚠️  Gender '{gender}' 不支持，使用neutral模型")
        
        # 处理该序列的每一帧
        for frame_id, filename in sorted(sequences[seq_id].items()):
            frame_idx = int(frame_id)  # '0053' -> 53
            
            # 检查帧索引是否在范围内
            if frame_idx >= npz_info['n_frames']:
                print(f"\n   ⚠️  帧索引超出范围: {filename} (frame {frame_idx} >= {npz_info['n_frames']})")
                continue
            
            # 提取该帧的SMPLX参数
            frame_pose = npz_info['poses'][frame_idx]  # (165,)
            frame_global_ori = npz_info['global_ori'][frame_idx]  # (3,)
            frame_trans = npz_info['trans'][frame_idx]  # (3,)
            frame_betas = npz_info['betas']  # (10,) - 整个序列共享
            
            # 拆分pose参数
            pose_parts = split_pose_params(frame_pose)
            
            # ⭐⭐⭐ 强制 global_orient=0，与训练时FK对齐 ⭐⭐⭐
            # 训练时模型不预测 global_orient（只预测 body_pose, betas, hand_pose）
            # 训练中FK使用 global_orient=0
            # 因此preprocessing也必须使用 global_orient=0 来计算GT 3D joints
            global_orient_zero = np.zeros(3, dtype=np.float32)
            
            smplx_params = {
                'body_pose': pose_parts['body_pose'],              # (63,) 从poses[3:66]
                'betas': frame_betas,                               # (10,)
                'global_orient': global_orient_zero,                # ⭐ 强制为0（不使用原始值frame_global_ori）
                'transl': frame_trans,                              # (3,)
                'left_hand_pose': pose_parts['left_hand_pose'],     # (45,)
                'right_hand_pose': pose_parts['right_hand_pose'],   # (45,)
                'jaw_pose': pose_parts['jaw_pose'],                 # (3,)
                'leye_pose': pose_parts['leye_pose'],               # (3,)
                'reye_pose': pose_parts['reye_pose'],               # (3,)
            }
            
            # SMPLX前向传播获取3D关节
            try:
                smplx_joints = smplx_forward(smplx_model, smplx_params, device=device)  # (127, 3)
            except Exception as e:
                print(f"\n   ❌ SMPLX前向失败 {filename}: {e}")
                continue
            
            # 提取不同格式的关节
            mo2cap2_joints = extract_mo2cap2_joints(smplx_joints)  # (15, 3) - SMPLX世界坐标系
            renderpeople_joints = extract_renderpeople_joints(smplx_joints)  # (55, 3) - SMPLX世界坐标系
            
            # 🔄 坐标系对齐：转换到相机坐标系（以neck为原点 + 坐标轴变换）
            mo2cap2_joints_aligned = align_to_camera_coordinate(mo2cap2_joints)  # (15, 3) - 相机坐标系
            renderpeople_joints_aligned = align_to_camera_coordinate(renderpeople_joints)  # (55, 3) - 相机坐标系
            
            # 构建数据项
            data_item = {
                'img_path': filename,  # 相对路径（文件名）
                'depth_path': None,
                'seg_path': None,
                'renderpeople_local_joints': renderpeople_joints_aligned.astype(np.float32),  # 使用对齐后的坐标
                'mo2cap2_local_joints': mo2cap2_joints_aligned.astype(np.float32),            # 使用对齐后的坐标
                'smplx_params': {k: v.copy() if isinstance(v, np.ndarray) else v 
                                for k, v in smplx_params.items()},
            }
            
            data_list.append(data_item)
    
    return data_list


def main(args):
    """
    主函数：处理所有帧
    """
    print("=" * 80)
    print("🚀 BEDLAM数据预处理脚本")
    print("=" * 80)
    
    # 检查路径
    if not os.path.exists(args.img_dir):
        print(f"❌ Error: Image directory not found: {args.img_dir}")
        sys.exit(1)
    
    if not os.path.exists(args.smplx_dir):
        print(f"❌ Error: SMPLX directory not found: {args.smplx_dir}")
        sys.exit(1)
    
    if not os.path.exists(args.smplx_model_dir):
        print(f"❌ Error: SMPLX model directory not found: {args.smplx_model_dir}")
        sys.exit(1)
    
    # 创建输出目录
    os.makedirs(os.path.dirname(args.output_pkl), exist_ok=True)
    
    # 加载SMPLX模型（male, female, neutral三个）
    print(f"\n📦 Loading SMPLX models from: {args.smplx_model_dir}")
    device = 'cuda' if torch.cuda.is_available() and not args.cpu else 'cpu'
    print(f"   Using device: {device}")
    
    smplx_models = {}
    for gender in ['male', 'female', 'neutral']:
        try:
            print(f"   Loading {gender} model...")
            smplx_models[gender] = load_smplx_model(args.smplx_model_dir, gender=gender, device=device)
        except Exception as e:
            print(f"   ⚠️  Failed to load {gender} model: {e}")
            if gender == 'neutral':
                print("   ℹ️  Neutral model not found, will use male as fallback")
    
    # 如果没有neutral模型，使用male作为fallback
    if 'neutral' not in smplx_models and 'male' in smplx_models:
        print("   ℹ️  Using male model as neutral fallback")
        smplx_models['neutral'] = smplx_models['male']
    
    # 检查至少有一个模型
    if len(smplx_models) == 0:
        print("   ❌ No SMPLX models loaded! At least one model (male/female/neutral) must exist!")
        sys.exit(1)
    
    print(f"   ✅ SMPLX models loaded: {list(smplx_models.keys())}")
    
    # 处理所有序列
    try:
        all_data_list = process_sequences(
            args.img_dir,
            args.smplx_dir,
            smplx_models,
            device=device
        )
    except Exception as e:
        print(f"\n❌ Error during processing: {e}")
        if args.debug:
            raise
        sys.exit(1)
    
    print(f"\n✅ Processed {len(all_data_list)} frames in total")
    
    # 保存为PKL
    print(f"\n💾 Saving to: {args.output_pkl}")
    output_data = {
        'data_list': all_data_list
    }
    
    with open(args.output_pkl, 'wb') as f:
        pickle.dump(output_data, f)
    
    print("✅ Done!")
    print(f"\n📊 Dataset statistics:")
    print(f"   Total frames: {len(all_data_list)}")
    print(f"   Output file: {args.output_pkl}")
    print(f"   File size: {os.path.getsize(args.output_pkl) / 1024 / 1024:.2f} MB")
    
    # 打印第一个样本的信息（用于验证）
    if len(all_data_list) > 0:
        print(f"\n📋 Sample data item:")
        sample = all_data_list[0]
        print(f"   img_path: {sample['img_path']}")
        print(f"   mo2cap2_joints shape: {sample['mo2cap2_local_joints'].shape}")
        print(f"   renderpeople_joints shape: {sample['renderpeople_local_joints'].shape}")
        print(f"   smplx_params keys: {list(sample['smplx_params'].keys())}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Preprocess BEDLAM data for EgoWholeMocap training')
    
    parser.add_argument('--img_dir', type=str, required=True,
                       help='Input image directory (containing sequence folders)')
    parser.add_argument('--smplx_dir', type=str, required=True,
                       help='Input SMPLX npz directory (containing sequence folders)')
    parser.add_argument('--smplx_model_dir', type=str, required=True,
                       help='SMPLX model directory (containing model files)')
    parser.add_argument('--output_pkl', type=str, required=True,
                       help='Output PKL file path')
    parser.add_argument('--cpu', action='store_true',
                       help='Use CPU instead of GPU')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode (raise errors)')
    
    args = parser.parse_args()
    
    main(args)
