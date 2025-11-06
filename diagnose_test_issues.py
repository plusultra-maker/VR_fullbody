"""
诊断测试相关问题的脚本

检查项目：
1. Checkpoint中是否包含view embeddings
2. 数据PKL中是否包含wholebody joints
3. Model加载时的key匹配情况
"""

import pickle
import torch
import os
import sys

def check_checkpoint_keys():
    """检查checkpoint中的keys"""
    print("=" * 80)
    print("1. 检查 Checkpoint Keys")
    print("=" * 80)
    
    ckpt_path = "work_dirs/bedlam_dual_view_train/20251106_005943/latest.pth"
    
    if not os.path.exists(ckpt_path):
        print(f"❌ Checkpoint不存在: {ckpt_path}")
        return
    
    checkpoint = torch.load(ckpt_path, map_location='cpu')
    state_dict = checkpoint.get('state_dict', checkpoint)
    
    # 查找view embedding相关的keys
    view_embed_keys = [k for k in state_dict.keys() if 'type_embed' in k or 'view_embed' in k]
    
    print(f"\n✅ Checkpoint路径: {ckpt_path}")
    print(f"📦 总共keys数量: {len(state_dict)}")
    
    print(f"\n🔍 View Embedding相关keys:")
    if view_embed_keys:
        for key in view_embed_keys:
            print(f"   ✓ {key}: {state_dict[key].shape}")
    else:
        print("   ❌ 没有找到view embedding keys!")
        print("   ⚠️  这意味着fusion模块的view embeddings没有被保存/加载")
    
    # 查找fusion相关的keys
    fusion_keys = [k for k in state_dict.keys() if 'fusion' in k]
    print(f"\n🔍 Fusion相关keys ({len(fusion_keys)} 个):")
    if fusion_keys:
        for key in fusion_keys[:10]:  # 只显示前10个
            print(f"   ✓ {key}: {state_dict[key].shape}")
        if len(fusion_keys) > 10:
            print(f"   ... 还有 {len(fusion_keys) - 10} 个keys")
    else:
        print("   ❌ 没有找到fusion相关keys!")
    
    # 查找smplx_head相关的keys
    head_keys = [k for k in state_dict.keys() if 'smplx_head' in k]
    print(f"\n🔍 SMPLX Head相关keys ({len(head_keys)} 个):")
    if head_keys:
        for key in head_keys[:10]:
            print(f"   ✓ {key}: {state_dict[key].shape}")
        if len(head_keys) > 10:
            print(f"   ... 还有 {len(head_keys) - 10} 个keys")
    else:
        print("   ❌ 没有找到smplx_head相关keys!")
    
    # 查找global_orient相关的keys
    global_keys = [k for k in state_dict.keys() if 'global' in k.lower() or 'root' in k.lower()]
    print(f"\n🔍 Global Orient相关keys:")
    if global_keys:
        for key in global_keys:
            print(f"   ✓ {key}: {state_dict[key].shape}")
    else:
        print("   ⚠️  没有找到global orient相关keys（这可能是正常的）")
    
    return state_dict

def check_data_pkl():
    """检查数据PKL中的字段"""
    print("\n" + "=" * 80)
    print("2. 检查数据PKL内容")
    print("=" * 80)
    
    pkl_path = "/home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations_with_global/val.pkl"
    
    if not os.path.exists(pkl_path):
        print(f"❌ PKL文件不存在: {pkl_path}")
        return
    
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    data_list = data.get('data_list', [])
    
    print(f"\n✅ PKL路径: {pkl_path}")
    print(f"📦 样本数量: {len(data_list)}")
    
    if len(data_list) == 0:
        print("❌ 没有数据样本!")
        return
    
    # 检查第一个样本的字段
    sample = data_list[0]
    print(f"\n🔍 样本字段:")
    for key, value in sample.items():
        if isinstance(value, dict):
            print(f"   {key}: dict with keys {list(value.keys())}")
        elif hasattr(value, 'shape'):
            print(f"   ✓ {key}: shape {value.shape}")
        else:
            print(f"   {key}: {type(value).__name__}")
    
    # 重点检查关节数据
    print(f"\n🔍 关节数据字段:")
    joint_fields = [
        'mo2cap2_local_joints',
        'smplx_body_joints',
        'wholebody_local_joints',
        'left_hand_local_joints',
        'right_hand_local_joints',
    ]
    
    for field in joint_fields:
        if field in sample:
            print(f"   ✓ {field}: {sample[field].shape}")
        else:
            print(f"   ❌ {field}: 缺失!")
    
    # 检查SMPLX参数
    print(f"\n🔍 SMPLX参数字段:")
    if 'smplx_params' in sample:
        smplx = sample['smplx_params']
        for key, value in smplx.items():
            if hasattr(value, 'shape'):
                print(f"   ✓ {key}: {value.shape}")
            else:
                print(f"   {key}: {type(value).__name__}")
        
        # 检查是否有global_orient
        if 'global_orient' in smplx:
            print(f"\n   ✅ 包含 global_orient: {smplx['global_orient'].shape}")
        else:
            print(f"\n   ❌ 缺失 global_orient!")
    else:
        print("   ❌ 没有smplx_params字段!")
    
    # 统计有多少样本有wholebody joints
    has_wholebody = sum(1 for s in data_list if 'wholebody_local_joints' in s)
    print(f"\n📊 统计:")
    print(f"   有wholebody_local_joints的样本: {has_wholebody}/{len(data_list)} ({has_wholebody/len(data_list)*100:.1f}%)")
    
    has_body = sum(1 for s in data_list if 'smplx_body_joints' in s)
    print(f"   有smplx_body_joints的样本: {has_body}/{len(data_list)} ({has_body/len(data_list)*100:.1f}%)")
    
    has_left_hand = sum(1 for s in data_list if 'left_hand_local_joints' in s)
    print(f"   有left_hand_local_joints的样本: {has_left_hand}/{len(data_list)} ({has_left_hand/len(data_list)*100:.1f}%)")
    
    has_right_hand = sum(1 for s in data_list if 'right_hand_local_joints' in s)
    print(f"   有right_hand_local_joints的样本: {has_right_hand}/{len(data_list)} ({has_right_hand/len(data_list)*100:.1f}%)")
    
    return data_list

def check_model_loading():
    """检查model加载时的问题"""
    print("\n" + "=" * 80)
    print("3. 检查Model加载匹配情况")
    print("=" * 80)
    
    # 导入必要的模块
    sys.path.insert(0, '/home/boyang_intern/VR_fullbody')
    from mmcv import Config
    from mmpose.models import build_posenet
    
    config_path = "configs/egofullbody/bedlam_dual_view_test.py"
    cfg = Config.fromfile(config_path)
    
    # 构建model
    print(f"\n📦 构建model...")
    model = build_posenet(cfg.model)
    
    # 获取model的state_dict keys
    model_keys = set(model.state_dict().keys())
    
    print(f"   Model总共keys: {len(model_keys)}")
    
    # 查找view embedding keys
    model_view_keys = [k for k in model_keys if 'type_embed' in k]
    print(f"\n🔍 Model中的view embedding keys:")
    if model_view_keys:
        for key in model_view_keys:
            print(f"   ✓ {key}")
    else:
        print("   ❌ Model中没有view embedding keys!")
        print("   ⚠️  检查fusion_neck是否正确构建use_view_embedding=True")
    
    # 加载checkpoint
    ckpt_path = "work_dirs/bedlam_dual_view_train/20251106_005943/latest.pth"
    if os.path.exists(ckpt_path):
        checkpoint = torch.load(ckpt_path, map_location='cpu')
        ckpt_state_dict = checkpoint.get('state_dict', checkpoint)
        ckpt_keys = set(ckpt_state_dict.keys())
        
        print(f"\n📦 Checkpoint总共keys: {len(ckpt_keys)}")
        
        # 找到匹配的keys
        matched_keys = model_keys & ckpt_keys
        print(f"\n✅ 匹配的keys: {len(matched_keys)} / {len(model_keys)}")
        
        # 找到缺失的keys（在model中但不在checkpoint中）
        missing_keys = model_keys - ckpt_keys
        print(f"\n❌ 缺失的keys (在model中但不在checkpoint中): {len(missing_keys)}")
        if missing_keys:
            # 只显示前20个
            for key in sorted(missing_keys)[:20]:
                print(f"   - {key}")
            if len(missing_keys) > 20:
                print(f"   ... 还有 {len(missing_keys) - 20} 个缺失keys")
        
        # 找到多余的keys（在checkpoint中但不在model中）
        unexpected_keys = ckpt_keys - model_keys
        print(f"\n⚠️  多余的keys (在checkpoint中但不在model中): {len(unexpected_keys)}")
        if unexpected_keys:
            for key in sorted(unexpected_keys)[:20]:
                print(f"   - {key}")
            if len(unexpected_keys) > 20:
                print(f"   ... 还有 {len(unexpected_keys) - 20} 个多余keys")
        
        # 重点检查view embedding keys的匹配情况
        print(f"\n🔍 View Embedding Keys匹配情况:")
        ckpt_view_keys = [k for k in ckpt_keys if 'type_embed' in k]
        if ckpt_view_keys:
            print(f"   Checkpoint中有 {len(ckpt_view_keys)} 个view embedding keys:")
            for key in ckpt_view_keys:
                if key in model_keys:
                    print(f"   ✓ {key} - 匹配")
                else:
                    print(f"   ❌ {key} - model中没有此key")
        else:
            print(f"   ❌ Checkpoint中没有view embedding keys!")
            print(f"   ⚠️  这是主要问题！需要重新训练或修复checkpoint保存逻辑")

def main():
    """运行所有诊断"""
    print("\n" + "🔍" * 40)
    print("BEDLAM Dual-View Test Issues 诊断脚本")
    print("🔍" * 40 + "\n")
    
    # 1. 检查checkpoint
    check_checkpoint_keys()
    
    # 2. 检查数据PKL
    check_data_pkl()
    
    # 3. 检查model加载
    check_model_loading()
    
    print("\n" + "=" * 80)
    print("诊断总结")
    print("=" * 80)
    print("""
可能的问题：

1. ❌ View Embeddings未保存/加载
   - 症状：fusion模块的ego_type_embed等参数未从checkpoint加载
   - 原因：可能是checkpoint保存时这些参数未包含
   - 解决：检查是否需要重新训练，或者修改checkpoint保存逻辑
   
2. ❌ Wholebody Joints缺失  
   - 症状：数据PKL中没有wholebody_local_joints字段
   - 原因：新的数据预处理可能没有生成wholebody joints
   - 解决：修改评估代码，不强制要求wholebody joints，或重新预处理数据
   
3. ⚠️  预训练权重警告
   - 症状：加载预训练ViT时出现key mismatch警告
   - 原因：预训练ViT是2D keypoint模型，结构不完全匹配
   - 影响：只影响backbone初始化，不影响训练checkpoint加载
   - 解决：这是正常的，可以忽略（只在训练开始时出现）

建议操作顺序：
1. 运行此脚本查看具体问题
2. 如果view embeddings未保存，检查是否需要重新训练
3. 如果wholebody joints缺失，修改评估代码增加容错
4. 增加更多的错误检查和日志输出
""")

if __name__ == '__main__':
    main()
