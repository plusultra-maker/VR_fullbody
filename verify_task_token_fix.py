"""
验证修改后的配置和模型架构

检查项：
1. Config中的task token数量是否正确 (4个)
2. BodyRotationNetV2的body_pose_head是否简化
3. 模型能否正确初始化和前向传播
"""

import torch
from mmcv import Config
from mmpose.models import build_posenet

def verify_config_and_model():
    print("="*80)
    print("验证Task Token数量修改")
    print("="*80)
    
    # 加载配置
    config_path = 'configs/egofullbody/bedlam_dual_view_train.py'
    cfg = Config.fromfile(config_path)
    
    print(f"\n[1/5] 检查配置文件: {config_path}")
    print("-"*80)
    
    # 检查task_tokens_cfg
    task_cfg = cfg.model.task_tokens_cfg
    print(f"Task Tokens配置:")
    print(f"  num_shape_tokens: {task_cfg['num_shape_tokens']}")
    print(f"  num_body_pose_tokens: {task_cfg['num_body_pose_tokens']} ⭐ (应该是1)")
    print(f"  num_left_hand_tokens: {task_cfg['num_left_hand_tokens']}")
    print(f"  num_right_hand_tokens: {task_cfg['num_right_hand_tokens']}")
    total = sum([task_cfg[k] for k in task_cfg.keys() if k.startswith('num_')])
    print(f"  总计: {total} tokens")
    
    if total == 4 and task_cfg['num_body_pose_tokens'] == 1:
        print("  ✅ 配置正确！")
    else:
        print("  ❌ 配置错误！")
        return
    
    # 检查third_backbone的num_task_tokens
    print(f"\n[2/5] 检查3rd Backbone配置")
    print("-"*80)
    num_task_tokens = cfg.model.third_backbone.num_task_tokens
    print(f"third_backbone.num_task_tokens: {num_task_tokens}")
    if num_task_tokens == 4:
        print("  ✅ 正确！")
    else:
        print(f"  ❌ 错误！应该是4，但配置为{num_task_tokens}")
        return
    
    # 检查smplx_head配置
    print(f"\n[3/5] 检查SMPLX Head配置")
    print("-"*80)
    head_cfg = cfg.model.smplx_head
    print(f"smplx_head.num_body_pose_tokens: {head_cfg['num_body_pose_tokens']}")
    if head_cfg['num_body_pose_tokens'] == 1:
        print("  ✅ 正确！")
    else:
        print(f"  ❌ 错误！应该是1")
        return
    
    # 构建模型
    print(f"\n[4/5] 构建模型并检查架构")
    print("-"*80)
    try:
        model = build_posenet(cfg.model)
        print("✅ 模型构建成功！")
        
        # 检查body_pose_head架构
        print(f"\n检查BodyRotationNetV2架构:")
        print(f"  num_body_pose_tokens: {model.smplx_head.num_body_pose_tokens}")
        
        # 检查body_pose_head是否简化（没有body_token_proj）
        if hasattr(model.smplx_head, 'body_token_proj'):
            print("  ⚠️ WARNING: body_token_proj仍然存在，应该已被删除！")
        else:
            print("  ✅ body_token_proj已删除（架构简化成功）")
        
        # 检查body_pose_head的输入维度
        first_layer = model.smplx_head.body_pose_head[1][0]  # Dropout → Sequential → Linear
        input_dim = first_layer.in_features
        expected_dim = 1 * 768  # num_body_pose_tokens * feat_dim
        print(f"  body_pose_head输入维度: {input_dim} (期望: {expected_dim})")
        if input_dim == expected_dim:
            print("  ✅ 输入维度正确！")
        else:
            print(f"  ❌ 输入维度错误！")
            return
            
    except Exception as e:
        print(f"❌ 模型构建失败: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # 测试前向传播
    print(f"\n[5/5] 测试前向传播")
    print("-"*80)
    try:
        batch_size = 2
        pov_img = torch.randn(batch_size, 3, 256, 256)
        third_img = torch.randn(batch_size, 3, 256, 192)
        
        # Test mode
        model.eval()
        with torch.no_grad():
            # 提取特征
            pov_features = model.pov_backbone(pov_img)
            if isinstance(pov_features, tuple):
                pov_features = pov_features[0]
            if len(pov_features.shape) == 4:
                B, D, H, W = pov_features.shape
                pov_features = pov_features.flatten(2).transpose(1, 2)
            
            third_features, task_tokens = model.third_backbone(third_img)
            
            print(f"POV features shape: {pov_features.shape}")
            print(f"3rd features shape: {third_features.shape}")
            print(f"Task tokens shape: {task_tokens.shape}")
            
            if task_tokens.shape[1] == 4:
                print(f"  ✅ Task tokens数量正确 (4)")
            else:
                print(f"  ❌ Task tokens数量错误 (期望4，得到{task_tokens.shape[1]})")
                return
            
            # Fusion
            fused_tokens = model.fusion_neck(pov_features, third_features, task_tokens)
            print(f"Fused tokens shape: {fused_tokens.shape}")
            
            if fused_tokens.shape[1] == 4:
                print(f"  ✅ Fused tokens数量正确 (4)")
            else:
                print(f"  ❌ Fused tokens数量错误")
                return
            
            # Head
            output = model.smplx_head(fused_tokens)
            print(f"\nSMPLX输出:")
            for key, value in output.items():
                print(f"  {key}: {value.shape}")
            
            # 检查输出维度
            expected_shapes = {
                'body_pose': (batch_size, 63),
                'shape': (batch_size, 10),
                'left_hand_pose': (batch_size, 45),
                'right_hand_pose': (batch_size, 45),
            }
            
            all_correct = True
            for key, expected_shape in expected_shapes.items():
                if key in output:
                    if output[key].shape == expected_shape:
                        print(f"  ✅ {key} shape正确")
                    else:
                        print(f"  ❌ {key} shape错误: 期望{expected_shape}, 得到{output[key].shape}")
                        all_correct = False
                else:
                    print(f"  ❌ 缺少输出: {key}")
                    all_correct = False
            
            if all_correct:
                print(f"\n✅ 所有输出维度正确！")
            else:
                print(f"\n❌ 部分输出维度错误")
                return
                
        print("\n" + "="*80)
        print("✅ 所有验证通过！模型修改成功！")
        print("="*80)
        print("\n总结:")
        print("  - Task tokens数量: 21 → 4")
        print("  - Body pose tokens: 18 → 1")
        print("  - Body pose head: 简化为单层MLP（移除body_token_proj）")
        print("  - 输入维度: 13824 → 768 (减少18倍)")
        print("\n建议:")
        print("  1. 从头开始训练新模型")
        print("  2. 监控body_pose_head的梯度和预测方差")
        print("  3. 如果训练稳定，可以考虑增加hidden_dim补偿表达能力")
        print("="*80)
        
    except Exception as e:
        print(f"❌ 前向传播失败: {e}")
        import traceback
        traceback.print_exc()
        return


if __name__ == '__main__':
    verify_config_and_model()
