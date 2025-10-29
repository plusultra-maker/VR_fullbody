"""
实验3: Body pose + Hand pose + Shape + Wholebody 3D joints (完整版)

Loss配置:
- root_pose: 1.0
- body_pose: 1.0
- shape: 0.1
- left_hand: 1.0 (启用)
- right_hand: 1.0 (启用)
- mo2cap2_3d_joints: 0.0 (关闭,使用wholebody代替)
- wholebody_3d_joints: 1.0 (启用,55关节包含手部)

目的: 测试完整版本(body+hands+shape+55关节)的效果
"""

_base_ = './bedlam_dual_view_train.py'

# 只修改loss权重
model = dict(
    smplx_head=dict(
        # SMPLX参数loss权重 (全部启用)
        loss_weight_root_pose=0.0,
        loss_weight_body_pose=1.0,
        loss_weight_shape=0.1,
        loss_weight_left_hand=1.0,   # 启用
        loss_weight_right_hand=1.0,  # 启用
        
        # 3D joint loss权重 (只用wholebody)
        loss_weight_joint_mo2cap2=0.0,      # 关闭
        loss_weight_joint_wholebody=5.0,    # 启用 (55关节包含手部)
    )
)

work_dir = './work_dirs/exp3_full_body_hands_wholebody'
