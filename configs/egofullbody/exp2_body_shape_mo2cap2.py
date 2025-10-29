"""
实验2: Body pose + Shape + Mo2Cap2 3D joints

Loss配置:
- root_pose: 1.0
- body_pose: 1.0
- shape: 0.1
- left_hand: 0.0 (关闭)
- right_hand: 0.0 (关闭)
- mo2cap2_3d_joints: 1.0 (启用)
- wholebody_3d_joints: 0.0 (关闭)

目的: 测试body+shape+15关节监督的效果 (不使用手部)
"""

_base_ = './bedlam_dual_view_train.py'

# 只修改loss权重
model = dict(
    smplx_head=dict(
        # SMPLX参数loss权重 (手部关闭)
        loss_weight_root_pose=0.0,
        loss_weight_body_pose=1.0,
        loss_weight_shape=0.1,
        loss_weight_left_hand=0.0,   # 关闭
        loss_weight_right_hand=0.0,  # 关闭
        
        # 3D joint loss权重 (只用mo2cap2)
        loss_weight_joint_mo2cap2=5.0,      # 启用
        loss_weight_joint_wholebody=0.0,    # 关闭
    )
)

work_dir = './work_dirs/exp2_body_shape_mo2cap2'
