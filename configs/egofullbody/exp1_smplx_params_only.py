"""
实验1: 只使用SMPLX参数loss (无3D joint loss)

Loss配置:
- root_pose: 1.0
- body_pose: 1.0
- shape: 0.1
- left_hand: 1.0
- right_hand: 1.0
- mo2cap2_3d_joints: 0.0 (关闭)
- wholebody_3d_joints: 0.0 (关闭)

目的: 测试纯SMPLX参数监督的效果
"""

_base_ = './bedlam_dual_view_train.py'

# 只修改loss权重
model = dict(
    smplx_head=dict(
        # SMPLX参数loss权重 (全部启用)
        loss_weight_root_pose=0.0,
        loss_weight_body_pose=1.0,
        loss_weight_shape=0.1,
        loss_weight_left_hand=1.0,
        loss_weight_right_hand=1.0,
        
        # 3D joint loss权重 (全部关闭)
        loss_weight_joint_mo2cap2=0.0,
        loss_weight_joint_wholebody=0.0,
    )
)

work_dir = './work_dirs/exp1_smplx_params_only'
