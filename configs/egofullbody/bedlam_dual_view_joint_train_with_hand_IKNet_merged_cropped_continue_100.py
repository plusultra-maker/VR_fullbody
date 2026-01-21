_base_ = ['./bedlam_dual_view_joint_train_with_hand_IKNet_merged_cropped.py']

# ============================================================================
# Continue Training Configuration
# ============================================================================

# 1. Increase total epochs to 100
total_epochs = 100

# 2. Adjust Learning Rate schedule for longer training
lr_config = dict(
    policy='step',
    warmup='linear',
    warmup_iters=500,
    warmup_ratio=0.001,
    step=[30, 50, 80]  # Added a step at 80
)

# 3. Ensure all weights are loaded from the specific checkpoint
# We set model.pretrained to None to prevent it from loading individual pretrained weights
# for backbones during the initial build phase.
# ⚠️ IMPORTANT: Keep iknet_checkpoint path to ensure IKNet module is created (for optimizer compatibility)
# The actual weights will be loaded from resume_from, but we need the module structure to match.
model = dict(
    pretrained=None,
    joint_head=dict(
        # ⭐ Keep the checkpoint path to trigger IKNet creation, weights will be overridden by resume_from
        iknet_checkpoint='scripts/checkpoints/iknet_pretrain/iknet_final.pth',
        # ⭐ Ensure use_gender_in_iknet is False to match the checkpoint architecture
        use_gender_in_iknet=False,
    )
)

# 4. Resume from the specified checkpoint
resume_from = 'work_dirs/bedlam_dual_view_joint_train_with_hand_IKNet_merged_cropped_0115/20260116_215958/latest.pth'

# 5. Set a new work directory for the continued run
work_dir = './work_dirs/bedlam_dual_view_joint_train_with_hand_IKNet_merged_cropped_continue_to_100'

# 6. Update evaluation folder
evaluation = dict(
    res_folder=work_dir,
    interval=1
)
