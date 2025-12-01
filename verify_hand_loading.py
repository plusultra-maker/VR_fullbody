
import torch
import logging
from mmcv.runner import load_checkpoint
from mmpose.models.backbones import ViT

def verify_hand_loading():
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger()
    
    # Config for hand backbone (from config file)
    hand_config = dict(
        img_size=(128, 128),
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        ratio=1,
        use_checkpoint=False,
        mlp_ratio=4,
        qkv_bias=True,
        drop_path_rate=0.3,
    )
    
    print("Building Hand ViT...")
    model = ViT(**hand_config)
    
    checkpoint_path = 'pretrained_models/vitformer_base_joint_converted_v2.pth'
    print(f"Loading checkpoint from {checkpoint_path}...")
    
    try:
        load_checkpoint(model, checkpoint_path, strict=False, logger=logger)
        print("Successfully loaded checkpoint!")
    except Exception as e:
        print(f"Failed to load checkpoint: {e}")

    # Check if weights are non-zero (sanity check)
    print(f"Patch embed weight mean: {model.patch_embed.proj.weight.mean().item()}")

if __name__ == '__main__':
    verify_hand_loading()
