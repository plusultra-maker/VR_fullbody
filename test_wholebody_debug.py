"""
测试 wholebody loss 在训练中是否能正确计算
"""
import sys
import torch
from mmcv import Config
from mmpose.datasets import build_dataset
from mmpose.models import build_posenet
from torch.utils.data import DataLoader

# 加载配置
config_file = 'configs/egofullbody/bedlam_dual_view_train_debug.py'
cfg = Config.fromfile(config_file)

print("=" * 80)
print("Building dataset...")
print("=" * 80)
dataset = build_dataset(cfg.data.train)
print(f"Dataset size: {len(dataset)}")

# 创建 DataLoader
data_loader = DataLoader(
    dataset,
    batch_size=2,
    num_workers=0,  # 使用0避免multiprocessing问题
    shuffle=False
)

print("\n" + "=" * 80)
print("Building model...")
print("=" * 80)
model = build_posenet(cfg.model)
model = model.cuda()
model.train()

print("\n" + "=" * 80)
print("Running one batch...")
print("=" * 80)

# 取第一个batch
for batch_idx, data_batch in enumerate(data_loader):
    print(f"\n--- Batch {batch_idx} ---")
    print(f"pov_img shape: {data_batch['pov_img'].data[0].shape}")
    print(f"third_img shape: {data_batch['third_img'].data[0].shape}")
    print(f"img_metas type: {type(data_batch['img_metas'])}")
    print(f"img_metas length: {len(data_batch['img_metas'].data[0])}")
    
    # 检查 img_metas 内容
    print("\n--- Checking img_metas content ---")
    for i, meta in enumerate(data_batch['img_metas'].data[0]):
        print(f"Sample {i} meta keys: {list(meta.keys())}")
        if 'wholebody_local_joints' in meta:
            print(f"  wholebody_local_joints: {meta['wholebody_local_joints'].shape if hasattr(meta['wholebody_local_joints'], 'shape') else 'not a tensor'}")
        else:
            print(f"  ❌ wholebody_local_joints NOT FOUND")
    
    # 调用 forward_train
    print("\n--- Calling forward_train ---")
    try:
        losses = model.forward_train(
            pov_img=data_batch['pov_img'].data[0].cuda(),
            third_img=data_batch['third_img'].data[0].cuda(),
            img_metas=data_batch['img_metas'].data[0],
            return_loss=True,
            **{k: v.data[0].cuda() if isinstance(v.data[0], torch.Tensor) else v.data[0] 
               for k, v in data_batch.items() if k not in ['pov_img', 'third_img', 'img_metas']}
        )
        
        print("\n--- Training Losses ---")
        for k, v in losses.items():
            if isinstance(v, torch.Tensor):
                print(f"{k}: {v.item():.6f}")
            else:
                print(f"{k}: {v}")
        
        # 检查是否有 wholebody loss
        if 'mpjpe_loss_wholebody' in losses:
            print("\n✅ SUCCESS: mpjpe_loss_wholebody found in losses!")
        else:
            print("\n❌ FAIL: mpjpe_loss_wholebody NOT in losses!")
            
    except Exception as e:
        print(f"\n❌ ERROR during forward_train: {e}")
        import traceback
        traceback.print_exc()
    
    # 只测试第一个batch
    break

print("\n" + "=" * 80)
print("Test complete!")
print("=" * 80)
