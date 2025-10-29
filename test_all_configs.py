"""
验证所有配置文件的正确性
"""
from mmcv import Config
import os

configs = [
    'configs/egofullbody/bedlam_dual_view_train.py',
    'configs/egofullbody/bedlam_dual_view_train_lowgpumem.py',
    'configs/egofullbody/my_bedlam_ego_baseline.py',
    'configs/egofullbody/my_bedlam_ego_baseline_lowgpumem.py',
]

print("=" * 80)
print("验证配置文件")
print("=" * 80)

for config_path in configs:
    print(f"\n{'='*80}")
    print(f"配置: {config_path}")
    print(f"{'='*80}")
    
    try:
        cfg = Config.fromfile(config_path)
        
        # 检查基本配置
        print(f"✅ 配置加载成功")
        
        # 检查 checkpoint 配置
        if 'checkpoint_config' in cfg:
            ckpt = cfg.checkpoint_config
            print(f"\n📁 Checkpoint 配置:")
            print(f"   interval: {ckpt.get('interval', 'N/A')}")
            print(f"   max_keep_ckpts: {ckpt.get('max_keep_ckpts', 'N/A')}")
            print(f"   save_last: {ckpt.get('save_last', 'N/A')}")
            print(f"   save_optimizer: {ckpt.get('save_optimizer', 'N/A')}")
        else:
            print("❌ checkpoint_config 未找到")
        
        # 检查 custom_hooks
        if 'custom_hooks' in cfg:
            print(f"\n🔧 Custom Hooks:")
            for hook in cfg.custom_hooks:
                print(f"   - {hook.get('type')}: backup_interval={hook.get('backup_interval', 'N/A')}")
        else:
            print("❌ custom_hooks 未找到")
        
        # 检查数据配置
        if 'data' in cfg:
            data = cfg.data
            print(f"\n📊 数据配置:")
            print(f"   samples_per_gpu: {data.get('samples_per_gpu', 'N/A')}")
            print(f"   workers_per_gpu: {data.get('workers_per_gpu', 'N/A')}")
        
        # 检查优化器配置
        if 'optimizer_config' in cfg:
            opt_cfg = cfg.optimizer_config
            print(f"\n⚙️  优化器配置:")
            update_interval = opt_cfg.get('update_interval', 1)
            print(f"   update_interval: {update_interval}")
            if 'grad_clip' in opt_cfg:
                print(f"   grad_clip: {opt_cfg['grad_clip']}")
            
            # 计算实际 batch size
            if 'data' in cfg:
                actual_bs = cfg.data.get('samples_per_gpu', 1) * update_interval
                print(f"   实际 batch size: {cfg.data.get('samples_per_gpu', 1)} × {update_interval} = {actual_bs}")
        
        # 检查模型配置（gradient checkpointing）
        if 'model' in cfg:
            model = cfg.model
            if 'backbone' in model:
                use_ckpt = model['backbone'].get('use_checkpoint', False)
                print(f"\n🧠 模型配置:")
                print(f"   use_checkpoint (backbone): {use_ckpt}")
            if 'pov_backbone' in model:
                use_ckpt_pov = model['pov_backbone'].get('use_checkpoint', False)
                use_ckpt_3rd = model.get('third_backbone', {}).get('use_checkpoint', False)
                print(f"\n🧠 模型配置:")
                print(f"   use_checkpoint (pov_backbone): {use_ckpt_pov}")
                print(f"   use_checkpoint (third_backbone): {use_ckpt_3rd}")
        
        # 检查 work_dir
        if 'work_dir' in cfg:
            print(f"\n📂 工作目录: {cfg.work_dir}")
        
        print(f"\n{'='*80}")
        
    except Exception as e:
        print(f"❌ 配置加载失败: {e}")
        import traceback
        traceback.print_exc()

print("\n" + "=" * 80)
print("验证完成！")
print("=" * 80)
print("""
总结：
- 所有配置都应该有 checkpoint_config 和 custom_hooks
- 低显存版应该有 update_interval=8 和 use_checkpoint=True
- 普通版应该有 samples_per_gpu=32, workers_per_gpu=8
- 低显存版应该有 samples_per_gpu=4, workers_per_gpu=2
""")
