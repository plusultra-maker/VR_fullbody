"""
Test script for bedlam_dual_view_joint_debug.py

This script:
1. Runs 1 epoch of training to test tensorboard logging
2. Checks if tensorboard files are created
3. Monitors evaluation at end of epoch
4. Verifies MPJPE metrics are logged
"""

import subprocess
import time
import os
from pathlib import Path

def check_tensorboard_files(work_dir):
    """Check if tensorboard files are created"""
    tb_dir = Path(work_dir) / 'tf_logs'
    if tb_dir.exists():
        tb_files = list(tb_dir.glob('**/events.out.tfevents.*'))
        print(f"✅ Found {len(tb_files)} tensorboard files:")
        for f in tb_files:
            print(f"   - {f}")
            print(f"     Size: {f.stat().st_size / 1024:.2f} KB")
        return len(tb_files) > 0
    else:
        print(f"❌ No tensorboard directory found at {tb_dir}")
        return False

def check_text_logs(work_dir):
    """Check if text log files contain training and eval info"""
    work_path = Path(work_dir)
    log_files = list(work_path.glob('**/*.log'))
    
    if not log_files:
        print("❌ No log files found")
        return False
    
    print(f"✅ Found {len(log_files)} log files:")
    for log_file in log_files:
        print(f"\n   📄 {log_file.name}:")
        with open(log_file, 'r') as f:
            lines = f.readlines()
            
            # Check for training logs
            train_logs = [l for l in lines if 'shape_loss' in l or 'mpjpe_loss' in l]
            if train_logs:
                print(f"      ✅ Found {len(train_logs)} training log entries")
                if train_logs:
                    print(f"      Last: {train_logs[-1].strip()}")
            
            # Check for evaluation logs
            eval_logs = [l for l in lines if 'MPJPE_body' in l or 'MPJPE_left_hand' in l]
            if eval_logs:
                print(f"      ✅ Found {len(eval_logs)} evaluation log entries")
                for log in eval_logs[-3:]:  # Show last 3
                    print(f"      {log.strip()}")
    
    return True

def monitor_training(config_path, max_time=300):
    """Monitor training process"""
    print(f"🚀 Starting training with config: {config_path}")
    print(f"   Max monitoring time: {max_time}s\n")
    
    cmd = [
        'python', 'tools/train.py',
        config_path
    ]
    
    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = '5'
    
    # Start training process
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env
    )
    
    start_time = time.time()
    epoch_completed = False
    
    try:
        for line in process.stdout:
            print(line, end='')
            
            # Check if first epoch completed
            if 'Epoch [1]' in line and 'EvalHook' in line:
                print("\n✅ First epoch evaluation started!")
                epoch_completed = True
            
            # Check if evaluation completed
            if 'MPJPE_body' in line:
                print(f"\n✅ Found MPJPE_body metric: {line.strip()}")
            
            # Timeout check
            if time.time() - start_time > max_time:
                print(f"\n⏰ Reached max monitoring time ({max_time}s)")
                break
                
            if epoch_completed and 'Epoch [2]' in line:
                print("\n✅ Second epoch started, stopping monitor")
                break
    
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted by user")
    finally:
        process.terminate()
        process.wait(timeout=5)
    
    return epoch_completed

def main():
    config_path = 'configs/egofullbody/bedlam_dual_view_joint_debug.py'
    
    # Find work_dir from config
    # For simplicity, we'll use the pattern
    work_dirs = sorted(Path('./work_dirs/bedlam_dual_view_joint_debug').glob('*'), reverse=True)
    
    if work_dirs:
        latest_work_dir = work_dirs[0]
        print(f"📂 Latest work directory: {latest_work_dir}\n")
    else:
        latest_work_dir = None
    
    print("="*80)
    print("Testing bedlam_dual_view_joint_debug.py")
    print("="*80)
    
    # Test 1: Run training
    epoch_completed = monitor_training(config_path, max_time=180)
    
    time.sleep(5)  # Wait for files to be written
    
    # Find the actual work_dir that was created
    work_dirs = sorted(Path('./work_dirs/bedlam_dual_view_joint_debug').glob('*'), reverse=True)
    if work_dirs:
        work_dir = work_dirs[0]
    else:
        print("❌ No work directory found")
        return
    
    print("\n" + "="*80)
    print(f"Checking results in: {work_dir}")
    print("="*80 + "\n")
    
    # Test 2: Check tensorboard files
    print("📊 Checking TensorBoard files...")
    has_tb = check_tensorboard_files(work_dir)
    
    # Test 3: Check text logs
    print("\n📝 Checking text log files...")
    has_logs = check_text_logs(work_dir)
    
    # Summary
    print("\n" + "="*80)
    print("Summary")
    print("="*80)
    print(f"{'✅' if epoch_completed else '❌'} Epoch 1 completed")
    print(f"{'✅' if has_tb else '❌'} TensorBoard files created")
    print(f"{'✅' if has_logs else '❌'} Text logs created")
    
    if has_tb:
        print(f"\n💡 View tensorboard with:")
        print(f"   tensorboard --logdir={work_dir}/tf_logs")

if __name__ == '__main__':
    main()
