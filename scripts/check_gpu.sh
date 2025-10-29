#!/bin/bash
# GPU监控脚本 - 检查GPU是否空闲

echo "=========================================="
echo "GPU 空闲检测器"
echo "时间: $(date '+%Y-%m-%d %H:%M:%S')"
echo "=========================================="
echo ""

# 定义空闲阈值
MEM_THRESHOLD=1000  # MB，低于此值认为空闲
GPU_UTIL_THRESHOLD=10  # %，低于此值认为空闲

free_gpus=()
busy_gpus=()

for gpu in 0 1 2 3 4 5; do
    # 获取GPU显存使用和利用率
    mem_used=$(nvidia-smi -i $gpu --query-gpu=memory.used --format=csv,noheader,nounits)
    gpu_util=$(nvidia-smi -i $gpu --query-gpu=utilization.gpu --format=csv,noheader,nounits)
    
    # 检查是否有进程
    pid_count=$(nvidia-smi -i $gpu --query-compute-apps=pid --format=csv,noheader | wc -l)
    
    echo "GPU $gpu:"
    echo "  显存使用: ${mem_used} MB"
    echo "  GPU利用率: ${gpu_util}%"
    echo "  进程数: $pid_count"
    
    if [ "$mem_used" -lt "$MEM_THRESHOLD" ] && [ "$gpu_util" -lt "$GPU_UTIL_THRESHOLD" ] && [ "$pid_count" -eq 0 ]; then
        echo "  状态: ✅ 空闲"
        free_gpus+=($gpu)
    else
        echo "  状态: 🔴 占用中"
        busy_gpus+=($gpu)
        
        # 显示占用者信息
        nvidia-smi -i $gpu --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | while read line; do
            if [ ! -z "$line" ]; then
                pid=$(echo $line | cut -d',' -f1)
                mem=$(echo $line | cut -d',' -f2)
                user=$(ps -p $pid -o user= 2>/dev/null)
                etime=$(ps -p $pid -o etime= 2>/dev/null)
                echo "    -> 用户: $user | PID: $pid | 显存: ${mem}MB | 运行: $etime"
            fi
        done
    fi
    echo ""
done

echo "=========================================="
echo "汇总:"
echo "  空闲GPU: ${#free_gpus[@]} 个 - [${free_gpus[*]}]"
echo "  占用GPU: ${#busy_gpus[@]} 个 - [${busy_gpus[*]}]"
echo "=========================================="

if [ ${#free_gpus[@]} -gt 0 ]; then
    echo ""
    echo "✅ 可以使用以下GPU:"
    for gpu in "${free_gpus[@]}"; do
        echo "   CUDA_VISIBLE_DEVICES=$gpu python your_script.py"
    done
else
    echo ""
    echo "❌ 当前没有空闲GPU，请稍后再试"
    echo ""
    echo "💡 建议:"
    echo "  1. 联系正在使用的用户协商时间"
    echo "  2. 设置定时检查: watch -n 60 ./check_gpu.sh"
    echo "  3. 降低batch_size减少显存需求"
fi
