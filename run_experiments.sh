#!/bin/bash

# ============================================================================
# 三个对比实验的训练脚本
# ============================================================================
# 
# 实验1 (GPU 0): SMPLX参数监督 (无3D joint loss)
#   - Loss权重: root=1.0, body=1.0, shape=0.1, hands=1.0, mo2cap2=0.0, wholebody=0.0
#   - 目的: 基准 - 测试纯参数回归
#
# 实验2 (GPU 1): 身体+形状+15关节 (mo2cap2)
#   - Loss权重: root=1.0, body=1.0, shape=0.1, hands=0.0, mo2cap2=1.0, wholebody=0.0
#   - 目的: 中等 - 添加关键关节约束
#
# 实验3 (GPU 2): 完整版 (手部+55关节)
#   - Loss权重: root=1.0, body=1.0, shape=0.1, hands=1.0, mo2cap2=0.0, wholebody=1.0
#   - 目的: 完整 - 所有信息融合
#
# ============================================================================

set -e

PROJECT_ROOT="/home/boyang_intern/VR_fullbody"
cd "$PROJECT_ROOT"

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}========== BEDLAM Dual-View 对比实验启动 ==========${NC}"
echo ""

# 检查配置文件
echo -e "${YELLOW}检查实验配置...${NC}"
CONFIG_DIR="configs/egofullbody"
for config in exp1_smplx_params_only exp2_body_shape_mo2cap2 exp3_full_body_hands_wholebody; do
    if [ ! -f "$CONFIG_DIR/${config}.py" ]; then
        echo -e "${RED}错误: 找不到配置文件 $CONFIG_DIR/${config}.py${NC}"
        exit 1
    fi
    echo -e "${GREEN}✓${NC} 找到: $config.py"
done

echo ""
echo -e "${BLUE}========== 启动实验 ==========${NC}"
echo ""

# 实验1: 只SMPLX参数 (GPU 0)
echo -e "${YELLOW}[实验1] SMPLX参数监督 (GPU 0)${NC}"
echo "Command: CUDA_VISIBLE_DEVICES=0 python tools/train.py configs/egofullbody/exp1_smplx_params_only.py"
CUDA_VISIBLE_DEVICES=0 python tools/train.py configs/egofullbody/exp1_smplx_params_only.py 2>&1 | tee exp1_training.log &
EXP1_PID=$!
echo -e "${GREEN}PID: $EXP1_PID${NC}"
echo ""

# 稍等一下，避免同时初始化造成的问题
sleep 5

# 实验2: 身体+形状+mo2cap2 (GPU 1)
echo -e "${YELLOW}[实验2] 身体+形状+mo2cap2关节 (GPU 1)${NC}"
echo "Command: CUDA_VISIBLE_DEVICES=1 python tools/train.py configs/egofullbody/exp2_body_shape_mo2cap2.py"
CUDA_VISIBLE_DEVICES=1 python tools/train.py configs/egofullbody/exp2_body_shape_mo2cap2.py 2>&1 | tee exp2_training.log &
EXP2_PID=$!
echo -e "${GREEN}PID: $EXP2_PID${NC}"
echo ""

# 稍等一下
sleep 5

# 实验3: 完整版 (GPU 2)
echo -e "${YELLOW}[实验3] 完整版(手部+55关节) (GPU 2)${NC}"
echo "Command: CUDA_VISIBLE_DEVICES=2 python tools/train.py configs/egofullbody/exp3_full_body_hands_wholebody.py"
CUDA_VISIBLE_DEVICES=2 python tools/train.py configs/egofullbody/exp3_full_body_hands_wholebody.py 2>&1 | tee exp3_training.log &
EXP3_PID=$!
echo -e "${GREEN}PID: $EXP3_PID${NC}"
echo ""

echo -e "${BLUE}========== 所有实验已启动 ==========${NC}"
echo ""
echo "实验进程:"
echo "  Exp1 PID: $EXP1_PID"
echo "  Exp2 PID: $EXP2_PID"
echo "  Exp3 PID: $EXP3_PID"
echo ""
echo "监控进度:"
echo "  • TensorBoard: tensorboard --logdir=./work_dirs --port=6006"
echo "  • 查看日志: tail -f exp{1,2,3}_training.log"
echo "  • 查看GPU: nvidia-smi -l 2"
echo ""
echo "等待所有实验完成..."
echo ""

# 等待所有进程完成
wait $EXP1_PID $EXP2_PID $EXP3_PID

echo -e "${GREEN}========== 所有实验完成! ==========${NC}"
echo ""
echo "结果保存位置:"
echo "  • Exp1: work_dirs/exp1_smplx_params_only/"
echo "  • Exp2: work_dirs/exp2_body_shape_mo2cap2/"
echo "  • Exp3: work_dirs/exp3_full_body_hands_wholebody/"
echo ""
echo "配置文件已复制到各work_dir目录:"
echo "  • TIMESTAMP_config.py"
echo ""
