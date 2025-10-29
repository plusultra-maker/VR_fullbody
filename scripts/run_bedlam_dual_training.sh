#!/bin/bash
#
# BEDLAM Dual View Training Script
# 
# This script launches training for the dual-view pose estimation model.
# Based on the successful baseline training configuration.
#
# Usage:
#   bash scripts/run_bedlam_dual_training.sh [GPU_ID] [SESSION_NAME]
#
# Examples:
#   bash scripts/run_bedlam_dual_training.sh 5 bedlam_dual        # Single GPU #5
#   bash scripts/run_bedlam_dual_training.sh 0,1,2,3 bedlam_dual  # Multi-GPU
#

# ============================================================================
# Configuration
# ============================================================================

# GPU configuration
GPU_ID=${1:-5}              # Default to GPU #5 (like baseline)
SESSION_NAME=${2:-bedlam_dual_train}  # Tmux session name

# Training configuration
CONFIG_FILE="configs/egofullbody/bedlam_dual_view_train.py"
WORK_DIR="work_dirs/bedlam_dual_view_train"

# Environment
CONDA_ENV="VR_egowholemocap"

# ============================================================================
# Pre-flight Checks
# ============================================================================

echo "=========================================="
echo "BEDLAM Dual View Training"
echo "=========================================="
echo "Config:     $CONFIG_FILE"
echo "Work dir:   $WORK_DIR"
echo "GPU(s):     $GPU_ID"
echo "Session:    $SESSION_NAME"
echo "Conda env:  $CONDA_ENV"
echo "=========================================="

# Check if config exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo "❌ ERROR: Config file not found: $CONFIG_FILE"
    exit 1
fi

# Check if training data exists
TRAIN_PKL="data/bedlam_dual/annotations/train.pkl"
if [ ! -f "$TRAIN_PKL" ]; then
    echo "❌ ERROR: Training data not found: $TRAIN_PKL"
    echo "   Please preprocess data first!"
    exit 1
fi
echo "✅ Training data found: $TRAIN_PKL"

# Check if work_dir exists, create if not
if [ ! -d "$WORK_DIR" ]; then
    echo "📁 Creating work directory: $WORK_DIR"
    mkdir -p "$WORK_DIR"
fi

# Check if tmux session already exists
if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "⚠️  WARNING: Tmux session '$SESSION_NAME' already exists!"
    echo "    Attach with: tmux attach -t $SESSION_NAME"
    echo "    Or kill it with: tmux kill-session -t $SESSION_NAME"
    exit 1
fi

# Display GPU info
echo ""
echo "📊 GPU Information:"
nvidia-smi --query-gpu=index,name,memory.free --format=csv,noheader | grep -E "^($GPU_ID),"
echo ""

# ============================================================================
# Launch Training in Tmux
# ============================================================================

echo ""
echo "🚀 Launching training in tmux session: $SESSION_NAME"
echo ""

# Create new tmux session (detached)
tmux new-session -d -s "$SESSION_NAME"

# Navigate to project directory
tmux send-keys -t "$SESSION_NAME" "cd /home/boyang_intern/VR_fullbody" C-m

# Activate conda environment
tmux send-keys -t "$SESSION_NAME" "conda activate $CONDA_ENV" C-m

# Wait a bit for conda activation
sleep 1

# Launch training
tmux send-keys -t "$SESSION_NAME" \
    "CUDA_VISIBLE_DEVICES=$GPU_ID python tools/train.py $CONFIG_FILE --work-dir $WORK_DIR" C-m

# ============================================================================
# Post-launch Instructions
# ============================================================================

echo "✅ Training launched successfully!"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📊 Monitoring Commands:"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "1. Attach to tmux session:"
echo "   tmux attach -t $SESSION_NAME"
echo "   (Detach: Ctrl+B then D)"
echo ""
echo "2. View logs (without attaching):"
echo "   tmux capture-pane -t $SESSION_NAME -p | tail -30"
echo ""
echo "3. Monitor continuously:"
echo "   watch -n 5 'tmux capture-pane -t $SESSION_NAME -p | tail -30'"
echo ""
echo "4. Check GPU usage:"
echo "   watch -n 1 nvidia-smi"
echo ""
echo "5. View training log file:"
echo "   tail -f $WORK_DIR/*.log"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📈 TensorBoard Visualization:"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "Start TensorBoard:"
echo "   conda activate $CONDA_ENV"
echo "   tensorboard --logdir $WORK_DIR --port 6007 --bind_all"
echo ""
echo "Access TensorBoard:"
echo "   Local:  http://localhost:6007"
echo "   Remote: ssh -L 6007:localhost:6007 boyang_intern@taku-g1"
echo "           then open http://localhost:6007 in browser"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "📁 Output Files:"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "- Checkpoints:  $WORK_DIR/epoch_*.pth"
echo "- Best model:   $WORK_DIR/best_mpjpe_epoch_*.pth"
echo "- Latest:       $WORK_DIR/latest.pth"
echo "- Logs:         $WORK_DIR/*.log"
echo "- TensorBoard:  $WORK_DIR/events.out.tfevents.*"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "⚙️  Training Configuration:"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "- Total epochs:     60"
echo "- Batch size:       1 per GPU"
echo "- Learning rate:    1e-4"
echo "- Optimizer:        Adam"
echo "- LR decay:         Step (epochs 30, 50)"
echo "- Checkpoint:       Every 1 epoch"
echo "- Evaluation:       Every 1 epoch"
echo "- Metrics:          MPJPE, PA-MPJPE"
echo "- Log interval:     Every 50 iterations"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🛑 Stop Training:"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "1. Gracefully (recommended):"
echo "   tmux attach -t $SESSION_NAME"
echo "   Press Ctrl+C (training will save latest.pth)"
echo ""
echo "2. Force kill:"
echo "   tmux kill-session -t $SESSION_NAME"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""

# ============================================================================
# User Confirmation
# ============================================================================

read -p "🚀 Ready to start training? (y/n) " -n 1 -r
echo ""
if [[ ! $REPLY =~ ^[Yy]$ ]]; then
    echo "❌ Training cancelled."
    exit 0
fi

# ============================================================================
# Launch Training
# ============================================================================

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "        Starting Training..."
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "Command: bash tools/dist_train.sh $CONFIG_FILE $NUM_GPUS"
echo ""
echo "📝 Logs will be saved to: $WORK_DIR/*.log"
echo "💾 Checkpoints will be saved to: $WORK_DIR/*.pth"
echo "📊 Monitoring: https://wandb.ai (project: bedlam_dual_view)"
echo ""
echo "Press Ctrl+C to stop training (will save checkpoint)"
echo ""

# Create work directory if not exists
mkdir -p "$WORK_DIR"

# Launch distributed training
if [ $NUM_GPUS -gt 1 ]; then
    echo "🚀 Launching distributed training ($NUM_GPUS GPUs)..."
    bash tools/dist_train.sh "$CONFIG_FILE" "$NUM_GPUS"
else
    echo "🚀 Launching single GPU training..."
    python tools/train.py "$CONFIG_FILE"
fi

# ============================================================================
# Training Completed
# ============================================================================

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "        Training Completed!"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo ""
echo "📊 Check results in: $WORK_DIR"
echo "📈 View logs: cat $WORK_DIR/*.log"
echo "🏆 Best model: $WORK_DIR/best_mpjpe.pth"
echo ""
echo "Next steps:"
echo "1. Evaluate on test set:"
echo "   python tools/test.py $CONFIG_FILE $WORK_DIR/best_mpjpe.pth --eval mpjpe"
echo ""
echo "2. Visualize predictions:"
echo "   python demo/demo_whole_body_diffusion.py \\"
echo "       --config $CONFIG_FILE \\"
echo "       --checkpoint $WORK_DIR/best_mpjpe.pth \\"
echo "       --pov-img <pov_image.jpg> \\"
echo "       --third-img <third_image.jpg>"
echo ""
echo "🎉 Training complete! 🎉"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
