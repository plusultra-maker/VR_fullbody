# FOV 到 Equidistant 投影转换脚本使用说明

## 快速开始

在 tmux 中执行：

```bash
tmux new-session -d -s "conversion" \
  "bash /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/run_convert_all_fov_to_equidistant.sh"
```

或者直接运行：

```bash
bash /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/run_convert_all_fov_to_equidistant.sh
```

## 脚本参数

**JPG 质量**: 97（高质量，保持视觉效果）
**并行 Workers**: 16（充分利用 GPU 服务器的多核）
**输入数据集**: 
  - `rp_full_seq_1000/rp_seq_ego` (190,776 张)
  - `highbmi_5000/highbmi_image_ego` (190,345 张)

**总计**: 381,121 张图片

## 时间估算

- **预计转换时间**: ~20 分钟
- **有效速度**: 320 张/秒
- **单机器 ETA**: 00:20 时间

## 磁盘空间

| 项目 | 大小 | 说明 |
|------|------|------|
| 原始 PNG | ~372 GB | 两个数据集原始文件 |
| 转换后 JPG | ~63 GB | 质量 97 的 JPEG 格式 |
| **节省空间** | **~309 GB** | **83% 压缩** |

## 输出位置

转换后的图片将保存在：

1. `/home/boyang_intern/images/rp_full_seq_1000/rp_seq_ego_equidistant/`
2. `/home/boyang_intern/images/highbmi_5000/highbmi_image_ego_equidistant/`

## 监控转换进度

### 方法 1：查看 tmux 会话

```bash
# 列出所有 tmux 会话
tmux list-sessions

# 附加到转换会话
tmux attach-session -t conversion

# 分离会话（保持进程运行）
# 按 Ctrl+B，然后按 D
```

### 方法 2：直接查看输出文件数量

```bash
# 实时监控转换进度
watch -n 5 'echo "rp_seq_ego_equidistant: $(ls /home/boyang_intern/images/rp_full_seq_1000/rp_seq_ego_equidistant/ 2>/dev/null | wc -l)"; echo "highbmi_image_ego_equidistant: $(ls /home/boyang_intern/images/highbmi_5000/highbmi_image_ego_equidistant/ 2>/dev/null | wc -l)"'
```

### 方法 3：使用系统监控

```bash
# 查看磁盘使用和 I/O
iotop -o

# 查看 Python 进程
ps aux | grep convert_fov_to_equidistant
```

## 完成后的下一步

### 1. 验证转换效果

运行可视化验证（可选，用于检查转换质量）：

```bash
python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/verify_equidistant_conversion.py \
  --pkl /home/boyang_intern/VR_fullbody/data/bedlam_dual/annotations/bedlam_dual_rp_cropped_test_200_method_b.pkl \
  --fov_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_ego \
  --eq_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_ego_equidistant \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  --output_dir /home/boyang_intern/VR_fullbody/data/bedlam_dual/vis_equidistant_final \
  --num_samples 50
```

### 2. 更新预处理脚本

将投影计算改为使用简单的 Equidistant 公式：

在预处理脚本中使用：
```python
def project_fisheye_ego(joints_cam, img_w=1024, img_h=1024, f=326.0):
    """简单的 Equidistant 投影 - 可微分"""
    x = joints_cam[:, 0]
    y = joints_cam[:, 1]
    z = joints_cam[:, 2]
    
    r_3d = np.sqrt(x**2 + y**2 + z**2)
    theta = np.arccos(np.clip(z / np.maximum(r_3d, 1e-10), -1.0, 1.0))
    phi = np.arctan2(y, x)
    
    # Equidistant: r = f * theta (简单线性！)
    r_2d = f * theta
    
    cx, cy = img_w / 2.0, img_h / 2.0
    u = cx + r_2d * np.cos(phi)
    v = cy + r_2d * np.sin(phi)
    
    is_valid = (z > 1e-3) & (theta <= np.pi / 2)
    
    pixels = np.stack([u, v], axis=1)
    pixels[~is_valid] = [-1, -1]
    
    return pixels
```

### 3. 重新运行预处理管道

使用转换后的 Equidistant 图片重新进行数据预处理：

```bash
python /home/boyang_intern/VR_fullbody/scripts/dataset_preprocess/preprocess_bedlam_dual_with_bbox_with_dual_2D_crop.py \
  --pov_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_ego_equidistant \
  --third_img_dir /home/boyang_intern/images/rp_full_seq_1000/rp_seq_3rd_crop \
  --smplx_model_dir /home/boyang_intern/VR_fullbody/human_models \
  ...
```

## 注意事项

1. **磁盘空间**: 确保有足够的磁盘空间（需要额外 ~63 GB）
2. **I/O 强度**: 转换过程对磁盘 I/O 要求很高，避免同时进行其他磁盘密集操作
3. **中断处理**: 如果脚本中断，可以重新运行，会自动跳过已存在的文件
4. **质量设置**: JPG 质量 97 是推荐值，平衡了视觉质量和压缩率

## 故障排除

### 问题：脚本执行缓慢

**原因**: 磁盘 I/O 成为瓶颈

**解决方案**:
- 减少并行 workers（修改脚本中 `NUM_WORKERS=8`）
- 检查磁盘健康状态（`smartctl -a /dev/sda`）

### 问题：内存不足

**原因**: Worker 进程占用过多内存

**解决方案**:
- 减少 workers 数量
- 检查系统内存使用（`free -h`）

### 问题：输出目录权限错误

**原因**: 输出目录权限不足

**解决方案**:
```bash
# 修正目录权限
chmod 777 /home/boyang_intern/images/rp_full_seq_1000/
chmod 777 /home/boyang_intern/images/highbmi_5000/
```

## 相关文档

- [OMNICV_FOV_MODEL_ANALYSIS.md](../../../OMNICV_FOV_MODEL_ANALYSIS.md) - FOV 模型深度分析
- [convert_fov_to_equidistant.py](convert_fov_to_equidistant.py) - 转换脚本
- [verify_equidistant_conversion.py](verify_equidistant_conversion.py) - 验证脚本

## 支持

如有问题，请检查：
1. Python 环境是否正确激活
2. 输入目录是否存在且包含图片
3. 输出目录磁盘空间是否充足
4. 系统 I/O 和内存状态

