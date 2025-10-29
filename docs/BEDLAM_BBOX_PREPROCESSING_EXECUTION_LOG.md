# BEDLAM双视角Bbox预处理 - 执行记录

## 📅 执行信息
- **执行日期**: 2025-10-21
- **执行状态**: ✅ 正在运行
- **进度**: 2% (584/31291 frames)
- **预计完成时间**: ~40分钟

## 🔧 修复的问题

### 1. MMDetection依赖安装
- **问题**: mmdet和mmcv未安装
- **解决**: 
  ```bash
  pip install mmengine openmim
  mim install "mmcv==2.1.0"
  pip install mmdet
  ```

### 2. NumPy版本冲突
- **问题**: mmcv需要numpy<2，opencv需要numpy>=2
- **解决**: 降级numpy到1.26.4（警告可以忽略）

### 3. MMDet配置文件路径
- **问题**: 配置文件不存在
- **解决**: 使用mmdet包内的配置
  ```python
  mmdet_config_dir = os.path.join(os.path.dirname(mmdet.__file__), '.mim', 'configs')
  det_config = os.path.join(mmdet_config_dir, 'faster_rcnn', 'faster-rcnn_r50_fpn_1x_coco.py')
  ```

### 4. MMDetection 3.x API变化
- **问题**: `inference_detector`返回`DetDataSample`对象而非数组
- **解决**: 更新`detect_person_bbox`函数以兼容新API
  ```python
  if hasattr(result, 'pred_instances'):
      # MMDet 3.x格式
      pred_instances = result.pred_instances
      labels = pred_instances.labels.cpu().numpy()
      scores = pred_instances.scores.cpu().numpy()
      bboxes = pred_instances.bboxes.cpu().numpy()
  ```

### 5. 检测器权重下载
- **问题**: Faster R-CNN权重文件缺失
- **解决**: 
  ```bash
  wget https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth
  ```

## 📊 当前执行参数

```bash
--pov_img_dir /home/boyang_intern/images/gendered_0_499/image_part1_0_499_pov
--third_img_dir /home/boyang_intern/images/gendered_0_499/image_part1_0_499_3rd_flat
--smplx_dir /home/boyang_intern/images/gendered_0_499/image_part1_0_499_gt_npz
--smplx_model_dir /home/boyang_intern/VR_fullbody/human_models/smplx
--output_pkl data/bedlam_dual/train_with_bbox.pkl
--conf_thr 0.5
--bbox_ratio 1.25
--visualize
--vis_output_dir ./bbox_visualizations
```

## 📈 性能指标
- **处理速度**: ~13 frames/second
- **数据集大小**: 31,291 frames (500 sequences)
- **GPU**: CUDA enabled
- **可视化**: 前100张图片

## 📁 输出文件

### 主要输出
- **PKL文件**: `data/bedlam_dual/train_with_bbox.pkl`
  - 每个数据项包含:
    - `bbox_3rd`: 处理后的bbox [x, y, w, h]
    - `bbox_3rd_raw`: 原始检测结果 [x1, y1, x2, y2, score]
    - `bbox_quality`: 质量分数 (0-1)
    - `smplx_params`: SMPLX参数
    - `mo2cap2_local_joints`: (15, 3) 3D关节
    - `renderpeople_local_joints`: (55, 3) 3D关节

### 可视化输出
- **目录**: `./bbox_visualizations/`
- **内容**: 前100张图片的bbox可视化
  - 红色框: 原始检测结果
  - 绿色框: 处理后的bbox

## 🔍 数据统计（已扫描）
- **POV图片**: 31,291张
- **3rd图片**: 31,291张
- **匹配对**: 31,291对
- **序列数**: 500个
- **SMPLX标注**: 500个序列NPZ文件

## ⏱️ 预计时间线
- **开始时间**: ~03:25
- **当前进度**: 2% (584/31291)
- **预计完成**: ~04:05 (约40分钟)

## 📝 下一步

完成后需要：
1. ✅ 验证PKL文件完整性
   ```bash
   python scripts/dataset_preprocess/verify_bedlam_dual_with_bbox_pkl.py \
       --pkl_file data/bedlam_dual/train_with_bbox.pkl \
       --img_pov_dir /home/boyang_intern/images/gendered_0_499/image_part1_0_499_pov \
       --img_3rd_dir /home/boyang_intern/images/gendered_0_499/image_part1_0_499_3rd_flat \
       --visualize
   ```

2. ✅ 检查bbox可视化结果
   ```bash
   ls -lh bbox_visualizations/ | head -10
   ```

3. ✅ 查看bbox质量统计

4. ✅ 更新训练配置使用新PKL文件

## 💡 注意事项

1. **检测失败处理**: 如果检测失败，会使用整图作为fallback
2. **Bbox质量评估**: 基于尺寸、面积比例和位置中心性
3. **可视化限制**: 只生成前100张图片的可视化（节省空间）
4. **NumPy警告**: 可以安全忽略，不影响功能

## 🐛 已知问题

1. **NumPy版本警告**: mmcv和opencv对numpy版本要求冲突，但不影响运行
2. **处理速度**: ~13 fps，对于大数据集需要较长时间

---

**记录者**: GitHub Copilot  
**最后更新**: 2025-10-21 03:30
