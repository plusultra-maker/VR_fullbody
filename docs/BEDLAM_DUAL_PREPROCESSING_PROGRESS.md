# BEDLAM Dual-View 数据预处理进度

**开始时间**: 2025-10-18  
**任务**: 生成双视角训练数据PKL文件

---

## 当前状态

✅ **预处理脚本运行中**
- 脚本: `scripts/dataset_preprocess/preprocess_bedlam_dual_data.py`
- 进度: 处理31,291对图像
- 速度: ~57 frames/sec
- 预计耗时: ~9分钟

---

## 预处理内容

### 输入数据
- **POV图片**: ~/images/gendered_0_499/image_part1_0_499_pov (31,291张)
- **3rd图片**: ~/images/gendered_0_499/image_part1_0_499_3rd_flat (31,291张)
- **SMPLX标注**: ~/images/gendered_0_499/image_part1_0_499_gt_npz (500个序列)

### 图片配对验证
✅ **完美匹配**
- POV图片: 31,291张
- 3rd图片: 31,291张
- 匹配对数: 31,291对
- POV专有: 0张
- 3rd专有: 0张

### SMPLX模型
✅ **已加载**
- Male模型: human_models/smplx/SMPLX_MALE.npz
- Female模型: human_models/smplx/SMPLX_FEMALE.npz
- ℹ️  不使用Neutral模型（所有数据都有性别标注）

---

## 输出格式

### PKL文件结构
```python
{
    'data_list': [
        {
            'pov_img_path': 'seq_000000_frame_0002_ego.png',
            '3rd_img_path': 'seq_000000_frame_0002_3rd.png',
            'depth_path': None,
            'seg_path': None,
            
            # SMPLX参数（训练目标）
            'smplx_params': {
                'body_pose': np.array(63,),       # float32
                'betas': np.array(10,),           # float32
                'global_orient': np.array(3,),    # float32
                'transl': np.array(3,),           # float32
                'left_hand_pose': np.array(45,),  # float32
                'right_hand_pose': np.array(45,), # float32
            },
            
            # 3D关节（评估用）
            'mo2cap2_local_joints': np.array(15, 3),      # float32
            'renderpeople_local_joints': np.array(55, 3), # float32
        },
        # ... 31,291个样本
    ]
}
```

### 输出文件
- 路径: `data/bedlam_dual/annotations/all_data.pkl`
- 预计大小: ~450-500 MB

---

## 下一步操作

预处理完成后执行：

### 1. 数据分割
```bash
python scripts/dataset_preprocess/split_bedlam_dual_dataset.py \
    --input_pkl data/bedlam_dual/annotations/all_data.pkl \
    --output_dir data/bedlam_dual/annotations \
    --train_ratio 0.8 \
    --val_ratio 0.1 \
    --test_ratio 0.1
```

**预期输出**:
- train.pkl: 25,032对 (80%)
- val.pkl: 3,129对 (10%)
- test.pkl: 3,130对 (10%)

### 2. 创建软链接
```bash
ln -s ~/images/gendered_0_499/image_part1_0_499_pov data/bedlam_dual/images_pov
ln -s ~/images/gendered_0_499/image_part1_0_499_3rd_flat data/bedlam_dual/images_3rd
```

### 3. 验证数据
```bash
python scripts/dataset_preprocess/verify_bedlam_dual_pkl.py \
    --pkl_file data/bedlam_dual/annotations/train.pkl
```

---

## 关键设计决策

### ✅ 已确认
1. **鱼眼畸变**: 两个视角都使用UndistortViT处理
2. **训练目标**: 直接预测SMPLX参数（端到端）
3. **模型架构**: Task Token方式融合双视角
4. **性别处理**: 只使用male/female模型（无neutral）

---

**最后更新**: 2025-10-18  
**状态**: 预处理运行中
