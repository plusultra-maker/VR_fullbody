"""
测试 DataContainer 处理修复
"""
from mmcv.parallel import DataContainer

# 模拟 training 和 validation 时的 img_metas 格式
train_img_metas = [
    {'pov_image_file': 'file1.jpg', 'mo2cap2_local_joints': [1, 2, 3]},
    {'pov_image_file': 'file2.jpg', 'mo2cap2_local_joints': [4, 5, 6]},
]

val_img_metas = DataContainer(train_img_metas, cpu_only=True)

print("=" * 80)
print("Testing DataContainer handling")
print("=" * 80)

# 测试原来的代码（会失败）
print("\n1. Training mode (list):")
print(f"   Type: {type(train_img_metas)}")
print(f"   Iterable: {hasattr(train_img_metas, '__iter__')}")
try:
    for meta in train_img_metas:
        print(f"   ✅ Can iterate: {meta['pov_image_file']}")
        break
except Exception as e:
    print(f"   ❌ Cannot iterate: {e}")

print("\n2. Validation mode (DataContainer):")
print(f"   Type: {type(val_img_metas)}")
print(f"   Iterable: {hasattr(val_img_metas, '__iter__')}")
try:
    for meta in val_img_metas:
        print(f"   ❌ Should not iterate directly: {meta['pov_image_file']}")
        break
except Exception as e:
    print(f"   ✅ Expected error: {e}")

print("\n3. Fixed code (extract .data from DataContainer):")
img_metas = val_img_metas
if isinstance(img_metas, DataContainer):
    img_metas = img_metas.data
    print(f"   Extracted data, type: {type(img_metas)}")

try:
    for meta in img_metas:
        print(f"   ✅ Can iterate after extraction: {meta['pov_image_file']}")
        break
except Exception as e:
    print(f"   ❌ Still cannot iterate: {e}")

print("\n" + "=" * 80)
print("Test complete!")
print("=" * 80)
