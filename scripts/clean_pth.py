import os
import sys

def clean_pth_files(target_dir):
    target_dir = os.path.abspath(target_dir)
    
    if not os.path.exists(target_dir):
        print(f"❌ Directory not found: {target_dir}")
        return

    print(f"🔍 Scanning {target_dir} for .pth files...")

    pth_files = []
    for root, dirs, files in os.walk(target_dir):
        for file in files:
            if file.endswith(".pth"):
                pth_files.append(os.path.join(root, file))

    if not pth_files:
        print("✅ No .pth files found.")
        return

    print(f"⚠️  Found {len(pth_files)} .pth files:")
    for f in pth_files:
        print(f"   - {f}")

    print(f"\n⚠️  WARNING: This will permanently delete {len(pth_files)} files.")
    confirm = input("❓ Are you sure you want to continue? (y/n): ")
    
    if confirm.lower() == 'y':
        deleted_count = 0
        for f in pth_files:
            try:
                os.remove(f)
                # print(f"🗑️  Deleted: {f}")
                deleted_count += 1
            except Exception as e:
                print(f"❌ Error deleting {f}: {e}")
        print(f"\n✅ Cleanup complete. Deleted {deleted_count} files.")
    else:
        print("🚫 Operation cancelled.")

if __name__ == "__main__":
    # Default directory if not provided
    default_dir = "work_dirs/bedlam_dual_view_train"
    
    if len(sys.argv) > 1:
        target_dir = sys.argv[1]
    else:
        target_dir = default_dir
        
    clean_pth_files(target_dir)
