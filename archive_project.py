import os
import shutil

src_dir = r"C:\Users\CSE1\Documents\antigravity\peaceful-fermi"
archive_dir = os.path.join(src_dir, "project_archive")
artifact_dir = r"C:\Users\CSE1\.gemini\antigravity\brain\edc2f192-ea6c-470f-8766-27bdf1a078db"

# Create archive directory
os.makedirs(archive_dir, exist_ok=True)
os.makedirs(os.path.join(archive_dir, "docs"), exist_ok=True)

# Copy workspace files
def ignore_patterns(path, names):
    ignored = set()
    for name in names:
        if name.startswith("models_") or name == "project_archive" or name == "__pycache__" or name.startswith("."):
            ignored.add(name)
    return ignored

for item in ["src", "scripts", "config", "dashboard", "paper"]:
    s = os.path.join(src_dir, item)
    d = os.path.join(archive_dir, item)
    if os.path.exists(s):
        if os.path.isdir(s):
            shutil.copytree(s, d, ignore=ignore_patterns, dirs_exist_ok=True)
        else:
            shutil.copy2(s, d)

# Copy logs
for item in os.listdir(src_dir):
    if item.startswith("logs_") and os.path.isdir(os.path.join(src_dir, item)):
        shutil.copytree(os.path.join(src_dir, item), os.path.join(archive_dir, item), ignore=ignore_patterns, dirs_exist_ok=True)

# Copy artifacts
for item in os.listdir(artifact_dir):
    if item.endswith(".md"):
        shutil.copy2(os.path.join(artifact_dir, item), os.path.join(archive_dir, "docs", item))
    elif item == "artifacts" and os.path.isdir(os.path.join(artifact_dir, item)):
        for sub_item in os.listdir(os.path.join(artifact_dir, item)):
            if sub_item.endswith(".md"):
                shutil.copy2(os.path.join(artifact_dir, item, sub_item), os.path.join(archive_dir, "docs", sub_item))

print("Archiving complete!")
