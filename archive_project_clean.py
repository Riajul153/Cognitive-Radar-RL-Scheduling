import os
import shutil

src_dir = r"C:\Users\CSE1\Documents\antigravity\peaceful-fermi"
archive_dir = os.path.join(src_dir, "project_archive_clean")

# Remove if exists to start fresh
if os.path.exists(archive_dir):
    shutil.rmtree(archive_dir)

# Move the comprehensive journey to a safe place temporarily
old_archive = os.path.join(src_dir, "project_archive")
journey_file = os.path.join(old_archive, "COMPREHENSIVE_JOURNEY.md")
docs_dir = os.path.join(old_archive, "docs")

os.makedirs(archive_dir, exist_ok=True)

def ignore_patterns(path, names):
    ignored = set()
    for name in names:
        # Ignore models, checkpoints, pycache, .git, .env, and the archive folders themselves
        if name.startswith("models_") or name == "checkpoints" or name == "__pycache__" or name.startswith("."):
            ignored.add(name)
        elif "project_archive" in name:
            ignored.add(name)
        # Ignore any zip files (which are model checkpoints)
        elif name.endswith(".zip"):
            ignored.add(name)
    return ignored

# Only copy these specific directories
include_dirs = ["src", "scripts", "config", "dashboard", "paper"]

for item in include_dirs:
    s = os.path.join(src_dir, item)
    d = os.path.join(archive_dir, item)
    if os.path.exists(s):
        if os.path.isdir(s):
            shutil.copytree(s, d, ignore=ignore_patterns, dirs_exist_ok=True)
        else:
            shutil.copy2(s, d)

# Copy logs but rigorously filter out checkpoints and .zip files
for item in os.listdir(src_dir):
    if item.startswith("logs_") and os.path.isdir(os.path.join(src_dir, item)):
        shutil.copytree(os.path.join(src_dir, item), os.path.join(archive_dir, item), ignore=ignore_patterns, dirs_exist_ok=True)

# Copy over docs and journey file from the old archive
if os.path.exists(docs_dir):
    shutil.copytree(docs_dir, os.path.join(archive_dir, "docs"), dirs_exist_ok=True)
if os.path.exists(journey_file):
    shutil.copy2(journey_file, os.path.join(archive_dir, "COMPREHENSIVE_JOURNEY.md"))

print("Clean archiving complete!")
