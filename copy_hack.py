import os
import shutil
import timm.models

# Define source directory
source_dir = 'workspace/timm_vision_models'

# Define destination directory based on timm.models
destination_dir = os.path.dirname(timm.models.__file__)


print("This code will copy the contents of workspace/timm_vision_models to timm.models")
print(f'Current working directory: {os.getcwd()}')
print(f'Source directory: {source_dir}')
print(f'Destination directory: {destination_dir}')
input("Press Enter to continue...")

# Ensure the destination directory exists
if not os.path.exists(destination_dir):
    os.makedirs(destination_dir)

# List all files and subdirectories in the source directory
for item in os.listdir(source_dir):
    source_item = os.path.join(source_dir, item)
    destination_item = os.path.join(destination_dir, item)

    # Use shutil to copy the file or directory
    if os.path.isdir(source_item):
        shutil.copytree(source_item, destination_item)
    else:
        shutil.copy2(source_item, destination_item)

print(f'Copied contents from {source_dir} to {destination_dir}')
print("Done!")