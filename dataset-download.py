import kagglehub
import shutil
import os

# 1. Download dataset (goes into kagglehub cache)
path = kagglehub.dataset_download("blastchar/telco-customer-churn")
print("KaggleHub Cache Path:", path)

# 2. Get current working project folder
project_folder = os.getcwd()
print("Project Folder:", project_folder)

# 3. Copy all downloaded files into your project folder
for file_name in os.listdir(path):
    src_file = os.path.join(path, file_name)
    dst_file = os.path.join(project_folder, file_name)

    # Copy (or overwrite if exists)
    shutil.copy2(src_file, dst_file)

print("✔ Dataset copied to:", project_folder)
