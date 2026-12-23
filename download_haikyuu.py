
from huggingface_hub import snapshot_download

repo_id = "BangumiBase/haikyuu"

local_folder = "haikyuu_dataset"

print("Starting Haikyuu dataset download...")
print("Repository size is approximately 33.7 GB.")
print("Make sure you have sufficient free disk space.")

path = snapshot_download(
    repo_id=repo_id,
    repo_type="dataset",
    local_dir=local_folder
)

print("\nDownload completed!")
print("Dataset location:", path)
