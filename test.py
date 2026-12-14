from huggingface_hub import HfApi, hf_hub_download
import json

repo = "yermandy/GenD_CLIP_L_14"
files = HfApi().list_repo_files(repo)
print("Files:", files)

for cfg_name in ("config.json", "adapter_config.json"):
    if cfg_name in files:
        p = hf_hub_download(repo, cfg_name)
        print(f"\n--- {cfg_name} ---")
        print(json.dumps(json.loads(open(p).read()), indent=2))
