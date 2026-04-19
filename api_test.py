import requests
import json
from dotenv import load_dotenv
import os

load_dotenv()

response = requests.post("http://localhost:8002/wiki/generate", json={
    "repo_url": "https://github.com/DeepWave-KAUST/DeepWaveArena-site", 
    "model_provider": os.environ.get("DEEPWIKI_PROVIDER", "ollama"),
    "model_name": os.environ.get("DEEPWIKI_MODEL", "qwen3:1.7b"),
    "force_regenerate": False,
    "verbose": True,
    "token": os.environ.get("GITHUB_REPO_TOKEN", ""),
})

response.raise_for_status()
wiki_data = response.json()

# Save json
with open("wiki_output_test2.json", "w") as f:
    json.dump(wiki_data, f, indent=2)

print("Verbose logs from server:")
for step in wiki_data.get("logs", []):
    print(f" - {step}")