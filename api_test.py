import requests

response = requests.post("http://localhost:8001/wiki/generate", json={
    "repo_url": "https://github.com/AsyncFuncAI/deepwiki-open", 
    "model_provider": "ollama",
    "model_name": "qwen3:1.7b",
    "force_regenerate": False,
    "verbose": True
})

response.raise_for_status()
wiki_data = response.json()

print("Verbose logs from server:")
for step in wiki_data.get("logs", []):
    print(f" - {step}")

breakpoint()
