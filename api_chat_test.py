import json
import os
from typing import Any, Dict

import requests

from dotenv import load_dotenv

"""
Example client for /chat/completions/stream demonstrating multi-repo payloads.

Update the placeholder values (e.g., repo URLs, model names) as needed before running:
    python api_chat_test.py

Set CHAT_API_TOKEN / CHAT_REPO_TOKEN env vars if you need authentication.
"""

load_dotenv()

SERVER_BASE_URL = os.environ.get("CHAT_SERVER_BASE_URL", "http://localhost:8002")
ENDPOINT = f"{SERVER_BASE_URL}/chat/completions/stream"
DEFAULT_PROVIDER = os.environ.get("DEEPWIKI_PROVIDER", "google")
DEFAULT_MODEL = os.environ.get("DEEPWIKI_MODEL")  # defer to backend default if unset
DEFAULT_LANGUAGE = os.environ.get("CHAT_LANGUAGE", "en")
DEFAULT_REPO_TOKEN = os.environ.get("GITHUB_REPO_TOKEN")


def build_repo_target(repo_url: str, display_name: str = None, token: str = None) -> Dict[str, Any]:
    """Helper to construct a repo target entry for the multi-repo schema."""
    if not repo_url:
        raise ValueError("repo_url must be provided for every repo target")
    return {
        "repoUrl": repo_url,
        "type": "github",
        "displayName": display_name,
        # Repo-specific token takes precedence over the top-level token
        "token": token or DEFAULT_REPO_TOKEN,
        # Per-repo filters can be added below if desired:
        # "excludedDirs": "node_modules\n.venv",
        # "includedFiles": "README.md",
    }


def main():
    multi_repo_payload = {
        # omit repo_url to force the backend to use the repos[] array
        "repos": [
            build_repo_target(
                "https://github.com/AsyncFuncAI/deepwiki-open",
                display_name="DeepWiki"
            ),
            build_repo_target(
                "https://github.com/DeepWave-KAUST/VelocityGPT2",
                display_name="VelocityGPT2"
            ),
        ],
        "messages": [
            {
                "role": "user",
                "content": (
                    "Compare these repositories and tell me which one already has a training pipeline."
                ),
            }
        ],
        # filePath, excluded_dirs, etc., can still be set at the top level as defaults
        # "filePath": "README.md",
        "provider": DEFAULT_PROVIDER,
        "model": DEFAULT_MODEL,
        "language": DEFAULT_LANGUAGE,
        "token": DEFAULT_REPO_TOKEN,
        "type": "github",
    }

    print(f"POST {ENDPOINT}")
    print(json.dumps(multi_repo_payload, indent=2))

    with requests.post(ENDPOINT, json=multi_repo_payload, stream=True) as response:
        response.raise_for_status()
        print("\n--- Streaming response ---\n")
        for chunk in response.iter_content(chunk_size=None, decode_unicode=True):
            if chunk:
                print(chunk, end="", flush=True)

    print("\n\nDone.")


if __name__ == "__main__":
    main()
