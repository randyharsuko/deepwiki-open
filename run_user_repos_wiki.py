#!/usr/bin/env python3
import argparse
import os
import time
from typing import Dict, List

import requests
from dotenv import load_dotenv

load_dotenv()


def gh_headers(token: str) -> Dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "deepwiki-repo-runner",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def list_user_repos(
    session: requests.Session,
    username: str,
    headers: Dict[str, str],
    timeout: float,
    include_private: bool,
) -> List[dict]:
    repos: List[dict] = []
    page = 1
    per_page = 100

    while True:
        # Authenticated listing can include private repos available to the token.
        # We filter by owner.login so this still behaves as "repos of a user".
        if include_private:
            url = "https://api.github.com/user/repos"
            params = {
                "per_page": per_page,
                "page": page,
                "affiliation": "owner,collaborator,organization_member",
                "sort": "full_name",
            }
        else:
            url = f"https://api.github.com/users/{username}/repos"
            params = {
                "per_page": per_page,
                "page": page,
                "type": "owner",
                "sort": "full_name",
            }
        resp = session.get(url, headers=headers, params=params, timeout=timeout)
        # Some GitHub deployments reject certain query combinations for /user/repos.
        # Retry once with minimal pagination-only params.
        if include_private and resp.status_code == 422:
            fallback_params = {"per_page": per_page, "page": page}
            resp = session.get(
                url, headers=headers, params=fallback_params, timeout=timeout
            )
        resp.raise_for_status()
        data = resp.json()
        if not data:
            break

        if include_private:
            repos.extend(
                repo
                for repo in data
                if repo.get("owner", {}).get("login", "").lower() == username.lower()
            )
        else:
            repos.extend(data)
        page += 1

    return repos


def get_repo_tree_item_count(
    session: requests.Session,
    full_name: str,
    default_branch: str,
    headers: Dict[str, str],
    timeout: float,
) -> int:
    commit_url = f"https://api.github.com/repos/{full_name}/commits/{default_branch}"
    commit_resp = session.get(commit_url, headers=headers, timeout=timeout)
    commit_resp.raise_for_status()
    commit_data = commit_resp.json()
    commit_sha = commit_data["sha"]

    git_commit_url = f"https://api.github.com/repos/{full_name}/git/commits/{commit_sha}"
    git_commit_resp = session.get(git_commit_url, headers=headers, timeout=timeout)
    git_commit_resp.raise_for_status()
    git_commit_data = git_commit_resp.json()
    tree_sha = git_commit_data["tree"]["sha"]

    tree_url = f"https://api.github.com/repos/{full_name}/git/trees/{tree_sha}"
    tree_resp = session.get(
        tree_url,
        headers=headers,
        params={"recursive": "1"},
        timeout=timeout,
    )
    tree_resp.raise_for_status()
    tree_data = tree_resp.json()

    return len(tree_data.get("tree", []))


def generate_wiki_with_retry(
    session: requests.Session,
    api_url: str,
    payload: dict,
    timeout: float,
    max_retries: int,
    retry_sleep_sec: float,
) -> requests.Response:
    attempt = 0
    while True:
        attempt += 1
        response = session.post(api_url, json=payload, timeout=timeout)

        if response.status_code == 500 and attempt <= max_retries:
            print(
                f"  -> HTTP 500 (attempt {attempt}/{max_retries}). Retrying in {retry_sleep_sec:.1f}s..."
            )
            time.sleep(retry_sleep_sec)
            continue

        return response


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run wiki generation API for all repos of a GitHub user."
    )
    parser.add_argument("--user", required=True, help="GitHub username")
    parser.add_argument(
        "--wiki-api-url",
        default="http://localhost:8002/wiki/generate",
        help="DeepWiki API endpoint",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="HTTP timeout in seconds for GitHub and wiki API calls",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Retries when wiki API returns HTTP 500",
    )
    parser.add_argument(
        "--retry-sleep-sec",
        type=float,
        default=2.0,
        help="Sleep duration between retries on HTTP 500",
    )
    parser.add_argument(
        "--force-regenerate",
        action="store_true",
        help="Force regeneration for each repo",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Set verbose=True in wiki generation payload",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    token = (
        os.environ.get("GITHUB_TOKEN")
        or os.environ.get("GH_TOKEN")
        or os.environ.get("GITHUB_REPO_TOKEN", "")
    )
    provider = os.environ.get("DEEPWIKI_PROVIDER", "ollama")
    model = os.environ.get("DEEPWIKI_MODEL", "qwen3:1.7b")

    with requests.Session() as session:
        headers = gh_headers(token)

        if token:
            print("Using GitHub token from .env for authenticated repo listing (private repos enabled).")
        else:
            print("No GitHub token found in .env (checked GITHUB_TOKEN, GH_TOKEN, GITHUB_REPO_TOKEN).")
            print("Only public repositories may be listed.")

        print(f"Fetching repositories for user: {args.user}")
        repos = list_user_repos(
            session=session,
            username=args.user,
            headers=headers,
            timeout=args.timeout,
            include_private=bool(token),
        )

        if not repos:
            print("No repositories found.")
            return 0

        repo_queue = []
        print(f"Found {len(repos)} repositories. Building queue by tree item count...")

        for repo in repos:
            full_name = repo["full_name"]
            default_branch = repo.get("default_branch")
            if not default_branch:
                print(f"- Skipping {full_name}: missing default_branch")
                continue

            try:
                item_count = get_repo_tree_item_count(
                    session=session,
                    full_name=full_name,
                    default_branch=default_branch,
                    headers=headers,
                    timeout=args.timeout,
                )
                repo_queue.append((item_count, full_name))
                print(f"- {full_name}: {item_count} items")
            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else "?"
                print(f"- Skipping {full_name}: GitHub HTTP {status}")
            except requests.RequestException as exc:
                print(f"- Skipping {full_name}: request error ({exc})")

        repo_queue.sort(key=lambda item: (item[0], item[1]))

        print(f"\nStarting wiki generation for {len(repo_queue)} repos (smallest first)...")
        success = 0
        failed = 0

        for index, (item_count, full_name) in enumerate(repo_queue, start=1):
            repo_url = f"https://github.com/{full_name}"
            print(f"[{index}/{len(repo_queue)}] {full_name} ({item_count} items)")

            payload = {
                "repo_url": repo_url,
                "model_provider": provider,
                "model_name": model,
                "force_regenerate": args.force_regenerate,
                "verbose": args.verbose,
                "token": token,
            }

            try:
                response = generate_wiki_with_retry(
                    session=session,
                    api_url=args.wiki_api_url,
                    payload=payload,
                    timeout=args.timeout,
                    max_retries=args.max_retries,
                    retry_sleep_sec=args.retry_sleep_sec,
                )

                if response.status_code >= 400:
                    print(f"  -> Failed with HTTP {response.status_code}: {response.text[:300]}")
                    failed += 1
                    continue

                data = response.json()
                log_count = len(data.get("logs", [])) if isinstance(data, dict) else 0
                print(f"  -> Success (log entries: {log_count})")
                success += 1
            except requests.RequestException as exc:
                print(f"  -> Request failed: {exc}")
                failed += 1
            except ValueError:
                print("  -> Failed: non-JSON response from wiki API")
                failed += 1

        print("\nDone.")
        print(f"Success: {success}")
        print(f"Failed: {failed}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.")
        raise SystemExit(130)
