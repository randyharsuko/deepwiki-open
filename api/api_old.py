import os
import logging
import re
from urllib.parse import urlparse, quote
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from typing import List, Optional, Dict, Any, Literal, Tuple
import json
from datetime import datetime
from pydantic import BaseModel, Field
import google.generativeai as genai
import asyncio
import httpx
from xml.etree import ElementTree as ET
import websockets

# Configure logging
from api.logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)


# Initialize FastAPI app
app = FastAPI(
    title="Streaming API",
    description="API for streaming chat completions"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Helper function to get adalflow root path
def get_adalflow_default_root_path():
    return os.path.expanduser(os.path.join("~", ".adalflow"))

# --- Pydantic Models ---
class WikiPage(BaseModel):
    """
    Model for a wiki page.
    """
    id: str
    title: str
    content: str
    filePaths: List[str]
    importance: str # Should ideally be Literal['high', 'medium', 'low']
    relatedPages: List[str]

class ProcessedProjectEntry(BaseModel):
    id: str  # Filename
    owner: str
    repo: str
    name: str  # owner/repo
    repo_type: str # Renamed from type to repo_type for clarity with existing models
    submittedAt: int # Timestamp
    language: str # Extracted from filename

class RepoInfo(BaseModel):
    owner: str
    repo: str
    type: str
    token: Optional[str] = None
    localPath: Optional[str] = None
    repoUrl: Optional[str] = None


class WikiSection(BaseModel):
    """
    Model for the wiki sections.
    """
    id: str
    title: str
    pages: List[str]
    subsections: Optional[List[str]] = None


class WikiStructureModel(BaseModel):
    """
    Model for the overall wiki structure.
    """
    id: str
    title: str
    description: str
    pages: List[WikiPage]
    sections: Optional[List[WikiSection]] = None
    rootSections: Optional[List[str]] = None

class WikiCacheData(BaseModel):
    """
    Model for the data to be stored in the wiki cache.
    """
    wiki_structure: WikiStructureModel
    generated_pages: Dict[str, WikiPage]
    repo_url: Optional[str] = None  #compatible for old cache
    repo: Optional[RepoInfo] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    logs: Optional[List[str]] = None

class WikiCacheRequest(BaseModel):
    """
    Model for the request body when saving wiki cache.
    """
    repo: RepoInfo
    language: str
    wiki_structure: WikiStructureModel
    generated_pages: Dict[str, WikiPage]
    provider: str
    model: str

class WikiExportRequest(BaseModel):
    """
    Model for requesting a wiki export.
    """
    repo_url: str = Field(..., description="URL of the repository")
    pages: List[WikiPage] = Field(..., description="List of wiki pages to export")
    format: Literal["markdown", "json"] = Field(..., description="Export format (markdown or json)")

class WikiGenerationRequest(BaseModel):
    """
    Model for requesting a full wiki generation run.
    """
    repo_url: str = Field(..., description="Repository URL to analyze")
    model_provider: str = Field("google", description="Model provider (google, openai, ollama, etc.)")
    model_name: Optional[str] = Field(None, description="Specific model to use")
    force_regenerate: bool = Field(False, description="Regenerate even if cached data exists")
    token: Optional[str] = Field(None, description="Access token for private repositories")
    repo_type: Optional[str] = Field(None, description="Repository type override")
    language: Optional[str] = Field("en", description="Target language for wiki content")
    is_comprehensive: bool = Field(True, description="Whether to build a comprehensive wiki structure")
    excluded_dirs: Optional[str] = Field(None, description="Newline-separated directories to exclude")
    excluded_files: Optional[str] = Field(None, description="Newline-separated file globs to exclude")
    included_dirs: Optional[str] = Field(None, description="Newline-separated directories to include")
    included_files: Optional[str] = Field(None, description="Newline-separated files to include")
    custom_model: Optional[str] = Field(None, description="Custom model identifier")
    is_custom_model: bool = Field(False, description="Flag indicating if custom model should be used")
    verbose: bool = Field(False, description="Return verbose logs describing the generation workflow")

# --- Model Configuration Models ---
class Model(BaseModel):
    """
    Model for LLM model configuration
    """
    id: str = Field(..., description="Model identifier")
    name: str = Field(..., description="Display name for the model")

class Provider(BaseModel):
    """
    Model for LLM provider configuration
    """
    id: str = Field(..., description="Provider identifier")
    name: str = Field(..., description="Display name for the provider")
    models: List[Model] = Field(..., description="List of available models for this provider")
    supportsCustomModel: Optional[bool] = Field(False, description="Whether this provider supports custom models")

class ModelConfig(BaseModel):
    """
    Model for the entire model configuration
    """
    providers: List[Provider] = Field(..., description="List of available model providers")
    defaultProvider: str = Field(..., description="ID of the default provider")

class AuthorizationConfig(BaseModel):
    code: str = Field(..., description="Authorization code")

from api.config import configs, WIKI_AUTH_MODE, WIKI_AUTH_CODE

@app.get("/lang/config")
async def get_lang_config():
    return configs["lang_config"]

@app.get("/auth/status")
async def get_auth_status():
    """
    Check if authentication is required for the wiki.
    """
    return {"auth_required": WIKI_AUTH_MODE}

@app.post("/auth/validate")
async def validate_auth_code(request: AuthorizationConfig):
    """
    Check authorization code.
    """
    return {"success": WIKI_AUTH_CODE == request.code}

@app.get("/models/config", response_model=ModelConfig)
async def get_model_config():
    """
    Get available model providers and their models.

    This endpoint returns the configuration of available model providers and their
    respective models that can be used throughout the application.

    Returns:
        ModelConfig: A configuration object containing providers and their models
    """
    try:
        logger.info("Fetching model configurations")

        # Create providers from the config file
        providers = []
        default_provider = configs.get("default_provider", "google")

        # Add provider configuration based on config.py
        for provider_id, provider_config in configs["providers"].items():
            models = []
            # Add models from config
            for model_id in provider_config["models"].keys():
                # Get a more user-friendly display name if possible
                models.append(Model(id=model_id, name=model_id))

            # Add provider with its models
            providers.append(
                Provider(
                    id=provider_id,
                    name=f"{provider_id.capitalize()}",
                    supportsCustomModel=provider_config.get("supportsCustomModel", False),
                    models=models
                )
            )

        # Create and return the full configuration
        config = ModelConfig(
            providers=providers,
            defaultProvider=default_provider
        )
        return config

    except Exception as e:
        logger.error(f"Error creating model configuration: {str(e)}")
        # Return some default configuration in case of error
        return ModelConfig(
            providers=[
                Provider(
                    id="google",
                    name="Google",
                    supportsCustomModel=True,
                    models=[
                        Model(id="gemini-2.5-flash", name="Gemini 2.5 Flash")
                    ]
                )
            ],
            defaultProvider="google"
        )

@app.post("/export/wiki")
async def export_wiki(request: WikiExportRequest):
    """
    Export wiki content as Markdown or JSON.

    Args:
        request: The export request containing wiki pages and format

    Returns:
        A downloadable file in the requested format
    """
    try:
        logger.info(f"Exporting wiki for {request.repo_url} in {request.format} format")

        # Extract repository name from URL for the filename
        repo_parts = request.repo_url.rstrip('/').split('/')
        repo_name = repo_parts[-1] if len(repo_parts) > 0 else "wiki"

        # Get current timestamp for the filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        if request.format == "markdown":
            # Generate Markdown content
            content = generate_markdown_export(request.repo_url, request.pages)
            filename = f"{repo_name}_wiki_{timestamp}.md"
            media_type = "text/markdown"
        else:  # JSON format
            # Generate JSON content
            content = generate_json_export(request.repo_url, request.pages)
            filename = f"{repo_name}_wiki_{timestamp}.json"
            media_type = "application/json"

        # Create response with appropriate headers for file download
        response = Response(
            content=content,
            media_type=media_type,
            headers={
                "Content-Disposition": f"attachment; filename={filename}"
            }
        )

        return response

    except Exception as e:
        error_msg = f"Error exporting wiki: {str(e)}"
        logger.error(error_msg)
        raise HTTPException(status_code=500, detail=error_msg)

@app.get("/local_repo/structure")
async def get_local_repo_structure(path: str = Query(None, description="Path to local repository")):
    """Return the file tree and README content for a local repository."""
    if not path:
        return JSONResponse(
            status_code=400,
            content={"error": "No path provided. Please provide a 'path' query parameter."}
        )

    if not os.path.isdir(path):
        return JSONResponse(
            status_code=404,
            content={"error": f"Directory not found: {path}"}
        )

    try:
        logger.info(f"Processing local repository at: {path}")
        file_tree_lines = []
        readme_content = ""

        for root, dirs, files in os.walk(path):
            # Exclude hidden dirs/files and virtual envs
            dirs[:] = [d for d in dirs if not d.startswith('.') and d != '__pycache__' and d != 'node_modules' and d != '.venv']
            for file in files:
                if file.startswith('.') or file == '__init__.py' or file == '.DS_Store':
                    continue
                rel_dir = os.path.relpath(root, path)
                rel_file = os.path.join(rel_dir, file) if rel_dir != '.' else file
                file_tree_lines.append(rel_file)
                # Find README.md (case-insensitive)
                if file.lower() == 'readme.md' and not readme_content:
                    try:
                        with open(os.path.join(root, file), 'r', encoding='utf-8') as f:
                            readme_content = f.read()
                    except Exception as e:
                        logger.warning(f"Could not read README.md: {str(e)}")
                        readme_content = ""

        file_tree_str = '\n'.join(sorted(file_tree_lines))
        return {"file_tree": file_tree_str, "readme": readme_content}
    except Exception as e:
        logger.error(f"Error processing local repository: {str(e)}")
        return JSONResponse(
            status_code=500,
            content={"error": f"Error processing local repository: {str(e)}"}
        )

def generate_markdown_export(repo_url: str, pages: List[WikiPage]) -> str:
    """
    Generate Markdown export of wiki pages.

    Args:
        repo_url: The repository URL
        pages: List of wiki pages

    Returns:
        Markdown content as string
    """
    # Start with metadata
    markdown = f"# Wiki Documentation for {repo_url}\n\n"
    markdown += f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"

    # Add table of contents
    markdown += "## Table of Contents\n\n"
    for page in pages:
        markdown += f"- [{page.title}](#{page.id})\n"
    markdown += "\n"

    # Add each page
    for page in pages:
        markdown += f"<a id='{page.id}'></a>\n\n"
        markdown += f"## {page.title}\n\n"



        # Add related pages
        if page.relatedPages and len(page.relatedPages) > 0:
            markdown += "### Related Pages\n\n"
            related_titles = []
            for related_id in page.relatedPages:
                # Find the title of the related page
                related_page = next((p for p in pages if p.id == related_id), None)
                if related_page:
                    related_titles.append(f"[{related_page.title}](#{related_id})")

            if related_titles:
                markdown += "Related topics: " + ", ".join(related_titles) + "\n\n"

        # Add page content
        markdown += f"{page.content}\n\n"
        markdown += "---\n\n"

    return markdown

def generate_json_export(repo_url: str, pages: List[WikiPage]) -> str:
    """
    Generate JSON export of wiki pages.

    Args:
        repo_url: The repository URL
        pages: List of wiki pages

    Returns:
        JSON content as string
    """
    # Create a dictionary with metadata and pages
    export_data = {
        "metadata": {
            "repository": repo_url,
            "generated_at": datetime.now().isoformat(),
            "page_count": len(pages)
        },
        "pages": [page.model_dump() for page in pages]
    }

    # Convert to JSON string with pretty formatting
    return json.dumps(export_data, indent=2)

# Import the simplified chat implementation
from api.simple_chat import chat_completions_stream
from api.websocket_wiki import handle_websocket_chat

# Add the chat_completions_stream endpoint to the main app
app.add_api_route("/chat/completions/stream", chat_completions_stream, methods=["POST"])

# Add the WebSocket endpoint
app.add_websocket_route("/ws/chat", handle_websocket_chat)

# --- Wiki Cache Helper Functions ---

WIKI_CACHE_DIR = os.path.join(get_adalflow_default_root_path(), "wikicache")
os.makedirs(WIKI_CACHE_DIR, exist_ok=True)

def get_wiki_cache_path(owner: str, repo: str, repo_type: str, language: str) -> str:
    """Generates the file path for a given wiki cache."""
    filename = f"deepwiki_cache_{repo_type}_{owner}_{repo}_{language}.json"
    return os.path.join(WIKI_CACHE_DIR, filename)

async def read_wiki_cache(owner: str, repo: str, repo_type: str, language: str) -> Optional[WikiCacheData]:
    """Reads wiki cache data from the file system."""
    cache_path = get_wiki_cache_path(owner, repo, repo_type, language)
    if os.path.exists(cache_path):
        try:
            with open(cache_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return WikiCacheData(**data)
        except Exception as e:
            logger.error(f"Error reading wiki cache from {cache_path}: {e}")
            return None
    return None

async def save_wiki_cache(data: WikiCacheRequest) -> bool:
    """Saves wiki cache data to the file system."""
    cache_path = get_wiki_cache_path(data.repo.owner, data.repo.repo, data.repo.type, data.language)
    logger.info(f"Attempting to save wiki cache. Path: {cache_path}")
    try:
        payload = WikiCacheData(
            wiki_structure=data.wiki_structure,
            generated_pages=data.generated_pages,
            repo=data.repo,
            provider=data.provider,
            model=data.model
        )
        # Log size of data to be cached for debugging (avoid logging full content if large)
        try:
            payload_json = payload.model_dump_json()
            payload_size = len(payload_json.encode('utf-8'))
            logger.info(f"Payload prepared for caching. Size: {payload_size} bytes.")
        except Exception as ser_e:
            logger.warning(f"Could not serialize payload for size logging: {ser_e}")


        logger.info(f"Writing cache file to: {cache_path}")
        with open(cache_path, 'w', encoding='utf-8') as f:
            json.dump(payload.model_dump(), f, indent=2)
        logger.info(f"Wiki cache successfully saved to {cache_path}")
        return True
    except IOError as e:
        logger.error(f"IOError saving wiki cache to {cache_path}: {e.strerror} (errno: {e.errno})", exc_info=True)
        return False
    except Exception as e:
        logger.error(f"Unexpected error saving wiki cache to {cache_path}: {e}", exc_info=True)
        return False

# --- Wiki Generation Helper Functions ---

LANGUAGE_LABELS = {
    "en": "English",
    "ja": "Japanese (日本語)",
    "zh": "Mandarin Chinese (中文)",
    "zh-tw": "Traditional Chinese (繁體中文)",
    "es": "Spanish (Español)",
    "kr": "Korean (한국어)",
    "vi": "Vietnamese (Tiếng Việt)",
    "pt-br": "Brazilian Portuguese (Português Brasileiro)",
    "fr": "Français (French)",
    "ru": "Русский (Russian)"
}

def _get_language_label(language: str) -> str:
    return LANGUAGE_LABELS.get(language, "English")

def _clean_markdown_fences(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:markdown|xml)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"```$", "", cleaned).strip()
    return cleaned

def _detect_repo_type(repo_url: str, override: Optional[str] = None) -> str:
    if override:
        return override
    try:
        hostname = urlparse(repo_url).hostname or ""
    except Exception:
        hostname = ""
    hostname = hostname.lower()
    if "bitbucket" in hostname:
        return "bitbucket"
    if "gitlab" in hostname:
        return "gitlab"
    if "github" in hostname:
        return "github"
    return "github"

def _extract_owner_repo(repo_url: str) -> Tuple[str, str]:
    parsed = urlparse(repo_url)
    if not parsed.path:
        raise ValueError("Repository URL must include an owner and repository name")
    parts = [part for part in parsed.path.strip("/").split("/") if part]
    if len(parts) < 2:
        raise ValueError("Repository URL must include both owner and repository segments")
    owner = parts[0]
    repo = parts[-1].replace(".git", "")
    return owner, repo

def _get_github_api_base(repo_url: str) -> str:
    parsed = urlparse(repo_url)
    hostname = (parsed.hostname or "").lower()
    if hostname in ("github.com", ""):
        return "https://api.github.com"
    scheme = parsed.scheme or "https"
    return f"{scheme}://{parsed.hostname}/api/v3"

def _generate_file_url(repo_url: Optional[str], repo_type: str, default_branch: str, file_path: str) -> str:
    if not repo_url or repo_type == "local":
        return file_path
    base = repo_url.rstrip("/")
    if repo_type == "gitlab":
        return f"{base}/-/blob/{default_branch}/{file_path}"
    if repo_type == "bitbucket":
        return f"{base}/src/{default_branch}/{file_path}"
    return f"{base}/blob/{default_branch}/{file_path}"

def _build_language_instruction(language: str) -> str:
    label = _get_language_label(language)
    return label

async def _call_chat_endpoint(payload: Dict[str, Any]) -> str:
    server_base_url = os.environ.get("SERVER_BASE_URL", "http://localhost:8001").rstrip("/")

    # Attempt WebSocket call first (mirrors frontend behavior)
    ws_url = None
    if server_base_url.startswith("http://"):
        ws_url = "ws://" + server_base_url[len("http://"):] + "/ws/chat"
    elif server_base_url.startswith("https://"):
        ws_url = "wss://" + server_base_url[len("https://"):] + "/ws/chat"

    if ws_url:
        try:
            async with websockets.connect(ws_url, max_size=None, ping_interval=None, ping_timeout=None) as websocket:
                await websocket.send(json.dumps(payload))
                ws_chunks: List[str] = []
                async for message in websocket:
                    ws_chunks.append(message)
                if ws_chunks:
                    return "".join(ws_chunks)
        except Exception as ws_error:
            logger.warning(f"WebSocket chat failed ({ws_url}): {ws_error}. Falling back to HTTP.")

    # HTTP streaming fallback
    target_url = f"{server_base_url}/chat/completions/stream"
    async with httpx.AsyncClient(timeout=httpx.Timeout(None)) as client:
        try:
            async with client.stream("POST", target_url, json=payload) as response:
                if response.status_code >= 400:
                    error_body = await response.aread()
                    raise HTTPException(status_code=response.status_code, detail=error_body.decode("utf-8", errors="replace"))
                chunks: List[str] = []
                async for chunk in response.aiter_text():
                    chunks.append(chunk)
        except httpx.HTTPError as exc:
            logger.error(f"HTTP error when calling chat endpoint: {exc}")
            raise HTTPException(status_code=502, detail=f"Failed to reach chat endpoint: {exc}") from exc
    return "".join(chunks)

def _check_generation_errors(response_text: str):
    if "Error preparing retriever: Environment variable OPENAI_API_KEY must be set" in response_text:
        raise HTTPException(status_code=500, detail="OPENAI_API_KEY environment variable is not set. Please configure it before generating a wiki.")
    if "Ollama model" in response_text and "not found" in response_text:
        raise HTTPException(status_code=500, detail="The specified Ollama embedding model was not found. Please install the model locally or update the configuration.")

async def _fetch_github_structure(owner: str, repo: str, repo_url: str, token: Optional[str]) -> Tuple[str, str, str]:
    headers = {
        "Accept": "application/vnd.github.v3+json"
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    base_url = _get_github_api_base(repo_url)
    default_branch = "main"
    tree_data = None

    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0)) as client:
        try:
            repo_info = await client.get(f"{base_url}/repos/{owner}/{repo}", headers=headers)
            if repo_info.status_code == 200:
                repo_json = repo_info.json()
                default_branch = repo_json.get("default_branch") or "main"
        except httpx.HTTPError as exc:
            logger.warning(f"Unable to fetch repo info for default branch: {exc}")

        branches = []
        if default_branch:
            branches.append(default_branch)
        branches.extend(["main", "master"])
        seen = set()
        branches = [b for b in branches if not (b in seen or seen.add(b))]

        for branch in branches:
            try:
                response = await client.get(f"{base_url}/repos/{owner}/{repo}/git/trees/{branch}?recursive=1", headers=headers)
            except httpx.HTTPError as exc:
                logger.error(f"Error fetching GitHub tree for branch {branch}: {exc}")
                continue
            if response.status_code == 200:
                tree_data = response.json()
                default_branch = branch
                break
            else:
                logger.warning(f"GitHub tree request failed for {branch}: {response.status_code} {response.text}")

        if not tree_data or "tree" not in tree_data:
            raise HTTPException(status_code=500, detail="Could not fetch GitHub repository structure. Repository might be empty or inaccessible.")

        file_tree = "\n".join(item["path"] for item in tree_data["tree"] if item.get("type") == "blob")

        readme = ""
        readme_headers = headers.copy()
        readme_headers["Accept"] = "application/vnd.github.v3.raw"
        try:
            readme_resp = await client.get(f"{base_url}/repos/{owner}/{repo}/readme", headers=readme_headers)
            if readme_resp.status_code == 200:
                readme = readme_resp.text
        except httpx.HTTPError as exc:
            logger.warning(f"Unable to fetch GitHub README: {exc}")

    return file_tree, readme, default_branch or "main"

async def _fetch_gitlab_structure(owner: str, repo: str, repo_url: str, token: Optional[str]) -> Tuple[str, str, str]:
    parsed = urlparse(repo_url)
    domain = f"{parsed.scheme or 'https'}://{parsed.hostname or 'gitlab.com'}"
    project_path = parsed.path.strip("/").replace(".git", "")
    encoded_project_path = quote(project_path, safe="")
    headers = {}
    if token:
        headers["PRIVATE-TOKEN"] = token
    default_branch = "main"
    file_paths: List[str] = []

    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0)) as client:
        project_info_url = f"{domain}/api/v4/projects/{encoded_project_path}"
        project_resp = await client.get(project_info_url, headers=headers)
        if project_resp.status_code != 200:
            raise HTTPException(status_code=project_resp.status_code, detail=f"GitLab project info error: {project_resp.text}")
        project_info = project_resp.json()
        default_branch = project_info.get("default_branch") or "main"

        page = 1
        more_pages = True
        while more_pages:
            tree_url = f"{project_info_url}/repository/tree?recursive=true&per_page=100&page={page}"
            response = await client.get(tree_url, headers=headers)
            if response.status_code != 200:
                raise HTTPException(status_code=response.status_code, detail=f"Error fetching GitLab repository structure (page {page}): {response.text}")
            page_data = response.json()
            file_paths.extend(item["path"] for item in page_data if item.get("type") == "blob")
            next_page = response.headers.get("x-next-page")
            more_pages = bool(next_page)
            page = int(next_page) if next_page else page + 1

        readme = ""
        readme_url = f"{project_info_url}/repository/files/README.md/raw?ref={default_branch}"
        readme_resp = await client.get(readme_url, headers=headers)
        if readme_resp.status_code == 200:
            readme = readme_resp.text

    if not file_paths:
        raise HTTPException(status_code=500, detail="Could not fetch GitLab repository structure. Repository might be empty or inaccessible.")

    file_tree = "\n".join(file_paths)
    return file_tree, readme, default_branch or "main"

async def _fetch_bitbucket_structure(owner: str, repo: str, repo_url: str, token: Optional[str]) -> Tuple[str, str, str]:
    repo_path = urlparse(repo_url).path.strip("/").replace(".git", "")
    encoded_repo = quote(repo_path, safe="")
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    default_branch = ""

    async with httpx.AsyncClient(timeout=httpx.Timeout(60.0)) as client:
        project_info_url = f"https://api.bitbucket.org/2.0/repositories/{encoded_repo}"
        response = await client.get(project_info_url, headers=headers)
        if response.status_code != 200:
            raise HTTPException(status_code=response.status_code, detail=f"Bitbucket project info error: {response.text}")
        project_info = response.json()
        main_branch = project_info.get("mainbranch", {})
        default_branch = main_branch.get("name", "main")

        structure_url = f"https://api.bitbucket.org/2.0/repositories/{encoded_repo}/src/{default_branch}/?recursive=true&per_page=100"
        structure_resp = await client.get(structure_url, headers=headers)
        if structure_resp.status_code != 200:
            raise HTTPException(status_code=structure_resp.status_code, detail=f"Bitbucket file tree error: {structure_resp.text}")
        files_data = structure_resp.json()
        values = files_data.get("values", [])
        file_paths = [item["path"] for item in values if item.get("type") == "commit_file"]
        if not file_paths:
            raise HTTPException(status_code=500, detail="Could not fetch Bitbucket repository structure. Repository might be empty or inaccessible.")

        readme = ""
        readme_resp = await client.get(f"https://api.bitbucket.org/2.0/repositories/{encoded_repo}/src/{default_branch}/README.md", headers=headers)
        if readme_resp.status_code == 200:
            readme = readme_resp.text

    return "\n".join(file_paths), readme, default_branch or "main"

async def _fetch_repository_structure(repo_url: str, repo_type: str, owner: str, repo: str, token: Optional[str]) -> Tuple[str, str, str]:
    if repo_type == "gitlab":
        return await _fetch_gitlab_structure(owner, repo, repo_url, token)
    if repo_type == "bitbucket":
        return await _fetch_bitbucket_structure(owner, repo, repo_url, token)
    return await _fetch_github_structure(owner, repo, repo_url, token)

def _build_structure_prompt(owner: str, repo: str, file_tree: str, readme: str, language: str, is_comprehensive: bool) -> str:
    language_label = _build_language_instruction(language)
    if is_comprehensive:
        structure_section = """
Create a structured wiki with the following main sections:
- Overview (general information about the project)
- System Architecture (how the system is designed)
- Core Features (key functionality)
- Data Management/Flow: If applicable, how data is stored, processed, accessed, and managed (e.g., database schema, data pipelines, state management).
- Frontend Components (UI elements, if applicable.)
- Backend Systems (server-side components)
- Model Integration (AI model connections)
- Deployment/Infrastructure (how to deploy, what's the infrastructure like)
- Extensibility and Customization: If the project architecture supports it, explain how to extend or customize its functionality (e.g., plugins, theming, custom modules, hooks).

Each section should contain relevant pages. For example, the "Frontend Components" section might include pages for "Home Page", "Repository Wiki Page", "Ask Component", etc.

Return your analysis in the following XML format:

<wiki_structure>
  <title>[Overall title for the wiki]</title>
  <description>[Brief description of the repository]</description>
  <sections>
    <section id="section-1">
      <title>[Section title]</title>
      <pages>
        <page_ref>page-1</page_ref>
        <page_ref>page-2</page_ref>
      </pages>
      <subsections>
        <section_ref>section-2</section_ref>
      </subsections>
    </section>
  </sections>
  <pages>
    <page id="page-1">
      <title>[Page title]</title>
      <description>[Brief description of what this page will cover]</description>
      <importance>high|medium|low</importance>
      <relevant_files>
        <file_path>[Path to a relevant file]</file_path>
      </relevant_files>
      <related_pages>
        <related>page-2</related>
      </related_pages>
      <parent_section>section-1</parent_section>
    </page>
  </pages>
</wiki_structure>
"""
    else:
        structure_section = """
Return your analysis in the following XML format:

<wiki_structure>
  <title>[Overall title for the wiki]</title>
  <description>[Brief description of the repository]</description>
  <pages>
    <page id="page-1">
      <title>[Page title]</title>
      <description>[Brief description of what this page will cover]</description>
      <importance>high|medium|low</importance>
      <relevant_files>
        <file_path>[Path to a relevant file]</file_path>
      </relevant_files>
      <related_pages>
        <related>page-2</related>
      </related_pages>
    </page>
  </pages>
</wiki_structure>
"""

    pages_required = "8-12" if is_comprehensive else "4-6"
    return f"""Analyze this repository {owner}/{repo} and create a wiki structure for it.

1. The complete file tree of the project:
<file_tree>
{file_tree}
</file_tree>

2. The README file of the project:
<readme>
{readme}
</readme>

I want to create a wiki for this repository. Determine the most logical structure for a wiki based on the repository's content.

IMPORTANT: The wiki content will be generated in {language_label} language.

When designing the wiki structure, include pages that would benefit from visual diagrams, such as:
- Architecture overviews
- Data flow descriptions
- Component relationships
- Process workflows
- State machines
- Class hierarchies

{structure_section}

IMPORTANT FORMATTING INSTRUCTIONS:
- Return ONLY the valid XML structure specified above
- DO NOT wrap the XML in markdown code blocks (no ``` or ```xml)
- DO NOT include any explanation text before or after the XML
- Ensure the XML is properly formatted and valid
- Start directly with <wiki_structure> and end with </wiki_structure>

IMPORTANT:
1. Create {pages_required} pages that would make a {"comprehensive" if is_comprehensive else "concise"} wiki for this repository
2. Each page should focus on a specific aspect of the codebase (e.g., architecture, key features, setup)
3. The relevant_files should be actual files from the repository that would be used to generate that page
4. Return ONLY valid XML with the structure specified above, with no markdown code block delimiters"""

def _build_page_prompt(page: WikiPage, language: str, file_paths: List[str], repo_url: Optional[str], repo_type: str, default_branch: str) -> str:
    file_links = "\n".join(f"- [{path}]({_generate_file_url(repo_url, repo_type, default_branch, path)})" for path in file_paths)
    language_label = _build_language_instruction(language)
    return f"""You are an expert technical writer and software architect.
Your task is to generate a comprehensive and accurate technical wiki page in Markdown format about a specific feature, system, or module within a given software project.

You will be given:
1. The "[WIKI_PAGE_TOPIC]" for the page you need to create.
2. A list of "[RELEVANT_SOURCE_FILES]" from the project that you MUST use as the sole basis for the content. You have access to the full content of these files. You MUST use AT LEAST 5 relevant source files for comprehensive coverage - if fewer are provided, search for additional related files in the codebase.

CRITICAL STARTING INSTRUCTION:
The very first thing on the page MUST be a `<details>` block listing ALL the `[RELEVANT_SOURCE_FILES]` you used to generate the content. There MUST be AT LEAST 5 source files listed - if fewer were provided, you MUST find additional related files to include.
Format it exactly like this:
<details>
<summary>Relevant source files</summary>

Remember, do not provide any acknowledgements, disclaimers, apologies, or any other preface before the `<details>` block. JUST START with the `<details>` block.
The following files were used as context for generating this wiki page:

{file_links if file_links else "- No files were supplied, please search the repository for relevant files."}
<!-- Add additional relevant files if fewer than 5 were provided -->
</details>

Immediately after the `<details>` block, the main title of the page should be a H1 Markdown heading: `# {page.title}`.

Based ONLY on the content of the `[RELEVANT_SOURCE_FILES]`:

1.  **Introduction:** Start with a concise introduction (1-2 paragraphs) explaining the purpose, scope, and high-level overview of "{page.title}" within the context of the overall project. If relevant, and if information is available in the provided files, link to other potential wiki pages using the format `[Link Text](#page-anchor-or-id)`.

2.  **Detailed Sections:** Break down "{page.title}" into logical sections using H2 (`##`) and H3 (`###`) Markdown headings. For each section:
    *   Explain the architecture, components, data flow, or logic relevant to the section's focus, as evidenced in the source files.
    *   Identify key functions, classes, data structures, API endpoints, or configuration elements pertinent to that section.

3.  **Mermaid Diagrams:**
    *   EXTENSIVELY use Mermaid diagrams (e.g., `flowchart TD`, `sequenceDiagram`, `classDiagram`, `erDiagram`, `graph TD`) to visually represent architectures, flows, relationships, and schemas found in the source files.
    *   Ensure diagrams are accurate and directly derived from information in the `[RELEVANT_SOURCE_FILES]`.
    *   Provide a brief explanation before or after each diagram to give context.
    *   CRITICAL: All diagrams MUST follow strict vertical orientation and Mermaid syntax guidelines from the repository instructions.

4.  **Tables:** Use Markdown tables to summarize information such as features, APIs, configuration options, or data models.

5.  **Code Snippets (ENTIRELY OPTIONAL):** Include short, relevant code snippets directly from the `[RELEVANT_SOURCE_FILES]` to illustrate key implementation details if they add clarity.

6.  **Source Citations:** Every significant statement, diagram, or table must cite the exact source file and line numbers using format `Sources: [filename.ext:start_line-end_line]()`.

7.  **Technical Accuracy:** All information must be derived SOLELY from the `[RELEVANT_SOURCE_FILES]`. Do not infer beyond the provided code.

8.  **Clarity and Conciseness:** Use clear, professional, and concise technical language.

9.  **Conclusion/Summary:** End with a brief summary if appropriate for "{page.title}".

IMPORTANT: Generate the content in {language_label} language.

Remember:
- Ground every claim in the provided source files.
- Prioritize accuracy and direct representation of the code's functionality and structure.
- Structure the document logically for easy understanding by other developers.
"""

def _build_chat_payload(
    base_prompt: str,
    repo_url: str,
    repo_type: str,
    generation_request: WikiGenerationRequest,
    language: str
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "repo_url": repo_url,
        "type": repo_type,
        "messages": [{"role": "user", "content": base_prompt}]
    }
    if generation_request.token:
        payload["token"] = generation_request.token
    payload["provider"] = generation_request.model_provider
    if generation_request.model_name:
        payload["model"] = generation_request.model_name
    if generation_request.is_custom_model and generation_request.custom_model:
        payload["custom_model"] = generation_request.custom_model
    payload["language"] = language
    if generation_request.excluded_dirs:
        payload["excluded_dirs"] = generation_request.excluded_dirs
    if generation_request.excluded_files:
        payload["excluded_files"] = generation_request.excluded_files
    if generation_request.included_dirs:
        payload["included_dirs"] = generation_request.included_dirs
    if generation_request.included_files:
        payload["included_files"] = generation_request.included_files
    return payload

def _parse_wiki_structure_xml(xml_text: str, is_comprehensive: bool) -> Tuple[str, str, List[Dict[str, Any]], List[Dict[str, Any]], List[str]]:
    safe_text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", xml_text)
    try:
        root = ET.fromstring(safe_text)
    except ET.ParseError as exc:
        raise HTTPException(status_code=500, detail=f"Failed to parse wiki structure XML: {exc}") from exc

    title = root.findtext("title", default="")
    description = root.findtext("description", default="")
    pages: List[Dict[str, Any]] = []
    for page_el in root.findall(".//page"):
        page_id = page_el.get("id") or f"page-{len(pages) + 1}"
        title_text = (page_el.findtext("title") or "").strip()
        importance_text = (page_el.findtext("importance") or "medium").lower()
        if importance_text not in {"high", "medium", "low"}:
            importance_text = "medium"
        file_paths = [fp.text.strip() for fp in page_el.findall(".//file_path") if fp.text]
        related_pages = [rel.text.strip() for rel in page_el.findall(".//related") if rel.text]
        pages.append({
            "id": page_id,
            "title": title_text,
            "content": "",
            "filePaths": file_paths,
            "importance": importance_text,
            "relatedPages": related_pages
        })

    sections: List[Dict[str, Any]] = []
    root_sections: List[str] = []
    if is_comprehensive:
        section_elements = root.findall(".//section")
        referenced_sections = set()
        for section_el in section_elements:
            section_id = section_el.get("id") or f"section-{len(sections) + 1}"
            section_title = (section_el.findtext("title") or "").strip()
            page_refs = [ref.text.strip() for ref in section_el.findall(".//page_ref") if ref.text]
            subsection_refs = [ref.text.strip() for ref in section_el.findall(".//section_ref") if ref.text]
            sections.append({
                "id": section_id,
                "title": section_title,
                "pages": page_refs,
                "subsections": subsection_refs or None
            })
            referenced_sections.update(subsection_refs)
        root_sections = [section["id"] for section in sections if section["id"] not in referenced_sections]

    return title, description, pages, sections, root_sections

@app.post("/wiki/generate", response_model=WikiCacheData)
async def generate_wiki(request: WikiGenerationRequest):
    """
    Generate a wiki by orchestrating structure generation and per-page content creation.
    """
    if not request.repo_url:
        raise HTTPException(status_code=400, detail="repo_url is required")

    try:
        owner, repo = _extract_owner_repo(request.repo_url)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    repo_type = _detect_repo_type(request.repo_url, request.repo_type)
    language = request.language or configs["lang_config"]["default"]
    supported_langs = configs["lang_config"]["supported_languages"]
    if language not in supported_langs:
        language = configs["lang_config"]["default"]

    verbose_logs: List[str] = []
    context_prefix = f"[wiki:{owner}/{repo}] "

    def add_verbose_log(message: str):
        logger.info(message)
        if request.verbose:
            verbose_logs.append(message)
            try:
                print(f"{context_prefix}{message}", flush=True)
            except Exception:
                pass

    if not request.force_regenerate:
        cached = await read_wiki_cache(owner, repo, repo_type, language)
        if cached and cached.generated_pages:
            add_verbose_log("Returning cached wiki data without regeneration.")
            if request.verbose:
                cached.logs = verbose_logs
            return cached

    add_verbose_log(f"Generating wiki for {owner}/{repo} ({repo_type}) using provider={request.model_provider}.")
    file_tree, readme, default_branch = await _fetch_repository_structure(request.repo_url, repo_type, owner, repo, request.token)
    add_verbose_log(f"Fetched repository structure with default branch '{default_branch}'.")

    structure_prompt = _build_structure_prompt(owner, repo, file_tree, readme, language, request.is_comprehensive)
    structure_payload = _build_chat_payload(structure_prompt, request.repo_url, repo_type, request, language)
    structure_response = await _call_chat_endpoint(structure_payload)
    _check_generation_errors(structure_response)
    cleaned_structure = _clean_markdown_fences(structure_response)

    xml_match = re.search(r"<wiki_structure>[\s\S]*?</wiki_structure>", cleaned_structure, flags=re.IGNORECASE)
    if not xml_match:
        snippet = cleaned_structure.strip()
        if len(snippet) > 500:
            snippet = snippet[:500] + "..."
        add_verbose_log(f"Model response missing <wiki_structure>. Raw output snippet: {snippet or '<empty response>'}")
        raise HTTPException(
            status_code=500,
            detail=f"Model response did not include a <wiki_structure> block. Raw output (truncated to 500 chars): {snippet or '<empty response>'}"
        )

    title, description, pages_data, sections_data, root_sections = _parse_wiki_structure_xml(xml_match.group(0), request.is_comprehensive)
    if not pages_data:
        raise HTTPException(status_code=500, detail="Wiki structure response did not contain any pages.")

    wiki_pages = [WikiPage(**page) for page in pages_data]
    wiki_sections = [WikiSection(**section) for section in sections_data] if sections_data else []
    add_verbose_log(f"Generated wiki structure with {len(wiki_pages)} pages.")

    wiki_structure = WikiStructureModel(
        id="wiki",
        title=title,
        description=description,
        pages=wiki_pages,
        sections=wiki_sections,
        rootSections=root_sections
    )

    generated_pages: Dict[str, WikiPage] = {}
    for page in wiki_structure.pages:
        add_verbose_log(f"Generating content for page '{page.title}'.")
        page_prompt = _build_page_prompt(page, language, page.filePaths, request.repo_url, repo_type, default_branch)
        page_payload = _build_chat_payload(page_prompt, request.repo_url, repo_type, request, language)
        page_response = await _call_chat_endpoint(page_payload)
        _check_generation_errors(page_response)
        page_content = _clean_markdown_fences(page_response)
        generated_pages[page.id] = WikiPage(
            id=page.id,
            title=page.title,
            content=page_content,
            filePaths=page.filePaths,
            importance=page.importance,
            relatedPages=page.relatedPages
        )

    repo_info = RepoInfo(
        owner=owner,
        repo=repo,
        type=repo_type,
        token=request.token,
        localPath=None,
        repoUrl=request.repo_url
    )
    model_identifier = request.custom_model if request.is_custom_model and request.custom_model else (request.model_name or "")

    cache_request = WikiCacheRequest(
        repo=repo_info,
        language=language,
        wiki_structure=wiki_structure,
        generated_pages=generated_pages,
        provider=request.model_provider,
        model=model_identifier
    )
    await save_wiki_cache(cache_request)
    add_verbose_log("Wiki content cached successfully.")

    return WikiCacheData(
        wiki_structure=wiki_structure,
        generated_pages=generated_pages,
        repo_url=request.repo_url,
        repo=repo_info,
        provider=request.model_provider,
        model=model_identifier,
        logs=verbose_logs if request.verbose else None
    )

# --- Wiki Cache API Endpoints ---

@app.get("/api/wiki_cache", response_model=Optional[WikiCacheData])
async def get_cached_wiki(
    owner: str = Query(..., description="Repository owner"),
    repo: str = Query(..., description="Repository name"),
    repo_type: str = Query(..., description="Repository type (e.g., github, gitlab)"),
    language: str = Query(..., description="Language of the wiki content")
):
    """
    Retrieves cached wiki data (structure and generated pages) for a repository.
    """
    # Language validation
    supported_langs = configs["lang_config"]["supported_languages"]
    if not supported_langs.__contains__(language):
        language = configs["lang_config"]["default"]

    logger.info(f"Attempting to retrieve wiki cache for {owner}/{repo} ({repo_type}), lang: {language}")
    cached_data = await read_wiki_cache(owner, repo, repo_type, language)
    if cached_data:
        return cached_data
    else:
        # Return 200 with null body if not found, as frontend expects this behavior
        # Or, raise HTTPException(status_code=404, detail="Wiki cache not found") if preferred
        logger.info(f"Wiki cache not found for {owner}/{repo} ({repo_type}), lang: {language}")
        return None

@app.post("/api/wiki_cache")
async def store_wiki_cache(request_data: WikiCacheRequest):
    """
    Stores generated wiki data (structure and pages) to the server-side cache.
    """
    # Language validation
    supported_langs = configs["lang_config"]["supported_languages"]

    if not supported_langs.__contains__(request_data.language):
        request_data.language = configs["lang_config"]["default"]

    logger.info(f"Attempting to save wiki cache for {request_data.repo.owner}/{request_data.repo.repo} ({request_data.repo.type}), lang: {request_data.language}")
    success = await save_wiki_cache(request_data)
    if success:
        return {"message": "Wiki cache saved successfully"}
    else:
        raise HTTPException(status_code=500, detail="Failed to save wiki cache")

@app.delete("/api/wiki_cache")
async def delete_wiki_cache(
    owner: str = Query(..., description="Repository owner"),
    repo: str = Query(..., description="Repository name"),
    repo_type: str = Query(..., description="Repository type (e.g., github, gitlab)"),
    language: str = Query(..., description="Language of the wiki content"),
    authorization_code: Optional[str] = Query(None, description="Authorization code")
):
    """
    Deletes a specific wiki cache from the file system.
    """
    # Language validation
    supported_langs = configs["lang_config"]["supported_languages"]
    if not supported_langs.__contains__(language):
        raise HTTPException(status_code=400, detail="Language is not supported")

    if WIKI_AUTH_MODE:
        logger.info("check the authorization code")
        if not authorization_code or WIKI_AUTH_CODE != authorization_code:
            raise HTTPException(status_code=401, detail="Authorization code is invalid")

    logger.info(f"Attempting to delete wiki cache for {owner}/{repo} ({repo_type}), lang: {language}")
    cache_path = get_wiki_cache_path(owner, repo, repo_type, language)

    if os.path.exists(cache_path):
        try:
            os.remove(cache_path)
            logger.info(f"Successfully deleted wiki cache: {cache_path}")
            return {"message": f"Wiki cache for {owner}/{repo} ({language}) deleted successfully"}
        except Exception as e:
            logger.error(f"Error deleting wiki cache {cache_path}: {e}")
            raise HTTPException(status_code=500, detail=f"Failed to delete wiki cache: {str(e)}")
    else:
        logger.warning(f"Wiki cache not found, cannot delete: {cache_path}")
        raise HTTPException(status_code=404, detail="Wiki cache not found")

@app.get("/health")
async def health_check():
    """Health check endpoint for Docker and monitoring"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "service": "deepwiki-api"
    }

@app.get("/")
async def root():
    """Root endpoint to check if the API is running and list available endpoints dynamically."""
    # Collect routes dynamically from the FastAPI app
    endpoints = {}
    for route in app.routes:
        if hasattr(route, "methods") and hasattr(route, "path"):
            # Skip docs and static routes
            if route.path in ["/openapi.json", "/docs", "/redoc", "/favicon.ico"]:
                continue
            # Group endpoints by first path segment
            path_parts = route.path.strip("/").split("/")
            group = path_parts[0].capitalize() if path_parts[0] else "Root"
            method_list = list(route.methods - {"HEAD", "OPTIONS"})
            for method in method_list:
                endpoints.setdefault(group, []).append(f"{method} {route.path}")

    # Optionally, sort endpoints for readability
    for group in endpoints:
        endpoints[group].sort()

    return {
        "message": "Welcome to Streaming API",
        "version": "1.0.0",
        "endpoints": endpoints
    }

# --- Processed Projects Endpoint --- (New Endpoint)
@app.get("/api/processed_projects", response_model=List[ProcessedProjectEntry])
async def get_processed_projects():
    """
    Lists all processed projects found in the wiki cache directory.
    Projects are identified by files named like: deepwiki_cache_{repo_type}_{owner}_{repo}_{language}.json
    """
    project_entries: List[ProcessedProjectEntry] = []
    # WIKI_CACHE_DIR is already defined globally in the file

    try:
        if not os.path.exists(WIKI_CACHE_DIR):
            logger.info(f"Cache directory {WIKI_CACHE_DIR} not found. Returning empty list.")
            return []

        logger.info(f"Scanning for project cache files in: {WIKI_CACHE_DIR}")
        filenames = await asyncio.to_thread(os.listdir, WIKI_CACHE_DIR) # Use asyncio.to_thread for os.listdir

        for filename in filenames:
            if filename.startswith("deepwiki_cache_") and filename.endswith(".json"):
                file_path = os.path.join(WIKI_CACHE_DIR, filename)
                try:
                    stats = await asyncio.to_thread(os.stat, file_path) # Use asyncio.to_thread for os.stat
                    parts = filename.replace("deepwiki_cache_", "").replace(".json", "").split('_')

                    # Expecting repo_type_owner_repo_language
                    # Example: deepwiki_cache_github_AsyncFuncAI_deepwiki-open_en.json
                    # parts = [github, AsyncFuncAI, deepwiki-open, en]
                    if len(parts) >= 4:
                        repo_type = parts[0]
                        owner = parts[1]
                        language = parts[-1] # language is the last part
                        repo = "_".join(parts[2:-1]) # repo can contain underscores

                        project_entries.append(
                            ProcessedProjectEntry(
                                id=filename,
                                owner=owner,
                                repo=repo,
                                name=f"{owner}/{repo}",
                                repo_type=repo_type,
                                submittedAt=int(stats.st_mtime * 1000), # Convert to milliseconds
                                language=language
                            )
                        )
                    else:
                        logger.warning(f"Could not parse project details from filename: {filename}")
                except Exception as e:
                    logger.error(f"Error processing file {file_path}: {e}")
                    continue # Skip this file on error

        # Sort by most recent first
        project_entries.sort(key=lambda p: p.submittedAt, reverse=True)
        logger.info(f"Found {len(project_entries)} processed project entries.")
        return project_entries

    except Exception as e:
        logger.error(f"Error listing processed projects from {WIKI_CACHE_DIR}: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to list processed projects from server cache.")
