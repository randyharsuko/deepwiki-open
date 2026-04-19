from typing import Sequence, List
from tqdm import tqdm
import logging
import adalflow as adal
from adalflow.core.types import Document
from adalflow.core.component import DataComponent
import requests
import os
import tiktoken

# Configure logging
from api.logging_config import setup_logging

setup_logging()
logger = logging.getLogger(__name__)

class OllamaModelNotFoundError(Exception):
    """Custom exception for when Ollama model is not found"""
    pass

def check_ollama_model_exists(model_name: str, ollama_host: str = None) -> bool:
    """
    Check if an Ollama model exists before attempting to use it.
    
    Args:
        model_name: Name of the model to check
        ollama_host: Ollama host URL, defaults to localhost:11434
        
    Returns:
        bool: True if model exists, False otherwise
    """
    if ollama_host is None:
        ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    
    try:
        # Remove /api prefix if present and add it back
        if ollama_host.endswith('/api'):
            ollama_host = ollama_host[:-4]
        
        response = requests.get(f"{ollama_host}/api/tags", timeout=5)
        if response.status_code == 200:
            models_data = response.json()
            available_models = [model.get('name', '').split(':')[0] for model in models_data.get('models', [])]
            model_base_name = model_name.split(':')[0]  # Remove tag if present
            
            is_available = model_base_name in available_models
            if is_available:
                logger.info(f"Ollama model '{model_name}' is available")
            else:
                logger.warning(f"Ollama model '{model_name}' is not available. Available models: {available_models}")
            return is_available
        else:
            logger.warning(f"Could not check Ollama models, status code: {response.status_code}")
            return False
    except requests.exceptions.RequestException as e:
        logger.warning(f"Could not connect to Ollama to check models: {e}")
        return False
    except Exception as e:
        logger.warning(f"Error checking Ollama model availability: {e}")
        return False

class OllamaDocumentProcessor(DataComponent):
    """
    Process documents for Ollama embeddings by processing one document at a time.
    Adalflow Ollama Client does not support batch embedding, so we need to process each document individually.
    """
    def __init__(self, embedder: adal.Embedder, max_input_tokens: int = 8192, chunk_overlap_tokens: int = 100) -> None:
        super().__init__()
        self.embedder = embedder
        self.max_input_tokens = max(1, int(max_input_tokens))
        self.chunk_overlap_tokens = max(0, int(chunk_overlap_tokens))
        if self.chunk_overlap_tokens >= self.max_input_tokens:
            self.chunk_overlap_tokens = self.max_input_tokens - 1
        self.encoding = tiktoken.get_encoding("cl100k_base")

    def _count_tokens(self, text: str) -> int:
        try:
            return len(self.encoding.encode(text or ""))
        except Exception:
            return len(text or "") // 4

    def _split_to_safe_chunks(self, doc: Document) -> List[Document]:
        text = getattr(doc, "text", "") or ""
        token_ids = self.encoding.encode(text)
        if len(token_ids) <= self.max_input_tokens:
            meta = dict(getattr(doc, "meta_data", {}) or {})
            meta["chunk_tokens"] = len(token_ids)
            meta["token_count"] = len(token_ids)
            doc.meta_data = meta
            return [doc]

        chunk_docs: List[Document] = []
        step = max(1, self.max_input_tokens - self.chunk_overlap_tokens)
        base_meta = dict(getattr(doc, "meta_data", {}) or {})
        source_token_count = len(token_ids)
        parent_file_path = base_meta.get("parent_file_path") or base_meta.get("file_path")

        slices = []
        for start in range(0, source_token_count, step):
            end = min(start + self.max_input_tokens, source_token_count)
            if end <= start:
                continue
            slices.append((start, end))
            if end >= source_token_count:
                break

        for idx, (start, end) in enumerate(slices):
            chunk_text = self.encoding.decode(token_ids[start:end]).strip()
            if not chunk_text:
                continue
            chunk_meta = dict(base_meta)
            chunk_meta.setdefault("parent_file_path", parent_file_path)
            chunk_meta["source_token_count"] = source_token_count
            chunk_meta["chunk_index"] = idx
            chunk_meta["chunk_count"] = len(slices)
            chunk_meta["chunk_tokens"] = end - start
            chunk_meta["token_count"] = end - start
            chunk_docs.append(Document(text=chunk_text, meta_data=chunk_meta))

        return chunk_docs

    def __call__(self, documents: Sequence[Document]) -> Sequence[Document]:
        logger.info(f"Processing {len(documents)} documents individually for Ollama embeddings")

        successful_docs = []
        expected_embedding_size = None

        for i, doc in enumerate(tqdm(documents, desc="Processing documents for Ollama embeddings")):
            safe_docs = self._split_to_safe_chunks(doc)
            for safe_doc in safe_docs:
                file_path = getattr(safe_doc, 'meta_data', {}).get('file_path', f'document_{i}')
                chunk_tokens = self._count_tokens(getattr(safe_doc, "text", ""))

                if chunk_tokens > self.max_input_tokens:
                    logger.warning(
                        "Skipping document '%s' chunk because token count %s exceeds max_input_tokens=%s",
                        file_path,
                        chunk_tokens,
                        self.max_input_tokens,
                    )
                    continue

                try:
                    result = self.embedder(input=safe_doc.text)
                    if result.data and len(result.data) > 0:
                        embedding = result.data[0].embedding

                        # Validate embedding size consistency
                        if expected_embedding_size is None:
                            expected_embedding_size = len(embedding)
                            logger.info(f"Expected embedding size set to: {expected_embedding_size}")
                        elif len(embedding) != expected_embedding_size:
                            logger.warning(
                                "Document '%s' has inconsistent embedding size %s != %s, skipping",
                                file_path,
                                len(embedding),
                                expected_embedding_size,
                            )
                            continue

                        # Assign the embedding to the document
                        safe_doc.vector = embedding
                        successful_docs.append(safe_doc)
                    else:
                        logger.warning(f"Failed to get embedding for document '{file_path}', skipping")
                except Exception as e:
                    logger.error(f"Error processing document '{file_path}': {e}, skipping")

        logger.info(f"Successfully processed {len(successful_docs)} chunks/documents with consistent embeddings")
        return successful_docs
