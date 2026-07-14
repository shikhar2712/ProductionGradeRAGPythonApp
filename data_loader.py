from pathlib import Path
from typing import List
import logging

from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# Embedding model + its dimensionality.
# Must match the Qdrant collection dimension (see vector_db.py / EMBED_DIM).
EMBED_MODEL = "text-embedding-3-large"
EMBED_DIM = 3072

# Chunking config
splitter = SentenceSplitter(chunk_size=1000, chunk_overlap=200)

# Reuse a single OpenAI client (reads OPENAI_API_KEY from the environment).
_openai_client = OpenAI()


def load_and_chunk_pdf(path: str) -> List[str]:
    """
    Load a PDF from disk and split it into text chunks.
    """
    docs = PDFReader().load_data(file=Path(path))
    texts = [d.text for d in docs if getattr(d, "text", None)]

    chunks: List[str] = []
    for t in texts:
        chunks.extend(splitter.split_text(t))

    return chunks


def embed_texts(texts: List[str]) -> List[List[float]]:
    """
    Embed a list of texts with OpenAI's ``text-embedding-3-large`` model.

    Returns one 3072-dimensional vector per input text, in the same order.
    """
    if not texts:
        return []

    resp = _openai_client.embeddings.create(model=EMBED_MODEL, input=texts)

    # The API preserves input order, but sort by index to be safe.
    vecs = [item.embedding for item in sorted(resp.data, key=lambda d: d.index)]

    logger.info("Embedded %d texts with %s", len(texts), EMBED_MODEL)
    return vecs
