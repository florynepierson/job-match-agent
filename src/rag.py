"""
RAG layer: indexes the CV into a Chroma vector store,
exposes a retriever for the agent to call.
"""

from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction


CV_PATH = Path(__file__).parent.parent / "data" / "cv.txt"
CHROMA_DIR = Path(__file__).parent.parent / ".chroma"

_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)


class _ChromaDefaultEmbeddings(Embeddings):
    """Thin LangChain wrapper around chromadb's built-in ONNX embeddings."""

    def __init__(self):
        self._fn = DefaultEmbeddingFunction()

    def embed_documents(self, texts):
        return self._fn(texts)

    def embed_query(self, text):
        return self._fn([text])[0]


def _get_embeddings():
    return _ChromaDefaultEmbeddings()


def build_retriever(force_rebuild: bool = False):
    """Build or load the Chroma vector store from the default cv.txt."""
    embeddings = _get_embeddings()

    if CHROMA_DIR.exists() and not force_rebuild:
        store = Chroma(
            persist_directory=str(CHROMA_DIR),
            embedding_function=embeddings,
        )
    else:
        if not CV_PATH.exists():
            raise FileNotFoundError(f"CV not found at {CV_PATH}. Add your CV as data/cv.txt")

        loader = TextLoader(str(CV_PATH))
        docs = loader.load()
        chunks = _splitter.split_documents(docs)

        store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=str(CHROMA_DIR),
        )

    return store.as_retriever(search_kwargs={"k": 5})


def build_retriever_from_text(text: str):
    """Build an in-memory Chroma retriever from raw CV text (for uploaded PDFs)."""
    embeddings = _get_embeddings()
    docs = [Document(page_content=text)]
    chunks = _splitter.split_documents(docs)
    store = Chroma.from_documents(documents=chunks, embedding=embeddings)
    return store.as_retriever(search_kwargs={"k": 5})
