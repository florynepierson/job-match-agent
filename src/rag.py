"""
RAG layer: indexes the CV into a Chroma vector store,
exposes a retriever for the agent to call.
"""

from pathlib import Path
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


CV_PATH = Path(__file__).parent.parent / "data" / "cv.txt"
CHROMA_DIR = Path(__file__).parent.parent / ".chroma"


def build_retriever(force_rebuild: bool = False):
    """Build or load the Chroma vector store from the CV."""
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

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

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        chunks = splitter.split_documents(docs)

        store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=str(CHROMA_DIR),
        )

    return store.as_retriever(search_kwargs={"k": 5})
