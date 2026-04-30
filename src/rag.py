from pathlib import Path

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores.faiss import FAISS
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv

load_dotenv()


KB_PATH = "knowledge_base"
VECTOR_PATH = "vector_store"


def load_knowledge_base():
    """Load all markdown files from knowledge base folder."""
    docs = []
    for file_path in Path(KB_PATH).glob("*.md"):
        loader = TextLoader(str(file_path), encoding="utf-8")
        docs.extend(loader.load())
    return docs


def build_vector_store():
    """Build and save local FAISS vector store."""
    docs = load_knowledge_base()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=120,
        chunk_overlap=20
    )
    split_docs = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(split_docs, embeddings)
    vectorstore.save_local(VECTOR_PATH)

    return vectorstore


def load_vector_store():
    """Load local FAISS vector store."""
    embeddings = OpenAIEmbeddings()
    return FAISS.load_local(
        VECTOR_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )


def retrieve_context(query: str, k: int = 3) -> str:
    """Retrieve context — returns graceful message if no knowledge base exists."""
    try:
        vectorstore = load_vector_store()
        docs = vectorstore.similarity_search(query, k=k)
        return "\n\n".join([doc.page_content for doc in docs])
    except Exception:
        return (
            "No knowledge base found for this dataset. "
            "To add one, create .md files in the knowledge_base/ folder "
            "and run build_vector_store.py."
        )