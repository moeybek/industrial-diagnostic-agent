"""Knowledge base of technical documents (RAG).

Pipeline:  documents -> text extraction -> chunking -> embeddings -> ChromaDB

Build it once (needs the OpenAI key, costs well under $0.05):

    python -m diagnostic_agent.knowledge_base

Then the agent searches it with `search_documents()`.
"""

from bs4 import BeautifulSoup
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from diagnostic_agent import config

COLLECTION_NAME = "technical_documents"

# Readable titles and sources for the reference list in the report.
# Files that are not listed here still work; they get their file name as title.
KNOWN_DOCUMENTS = {
    "parker_hydraulic_power_units_installation_maintenance.pdf": (
        "Parker - Hydraulic Power Units: Installation & Maintenance Manual",
        "https://www.parker.com/content/dam/Parker-com/Literature/Hydraulic-Pump-Division/"
        "Power-Units-Files/hydraulic-power-units-installation-maintenance-manual.pdf",
    ),
    "parker_P1_PD_18cc-140cc_service_manual.pdf": (
        "Parker - P1/PD 18cc-140cc Pump Service Manual",
        "https://www.parker.com/content/dam/Parker-com/Literature/Hydraulic-Pump-Division/"
        "P1-PD-18cc-140cc-Service-Manual.pdf",
    ),
    "parker_HY13-1521_tandem_pump_service_manual.pdf": (
        "Parker - HY13-1521 Tandem Pump Service Manual",
        "https://www.parker.com/content/dam/Parker-com/Literature/Pump---Motor-Division/"
        "Service-Manuals/PDFs/HY13-1521-HP2-Tandem-Pump-Service-Manual-FINAL.pdf",
    ),
    "boschrexroth_failures_causes_and_advices.html": (
        "Bosch Rexroth - Failures: causes and advices",
        "https://www.boschrexroth.com/en/pl/service-and-support/service/repairs/"
        "failures-causes-and-advices/",
    ),
    "hydraulic_test_rig_description.md": (
        "Hydraulic test rig: system description",
        "docs/manuals/hydraulic_test_rig_description.md",
    ),
}


# ---------------------------------------------------------------------------
# Step 1: text extraction
# ---------------------------------------------------------------------------

def _metadata(path, page=None) -> dict:
    title, source = KNOWN_DOCUMENTS.get(path.name, (path.stem, path.name))
    metadata = {"file": path.name, "title": title, "source": source}
    if page is not None:
        metadata["page"] = page
    return metadata


def _read_pdf(path) -> list[Document]:
    """One Document per PDF page, so we always know the page number."""
    documents = []
    for page_number, page in enumerate(PdfReader(path).pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            documents.append(Document(page_content=text, metadata=_metadata(path, page_number)))
    return documents


def _read_html(path) -> list[Document]:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "noscript"]):
        tag.decompose()
    main = soup.find("main") or soup.body
    lines = [line.strip() for line in main.get_text("\n").splitlines() if line.strip()]
    return [Document(page_content="\n".join(lines), metadata=_metadata(path))]


def _read_text(path) -> list[Document]:
    return [Document(page_content=path.read_text(encoding="utf-8"), metadata=_metadata(path))]


def load_documents() -> list[Document]:
    readers = {".pdf": _read_pdf, ".html": _read_html, ".md": _read_text, ".txt": _read_text}
    documents = []
    for path in sorted(config.MANUALS_DIR.iterdir()):
        reader = readers.get(path.suffix.lower())
        if reader:
            documents.extend(reader(path))
    return documents


# ---------------------------------------------------------------------------
# Step 2: chunking
# ---------------------------------------------------------------------------

def split_documents(documents: list[Document]) -> list[Document]:
    """Cut documents into overlapping chunks of ~1000 characters.

    Each chunk keeps the metadata (title, page) of the page it came from.
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    return splitter.split_documents(documents)


# ---------------------------------------------------------------------------
# Steps 3 + 4: embeddings and vector database
# ---------------------------------------------------------------------------

def _vector_store() -> Chroma:
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=OpenAIEmbeddings(model=config.OPENAI_EMBEDDING_MODEL),
        persist_directory=str(config.VECTORSTORE_DIR),
    )


def build_knowledge_base() -> int:
    """(Re)build the vector database from all files in docs/manuals. Returns chunk count."""
    chunks = split_documents(load_documents())
    store = _vector_store()
    store.reset_collection()  # start fresh, so rebuilding never creates duplicates
    store.add_documents(chunks)
    return len(chunks)


def knowledge_base_exists() -> bool:
    return (config.VECTORSTORE_DIR / "chroma.sqlite3").exists()


# ---------------------------------------------------------------------------
# Search (used by the agent)
# ---------------------------------------------------------------------------

def search_documents(query: str, k: int = 4) -> dict:
    """The k chunks most similar in meaning to the query."""
    if not knowledge_base_exists():
        raise RuntimeError("Knowledge base not built yet. Run: python -m diagnostic_agent.knowledge_base")
    results = _vector_store().similarity_search(query, k=k)
    return {
        "query": query,
        "results": [
            {
                "document": doc.metadata["title"],
                "source": doc.metadata["source"],
                "page": doc.metadata.get("page"),
                "text": doc.page_content,
            }
            for doc in results
        ],
    }


if __name__ == "__main__":
    documents = load_documents()
    print(f"Loaded {len(documents)} pages/documents from {config.MANUALS_DIR}")
    for title in sorted({d.metadata['title'] for d in documents}):
        print("  -", title)
    if not config.openai_key_is_set():
        raise SystemExit("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
    print("Creating embeddings and storing them in ChromaDB ...")
    print(f"Done: {build_knowledge_base()} chunks stored in {config.VECTORSTORE_DIR}")
