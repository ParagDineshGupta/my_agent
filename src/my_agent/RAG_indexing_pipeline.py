from langchain_community.document_loaders import PyMuPDFLoader
from pathlib import Path
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from my_agent.utils import get_vector_store
import os

def run_indexing_pipeline():
    """
    This function runs the indexing pipeline for the RAG (Retrieval-Augmented Generation) system.
    It checks if the vector store directory exists, and if not, it creates it and indexes the documents.
    """
    if not os.path.exists("./chroma_db"):
        print("Creating ./chroma_db folder to store vector embeddings")
        # Resolves to the exact folder where this .py script is located
        script_dir = Path(__file__).resolve().parent
        pdf_path = script_dir / "Resume.pdf"

        loader = PyMuPDFLoader(str(pdf_path))
        docs = loader.load()                 # one Document per page

        # print(docs[0].page_content)          # text
        # print(docs[0].metadata)              # {'source': 'report.pdf', 'page': 0}


        # ---------- 1. INDEXING (done once, before the graph) ----------
        raw_text = """
        A is the owner of the company, B is the employee, C is the manager and D is the director.
        """

        splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
        raw_text_chunks = splitter.split_text(raw_text)                # cut text into pieces

        pdf_chunks = splitter.split_documents(docs)

        # vector_store = InMemoryVectorStore(embeddings)        # stores chunks + their vectors (Everything lives in computer's RAM)
        vector_store = get_vector_store()

        vector_store.add_texts(raw_text_chunks + [doc.page_content for doc in pdf_chunks])
        print("What those files are")

        print("chroma.sqlite3: stores the metadata, your chunk text, and collection info.")
        print("The folder with the long ID (39cb8584-...): the vector index for one collection (data_level0.bin, header.bin, length.bin, link_lists.bin are HNSW index files used for fast approximate similarity search).")
    else:
        print("Vector store already exists. Skipping indexing pipeline.")