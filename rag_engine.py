import os
import hashlib
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader, CSVLoader
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Absolute paths to ensure consistency inside Docker containers later
DATA_DIR = "./data"
CHROMA_DIR = "./chroma_db"

def get_embedding_model():
    """
    Initializes and caches the lightweight sentence transformer model on the CPU.
    Using a helper function ensures both ingestion and retrieval use identical settings.
    """
    return HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )

def build_or_refresh_vector_store(web_urls=None):
    """
    Scans local storage and crawls web resources, chunks text dynamically,
    and runs idempotent upserts into ChromaDB to avoid duplicating data.
    """
    all_documents = []

    # 1. Ingest Multi-Source Local Files
    if os.path.exists(DATA_DIR) and os.listdir(DATA_DIR):
        print("📄 Sifting through local data directory...")
        loaders = [
            ("*.txt", TextLoader),
            ("*.pdf", PyPDFLoader),
            ("*.csv", CSVLoader)
        ]
        for pattern, loader_cls in loaders:
            try:
                file_loader = DirectoryLoader(DATA_DIR, glob=pattern, loader_cls=loader_cls)
                all_documents.extend(file_loader.load())
            except Exception as e:
                print(f"⚠️ Warning: Encountered an issue reading {pattern} files: {e}")

    # 2. Ingest User-Driven Web Target Data
    if web_urls:
        for url in web_urls:
            if not url.strip():
                continue
            try:
                print(f"🌐 Scraping runtime web destination: {url.strip()}")
                web_loader = WebBaseLoader(url.strip())
                all_documents.extend(web_loader.load())
            except Exception as e:
                print(f"❌ Network scraping failed for target {url}: {e}")

    # Fallback exit condition if no content sources exist
    if not all_documents:
        print("ℹ️ Zero tracking documents processed. Falling back to existing directory index.")
        return get_existing_vector_store()

    # 3. Structural Chunk Slicing
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,       
        chunk_overlap=100,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(all_documents)
    print(f"✂️ Structural splitting complete: Generated {len(chunks)} text chunks.")

    embedding_model = get_embedding_model()

    # 4. Idempotent Upsert Management (Duplicate Prevention)
    if os.path.exists(CHROMA_DIR) and os.listdir(CHROMA_DIR):
        print("💾 Found existing database layer. Merging new vector elements incrementally...")
        vector_db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding_model)
        
        # Calculate unique MD5 hashes based strictly on content text string to prevent duplicates
        chunk_texts = [chunk.page_content for chunk in chunks]
        deterministic_ids = [hashlib.md5(text.encode('utf-8')).hexdigest() for text in chunk_texts]
        
        # Chroma natively ignores input documents if their mapped ID keys exist in the store
        vector_db.add_documents(documents=chunks, ids=deterministic_ids)
    else:
        print("📥 Initial deployment build. Establishing clean vector space collections...")
        vector_db = Chroma.from_documents(
            documents=chunks,
            embedding=embedding_model,
            persist_directory=CHROMA_DIR
        )

    print("🎯 Vector index sync successfully resolved.")
    return vector_db.as_retriever(search_kwargs={"k": 2})

def get_existing_vector_store():
    """
    Safe runtime mapping retriever loading. 
    Retrieves the top 2 elements to optimize processing on dual-core CPU architectures.
    """
    embedding_model = get_embedding_model()
    if os.path.exists(CHROMA_DIR) and os.listdir(CHROMA_DIR):
        vector_db = Chroma(persist_directory=CHROMA_DIR, embedding_function=embedding_model)
        return vector_db.as_retriever(search_kwargs={"k": 2})
    return None