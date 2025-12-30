import os
from dotenv import load_dotenv
load_dotenv()  # Loads .env

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# Paths from .env
docs_dir = '../data/documents'
persist_dir = os.getenv('CHROMA_PERSIST_DIR', '../chroma.db')
embedding_model = os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')

# Load PDFs
docs = []
for pdf_file in ['manuel_entreprise.pdf', 'protocoles_techniques.pdf']:
    full_path = os.path.join(docs_dir, pdf_file)
    if os.path.exists(full_path):
        loader = PyPDFLoader(full_path)
        docs.extend(loader.load())
        print(f"Loaded {pdf_file}")
    else:
        print(f"Missing {full_path}—check data/documents!")

if not docs:
    print("No docs loaded—bailing.")
    exit(1)

# Split chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=20)
splits = splitter.split_documents(docs)
print(f"Split into {len(splits)} chunks")

# Embed & save
embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
vectorstore = Chroma.from_documents(
    documents=splits,
    embedding=embeddings,
    persist_directory=persist_dir
)
vectorstore.persist()
print(f"RAG ready! {len(splits)} chunks in {persist_dir}—test queries incoming!")