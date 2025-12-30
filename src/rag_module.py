from langchain_community.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader
import os
import shutil
from dotenv import load_dotenv

# Load .env for models
load_dotenv()

class RAGSystem:
    def __init__(self, documents_path="../data/documents/", chroma_path="../chroma.db"):
        print("🔧 Initialisation RAGSystem...")
        embedding_model = os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model
        )
        self.vector_store = None
        self.documents_path = documents_path
        self.chroma_path = chroma_path
        
        # Vérifier si le dossier existe
        if not os.path.exists(documents_path):
            print(f"⚠️ Dossier '{documents_path}' non trouvé. Création...")
            os.makedirs(documents_path, exist_ok=True)
        
        # Vérifier si la base existe déjà
        self.check_existing_db()
    
    def check_existing_db(self):
        """Vérifie si une base ChromaDB existe déjà"""
        if os.path.exists(self.chroma_path) and os.listdir(self.chroma_path):
            print("📁 Base ChromaDB existante détectée...")
            try:
                self.vector_store = Chroma(
                    persist_directory=self.chroma_path,
                    embedding_function=self.embeddings
                )
                print("✅ Base de connaissances chargée depuis ChromaDB")
            except Exception as e:
                print(f"⚠️ Erreur chargement ChromaDB: {e}")
                self.vector_store = None
    
    def clear_database(self):
        """Nettoie la base de données"""
        if os.path.exists(self.chroma_path):
            print("🧹 Nettoyage de la base de données...")
            try:
                shutil.rmtree(self.chroma_path)
                self.vector_store = None
                print("✅ Base nettoyée")
                return True
            except Exception as e:
                print(f"❌ Erreur: {e}")
                return False
        return True
    
    def load_and_index_documents(self):
        """Charge et indexe les documents (skip if DB exists)"""
        if self.vector_store:
            print("📚 Base déjà chargée—skip indexation.")
            return True
        
        print("📚 Chargement des documents...")
        
        # Vérifier si des PDFs existent
        pdf_files = [f for f in os.listdir(self.documents_path) if f.lower().endswith('.pdf')]
        
        if not pdf_files:
            print("⚠️ Aucun fichier PDF trouvé dans le dossier")
            return False
        
        print(f"📄 PDFs trouvés: {pdf_files}")
        
        try:
            documents = []
            for pdf_file in pdf_files:
                pdf_path = os.path.join(self.documents_path, pdf_file)
                loader = PyPDFLoader(pdf_path)
                pdf_docs = loader.load()
                
                # Ajouter métadonnées
                for doc in pdf_docs:
                    doc.metadata["source"] = pdf_file
                    doc.metadata["page"] = doc.metadata.get("page", 0) + 1
                
                documents.extend(pdf_docs)
                print(f"   ✓ {pdf_file}: {len(pdf_docs)} pages")
            
            print(f"✅ Total: {len(documents)} pages chargées")
            
            if not documents:
                print("⚠️ Aucun contenu trouvé dans les PDFs")
                return False
            
            # Découpage des documents (smaller for better matching)
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=200,  # Small for relevance
                chunk_overlap=50
            )
            chunks = text_splitter.split_documents(documents)
            print(f"📝 {len(chunks)} chunks créés")
            
            # Création du vector store
            self.vector_store = Chroma.from_documents(
                chunks,
                self.embeddings,
                persist_directory=self.chroma_path
            )
            
            print(f"✅ Base créée avec {len(chunks)} chunks")
            return True
            
        except Exception as e:
            print(f"❌ Erreur indexation: {e}")
            return False
    
    def query(self, question, k=3):
        """Interroge la base de connaissances (raw context as answer—cited, no hang)"""
        print(f"🔍 Requête: '{question}'")
        
        if not self.vector_store:
            # Load existing if not initialized
            try:
                self.vector_store = Chroma(
                    persist_directory=self.chroma_path,
                    embedding_function=self.embeddings
                )
            except Exception as e:
                print(f"⚠️ Erreur chargement ChromaDB: {e}")
                return "⚠️ Base non initialisée. Indexez d'abord les documents.", []
        
        try:
            # Recherche avec score
            results = self.vector_store.similarity_search_with_score(question, k=k)
            
            if not results:
                return "Aucun document pertinent trouvé.", []
            
            print(f"📊 {len(results)} résultats trouvés:")
            for i, (doc, score) in enumerate(results):
                source = doc.metadata.get("source", "Inconnu")
                page = doc.metadata.get("page", "?")
                print(f"  {i+1}. 📄 {source} (page {page}) - Score: {score:.3f}")
            
            # Construction du contexte (short, cited)
            context_parts = []
            for i, (doc, score) in enumerate(results):
                source = doc.metadata.get("source", "Document")
                page = doc.metadata.get("page", "")
                snippet = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
                context_parts.append(f"**{source} (page {page}):** {snippet}")
            
            context = " ".join(context_parts)
            synthesis = f"Basé sur les documents: {context} (sources: manuel_entreprise.pdf et protocoles_techniques.pdf)"
            
            return synthesis, [doc for doc, _ in results]
            
        except Exception as e:
            print(f"❌ Erreur recherche: {e}")
            return f"Erreur lors de la recherche: {str(e)}", []
    
    def get_status(self):
        """Retourne l'état du système"""
        has_chroma = os.path.exists(self.chroma_path) and os.listdir(self.chroma_path)
        
        pdf_files = []
        if os.path.exists(self.documents_path):
            pdf_files = [f for f in os.listdir(self.documents_path) if f.lower().endswith('.pdf')]
        
        return {
            "initialized": self.vector_store is not None,
            "documents_path": self.documents_path,
            "pdf_count": len(pdf_files),
            "pdf_files": pdf_files,
            "chroma_db_exists": has_chroma
        }