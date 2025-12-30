import streamlit as st
import os
import sys
import pandas as pd
from dotenv import load_dotenv

# Load .env
load_dotenv()

# Ajouter le chemin src/
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from rag_module import RAGSystem
from agent_system import AIAgent
from fine_tuning import ModelFineTuner

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# Configuration
st.set_page_config(
    page_title="🤖 Platforme IA Générative",
    page_icon="🤖",
    layout="wide"
)

# Initialisation session_state
if "rag_system" not in st.session_state:
    st.session_state.rag_system = RAGSystem()
    st.session_state.agent = AIAgent(st.session_state.rag_system)
    st.session_state.fine_tuner = ModelFineTuner()
    st.session_state.messages = []
    st.session_state.fine_tuned_model = None

# Fix paths (relative to root)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS_DIR = os.path.join(PROJECT_ROOT, 'data', 'documents')
CHROMA_DIR = os.path.join(PROJECT_ROOT, 'chroma.db')
TRAINING_CSV = os.path.join(PROJECT_ROOT, 'data', 'training', 'questions_reponses.csv')

# Ajoute get_status() manquant à RAGSystem avec path fix
if not hasattr(st.session_state.rag_system, 'get_status'):
    def get_status(self):
        return {
            "initialized": self.vector_store is not None,
            "documents_path": DOCS_DIR,
            "pdf_count": len([f for f in os.listdir(DOCS_DIR) if f.lower().endswith('.pdf')]) if os.path.exists(DOCS_DIR) else 0,
            "pdf_files": [f for f in os.listdir(DOCS_DIR) if f.lower().endswith('.pdf')] if os.path.exists(DOCS_DIR) else [],
            "chroma_db_exists": os.path.exists(CHROMA_DIR)
        }
    
    st.session_state.rag_system.get_status = lambda: get_status(st.session_state.rag_system)

# Ajoute load_and_index_documents() manquant avec path fix
if not hasattr(st.session_state.rag_system, 'load_and_index_documents'):
    def load_and_index_documents(self):
        try:
            from langchain_community.document_loaders import PyPDFLoader
            from langchain_text_splitters import RecursiveCharacterTextSplitter
            from langchain_huggingface import HuggingFaceEmbeddings
            
            embedding_model = os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
            embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
            
            docs = []
            for pdf_file in ['manuel_entreprise.pdf', 'protocoles_techniques.pdf']:
                full_path = os.path.join(DOCS_DIR, pdf_file)
                if os.path.exists(full_path):
                    loader = PyPDFLoader(full_path)
                    docs.extend(loader.load())
                    print(f"Loaded {pdf_file}")
                else:
                    print(f"Missing {full_path}")
            
            if not docs:
                return False
            
            splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            splits = splitter.split_documents(docs)
            
            self.vector_store = Chroma.from_documents(
                documents=splits,
                embedding=embeddings,
                persist_directory=CHROMA_DIR
            )
            self.vector_store.persist()
            return True
        except Exception as e:
            print(f"Error indexing: {e}")
            return False
    
    st.session_state.rag_system.load_and_index_documents = lambda: load_and_index_documents(st.session_state.rag_system)

# Ajoute clear_database() manquant
if not hasattr(st.session_state.rag_system, 'clear_database'):
    import shutil
    def clear_database(self):
        if os.path.exists(CHROMA_DIR):
            shutil.rmtree(CHROMA_DIR)
            self.vector_store = None
            return True
        return False
    
    st.session_state.rag_system.clear_database = lambda: clear_database(st.session_state.rag_system)

# Ajoute query() manquant avec LCEL RAG chain (DeepSeek)
if not hasattr(st.session_state.rag_system, 'query'):
    def query(self, prompt):
        try:
            if not self.vector_store:
                embedding_model = os.getenv('EMBEDDING_MODEL', 'sentence-transformers/all-MiniLM-L6-v2')
                embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
                self.vector_store = Chroma(persist_directory=CHROMA_DIR, embedding_function=embeddings)
            
            retriever = self.vector_store.as_retriever(search_kwargs={"k": 3})
            
            llm = ChatDeepSeek(
                deepseek_api_key=os.getenv('DEEPSEEK_API_KEY'),
                model="deepseek-chat",
                temperature=0.1
            )
            
            prompt_template = PromptTemplate(
                input_variables=["context", "question"],
                template="""Contexte des documents d'entreprise:
{context}

Question: {question}

Réponse concise en français, basée uniquement sur le contexte (citer sources et pages si possible). Si pas de réponse pertinente, dis-le. Réponse:"""
            )
            
            chain = (
                {"context": retriever, "question": RunnablePassthrough()}
                | prompt_template
                | llm
                | StrOutputParser()
            )
            
            result = chain.invoke(prompt)
            docs = retriever.get_relevant_documents(prompt)
            return result, docs
        except Exception as e:
            return f"Error querying: {e}", []
    
    st.session_state.rag_system.query = lambda p: query(st.session_state.rag_system, p)

class GenerativeAIPlatform:
    def __init__(self):
        self.rag_system = st.session_state.rag_system
        self.agent = st.session_state.agent
        self.fine_tuner = st.session_state.fine_tuner
        
        self.setup_sidebar()
        self.setup_main_interface()
    
    def setup_sidebar(self):
        """Configure la sidebar"""
        with st.sidebar:
            st.title("⚙️ Configuration")
            
            # Mode
            self.mode = st.radio(
                "Mode d'opération",
                ["💬 Chat", "📚 RAG", "🔧 Fine-Tuning", "🧠 Génération"],
                index=0
            )
            
            st.markdown("---")
            
            if self.mode == "📚 RAG":
                st.subheader("Gestion documents")
                
                status = self.rag_system.get_status()
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("PDFs", status["pdf_count"])
                with col2:
                    st.metric("État", "✅" if status["initialized"] or status["chroma_db_exists"] else "⚠️")
                
                if st.button("📥 Indexer documents", type="primary"):
                    with st.spinner("Indexation..."):
                        if self.rag_system.load_and_index_documents():
                            st.success("✅ Indexé!")
                            st.rerun()
                        else:
                            st.error("❌ Échec")
                
                if st.button("🧹 Nettoyer base"):
                    if self.rag_system.clear_database():
                        st.success("✅ Base nettoyée!")
                        st.rerun()
                
                if status["pdf_files"]:
                    with st.expander("📋 Fichiers"):
                        for pdf in status["pdf_files"]:
                            st.write(f"• {pdf}")
            
            elif self.mode == "🔧 Fine-Tuning":
                st.subheader("Fine-Tuning")
                
                uploaded_file = st.file_uploader("CSV d'entraînement", type=['csv'])
                
                if uploaded_file:
                    csv_path = TRAINING_CSV  # Use fixed path
                    with open(csv_path, "wb") as f:
                        f.write(uploaded_file.getbuffer())
                    st.success("✅ CSV sauvegardé")
                    
                    df = pd.read_csv(csv_path)
                    st.write(f"**{len(df)} exemples**")
                    st.dataframe(df.head())
                
                if st.button("🚀 Lancer l'entraînement", type="primary"):
                    with st.spinner("Préparation..."):
                        dataset = self.fine_tuner.prepare_data(TRAINING_CSV)
                    
                    with st.spinner("Entraînement (patientez)..."):
                        output_dir = self.fine_tuner.train(dataset)
                        st.session_state.fine_tuned_model = output_dir
                        st.success(f"✅ Modèle dans {output_dir}")
                        
                        # Test
                        st.subheader("🎯 Test")
                        results = self.fine_tuner.test_generation()
                        for q, a in results:
                            st.write(f"**Q:** {q}")
                            st.write(f"**A:** {a}")
            
            elif self.mode == "🧠 Génération":
                st.subheader("Génération")
                st.slider("Longueur", 50, 300, 150, key="max_len")
                st.slider("Température", 0.1, 1.0, 0.7, key="temp")
    
    def setup_main_interface(self):
        """Interface principale"""
        st.title("🤖 Platforme IA Générative")
        st.markdown("---")
        
        # Messages
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
        
        # Input
        prompt = st.chat_input("💬 Posez votre question...")
        
        if prompt:
            st.session_state.messages.append({"role": "user", "content": prompt})
            
            with st.chat_message("user"):
                st.markdown(prompt)
            
            with st.chat_message("assistant"):
                with st.spinner("Réflexion..."):
                    response = self.process_input(prompt)
                    st.markdown(response)
            
            st.session_state.messages.append({"role": "assistant", "content": response})
    
    def process_input(self, prompt):
        """Traite selon mode"""
        if self.mode == "💬 Chat":
            return self.agent.run(prompt)
        elif self.mode == "📚 RAG":
            return self.process_rag(prompt)
        elif self.mode == "🧠 Génération":
            return self.process_generation(prompt)
        return f"Mode: {self.mode}"
    
    def process_rag(self, prompt):
        """Mode RAG"""
        try:
            status = self.rag_system.get_status()
            
            if not status["initialized"] and not status["chroma_db_exists"]:
                return "⚠️ Base non initialisée. Indexez d'abord les documents."
            
            context, docs = self.rag_system.query(prompt)
            
            if not docs:
                return f"🔍 Aucun résultat pour: '{prompt}'"
            
            return f"""📄 **Résultats RAG:**

{context}

**📊 {len(docs)} documents référencés**"""
        except Exception as e:
            return f"❌ Erreur: {str(e)}"
    
    def process_generation(self, prompt):
        """Mode Génération"""
        try:
            max_len = st.session_state.get("max_len", 150)
            temp = st.session_state.get("temp", 0.7)
            
            response = self.fine_tuner.generate(prompt, max_length=max_len, temperature=temp)
            return f"""🧠 **Génération pour:** *{prompt}*

**Réponse:** {response}"""
        except Exception as e:
            return f"❌ Erreur génération: {str(e)}"

def main():
    try:
        platform = GenerativeAIPlatform()
    except Exception as e:
        st.error(f"❌ Erreur: {e}")
        st.info("Redémarrez l'application.")

if __name__ == "__main__":
    main()