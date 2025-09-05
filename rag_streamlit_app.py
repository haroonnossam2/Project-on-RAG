"""
RAG (Retrieval-Augmented Generation) Streamlit Application
This application allows users to upload PDF documents, process them into embeddings,
store them in FAISS vector database, and query them using a chatbot interface.
"""

import streamlit as st
import faiss
import numpy as np
import PyPDF2
import io
import pickle
import os
import requests
import json
from typing import List, Dict, Any
import tempfile
from langchain_community.embeddings import OllamaEmbeddings
from dotenv import load_dotenv

load_dotenv()

# Configure Streamlit page
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

class DocumentProcessor:
    """Handle PDF document processing and text extraction"""
    
    @staticmethod
    def extract_text_from_pdf(pdf_file) -> str:
        """Extract text from uploaded PDF file"""
        try:
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
            return text
        except Exception as e:
            st.error(f"Error extracting text from PDF: {str(e)}")
            return ""
    
    @staticmethod
    def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
        """Split text into overlapping chunks"""
        if not text.strip():
            return []
        
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = start + chunk_size
            chunk = text[start:end]
            
            # Find the last complete sentence in the chunk
            if end < text_length:
                last_period = chunk.rfind('.')
                last_newline = chunk.rfind('\n')
                last_boundary = max(last_period, last_newline)
                
                if last_boundary > start + chunk_size // 2:
                    chunk = chunk[:last_boundary + 1]
                    end = start + last_boundary + 1
            
            chunks.append(chunk.strip())
            start = end - overlap
            
            if start >= text_length:
                break
        
        return [chunk for chunk in chunks if chunk.strip()]

class OllamaEmbeddings:
    """Handle embeddings using Ollama"""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", "gemma:2b")
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.api_key = os.getenv("OLLAMA_API_KEY")
    
    def get_embeddings(self, texts: List[str]) -> np.ndarray:
        """Get embeddings for a list of texts using Ollama"""
        embeddings = []
        
        # Prepare headers
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        
        for text in texts:
            try:
                response = requests.post(
                    f"{self.base_url}/api/embeddings",
                    json={
                        "model": self.model_name,
                        "prompt": text
                    },
                    headers=headers
                )
                
                
                if response.status_code == 200:
                    embedding = response.json()["embedding"]
                    embeddings.append(embedding)
                else:
                    st.error(f"Error getting embedding: {response.status_code}")
                    # Fallback to zero vector
                    embeddings.append([0.0] * 768)  # Default dimension
                    
            except Exception as e:
                st.error(f"Error connecting to Ollama: {str(e)}")
                # Fallback to zero vector
                embeddings.append([0.0] * 768)
        
        return np.array(embeddings, dtype='float32')

class FAISSVectorStore:
    """Handle FAISS vector database operations"""
    
    def __init__(self):
        self.index = None
        self.texts = []
        self.dimension = None
    
    def create_index(self, embeddings: np.ndarray, texts: List[str]):
        """Create FAISS index from embeddings"""
        self.dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
        
        # Convert to float32 first, then normalize
        embeddings = embeddings.astype('float32')
        faiss.normalize_L2(embeddings)
        
        self.index.add(embeddings)
        self.texts = texts
        
        st.success(f"Created FAISS index with {len(texts)} documents")
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Dict[str, Any]]:
        """Search for top-k similar documents"""
        if self.index is None:
            return []
        
        # Convert to float32 and normalize query embedding
        query_embedding = query_embedding.reshape(1, -1).astype('float32')
        faiss.normalize_L2(query_embedding)
        
        scores, indices = self.index.search(query_embedding, k)
        
        results = []
        for i, (score, idx) in enumerate(zip(scores[0], indices[0])):
            if idx < len(self.texts):
                results.append({
                    "text": self.texts[idx],
                    "score": float(score),
                    "rank": i + 1
                })
        
        return results
    
    def save_index(self, filepath: str):
        """Save FAISS index and texts to file"""
        if self.index is not None:
            faiss.write_index(self.index, f"{filepath}.faiss")
            with open(f"{filepath}.pkl", 'wb') as f:
                pickle.dump(self.texts, f)
    
    def load_index(self, filepath: str):
        """Load FAISS index and texts from file"""
        try:
            self.index = faiss.read_index(f"{filepath}.faiss")
            with open(f"{filepath}.pkl", 'rb') as f:
                self.texts = pickle.load(f)
            return True
        except Exception as e:
            st.error(f"Error loading index: {str(e)}")
            return False

class LLMClient:
    """Handle language model interactions"""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or os.getenv("LLM_MODEL", "gemma:2b")
        self.base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        self.api_key = os.getenv("OLLAMA_API_KEY")
    
    def generate_response(self, query: str, context: str, temperature: float = 0.7) -> str:
        """Generate response using retrieved context"""
        prompt = f"""
Based on the following context, please answer the question. If the context doesn't contain enough information to answer the question, please say so.

Context:
{context}

Question: {query}

Answer:"""
        
        try:
            # Prepare headers
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            
            response = requests.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model_name,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": temperature
                    }
                },
                headers=headers
            )
            
            if response.status_code == 200:
                return response.json()["response"]
            else:
                return f"Error generating response: {response.status_code}"
                
        except Exception as e:
            return f"Error connecting to Ollama: {str(e)}"

def initialize_session_state():
    """Initialize Streamlit session state variables"""
    if 'vector_store' not in st.session_state:
        st.session_state.vector_store = FAISSVectorStore()
    
    if 'embeddings_client' not in st.session_state:
        st.session_state.embeddings_client = OllamaEmbeddings()
    
    if 'llm_client' not in st.session_state:
        st.session_state.llm_client = LLMClient()
    
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    if 'documents_processed' not in st.session_state:
        st.session_state.documents_processed = False

def process_uploaded_files(uploaded_files):
    """Process uploaded PDF files and create embeddings"""
    if not uploaded_files:
        return
    
    doc_processor = DocumentProcessor()
    all_chunks = []
    
    progress_bar = st.progress(0)
    status_text = st.empty()
    
    for i, uploaded_file in enumerate(uploaded_files):
        status_text.text(f"Processing {uploaded_file.name}...")
        
        # Extract text from PDF
        text = doc_processor.extract_text_from_pdf(uploaded_file)
        
        if text:
            # Chunk the text
            chunks = doc_processor.chunk_text(text)
            all_chunks.extend(chunks)
        
        progress_bar.progress((i + 1) / len(uploaded_files))
    
    if all_chunks:
        status_text.text("Creating embeddings...")
        
        # Get embeddings
        embeddings = st.session_state.embeddings_client.get_embeddings(all_chunks)
        
        # Create FAISS index
        st.session_state.vector_store.create_index(embeddings, all_chunks)
        st.session_state.documents_processed = True
        
        status_text.text(f"Successfully processed {len(all_chunks)} chunks from {len(uploaded_files)} documents!")
        
        # Save index
        st.session_state.vector_store.save_index("rag_index")
        
    else:
        st.error("No text could be extracted from the uploaded files.")

def main():
    """Main Streamlit application"""
    
    # Initialize session state
    initialize_session_state()
    
    # App title
    st.title("🤖 RAG Chatbot with PDF Documents")
    st.markdown("Upload PDF documents and chat with your documents using AI!")
    
    # Sidebar for controls
    with st.sidebar:
        st.header("📋 Controls")
        
        # Model parameters
        st.subheader("Model Parameters")
        top_k = st.slider("Top K Retrieved Documents", min_value=1, max_value=10, value=5)
        temperature = st.slider("Temperature", min_value=0.0, max_value=1.0, value=0.7, step=0.1)
        
        st.divider()
        
        # File upload section
        st.subheader("📄 Upload Documents")
        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type=['pdf'],
            accept_multiple_files=True,
            help="Upload one or more PDF documents to create your knowledge base"
        )
        
        if uploaded_files:
            if st.button("Process Documents", type="primary"):
                with st.spinner("Processing documents..."):
                    process_uploaded_files(uploaded_files)
        
        st.divider()
        
        # Index management
        st.subheader("💾 Index Management")
        if st.button("Load Existing Index"):
            if st.session_state.vector_store.load_index("rag_index"):
                st.session_state.documents_processed = True
                st.success("Index loaded successfully!")
        
        if st.button("Clear Index"):
            st.session_state.vector_store = FAISSVectorStore()
            st.session_state.documents_processed = False
            st.session_state.chat_history = []
            st.success("Index cleared!")
        
        # Status
        st.divider()
        st.subheader("📊 Status")
        if st.session_state.documents_processed:
            st.success("✅ Documents indexed and ready!")
        else:
            st.warning("⚠️ No documents indexed yet")
    
    # Main chat interface
    col1, col2 = st.columns([3, 1])
    
    with col1:
        st.subheader("💬 Chat with your Documents")
        
        # Display chat history
        chat_container = st.container()
        
        with chat_container:
            for message in st.session_state.chat_history:
                with st.chat_message(message["role"]):
                    st.write(message["content"])
                    if message["role"] == "assistant" and "context" in message:
                        with st.expander("📚 Retrieved Context"):
                            for i, doc in enumerate(message["context"]):
                                st.text(f"Document {doc['rank']} (Score: {doc['score']:.3f}):")
                                st.text(doc["text"][:300] + "..." if len(doc["text"]) > 300 else doc["text"])
                                st.divider()
        
        # Chat input
        if query := st.chat_input("Ask a question about your documents..."):
            if not st.session_state.documents_processed:
                st.error("Please upload and process documents first!")
            else:
                # Add user message to chat history
                st.session_state.chat_history.append({"role": "user", "content": query})
                
                with st.chat_message("user"):
                    st.write(query)
                
                # Generate response
                with st.chat_message("assistant"):
                    with st.spinner("Searching documents and generating response..."):
                        
                        # Get query embedding
                        query_embedding = st.session_state.embeddings_client.get_embeddings([query])
                        
                        # Search for relevant documents
                        retrieved_docs = st.session_state.vector_store.search(
                            query_embedding[0], k=top_k
                        )
                        
                        if retrieved_docs:
                            # Prepare context
                            context = "\n\n".join([doc["text"] for doc in retrieved_docs])
                            
                            # Generate response
                            response = st.session_state.llm_client.generate_response(
                                query, context, temperature
                            )
                            
                            st.write(response)
                            
                            # Add assistant response to chat history
                            st.session_state.chat_history.append({
                                "role": "assistant", 
                                "content": response,
                                "context": retrieved_docs
                            })
                            
                        else:
                            error_msg = "No relevant documents found. Please upload more documents or try a different query."
                            st.write(error_msg)
                            st.session_state.chat_history.append({
                                "role": "assistant", 
                                "content": error_msg
                            })
    
    with col2:
        st.subheader("ℹ️ Information")
        
        if st.session_state.documents_processed:
            st.metric("📄 Indexed Chunks", len(st.session_state.vector_store.texts))
        
        st.info("""
        **How to use:**
        1. Upload PDF documents using the sidebar
        2. Click "Process Documents" to index them
        3. Ask questions about your documents in the chat
        4. Adjust Top K and Temperature for different results
        """)
        
        st.warning("""
        **Requirements:**
        - Ollama must be running locally
        - Model: `gemma:2b` (for both embeddings and text generation)
        - Install: `ollama pull gemma:2b`
        - Optional: Set OLLAMA_API_KEY in .env if using API authentication
        """)

if __name__ == "__main__":
    main()
