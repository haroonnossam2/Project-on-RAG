# RAG Streamlit Application

A Retrieval-Augmented Generation (RAG) chatbot built with Streamlit that allows users to upload PDF documents and chat with them using AI.

## Features

- 📄 **PDF Document Upload**: Upload multiple PDF files to create your knowledge base
- 🔍 **Intelligent Search**: Uses FAISS vector database for fast similarity search
- 🤖 **AI Chat Interface**: Chat with your documents using Ollama LLMs
- ⚙️ **Customizable Parameters**: Control Top-K retrieval and temperature settings
- 💾 **Persistent Storage**: Save and load your document index
- 🎨 **Clean UI**: Modern Streamlit interface with sidebar controls

## Architecture

1. **Document Processing**: Extract text from PDFs and split into chunks
2. **Embeddings**: Convert text chunks to vectors using Ollama embeddings
3. **Vector Storage**: Store embeddings in FAISS for fast retrieval
4. **Query Processing**: Find relevant chunks and generate responses
5. **Chat Interface**: Interactive chat with context-aware responses

## Prerequisites

### 1. Python Environment
- Python 3.8 or higher
- pip package manager

### 2. Ollama Setup
You need to have Ollama installed and running locally:

1. **Install Ollama**:
   - Download from: https://ollama.ai/
   - Follow installation instructions for your OS

2. **Start Ollama Server**:
   ```bash
   ollama serve
   ```

3. **Pull Required Models**:
   ```bash
   # For embeddings
   ollama pull nomic-embed-text
   
   # For text generation
   ollama pull llama3.2
   ```

## Quick Start

### Windows
1. Run the setup batch file:
   ```cmd
   setup.bat
   ```

### Unix/Linux/Mac
1. Make the setup script executable and run:
   ```bash
   chmod +x setup.sh
   ./setup.sh
   ```

### Manual Setup
1. Create and activate virtual environment:
   ```bash
   python -m venv venv
   
   # Windows
   venv\Scripts\activate
   
   # Unix/Linux/Mac
   source venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Run the application:
   ```bash
   streamlit run rag_streamlit_app.py
   ```

## Usage

1. **Start the Application**:
   - The app will open in your browser at `http://localhost:8501`

2. **Upload Documents**:
   - Use the sidebar to upload PDF files
   - Click "Process Documents" to index them

3. **Configure Settings**:
   - Adjust "Top K" for number of retrieved documents (1-10)
   - Adjust "Temperature" for response creativity (0.0-1.0)

4. **Chat with Documents**:
   - Type questions in the chat input
   - View retrieved context in expandable sections
   - Get AI-generated responses based on your documents

## File Structure

```
Project-on-RAG/
├── rag_streamlit_app.py     # Main Streamlit application
├── setup.py                 # Python setup script
├── setup.bat               # Windows setup script
├── setup.sh                # Unix/Linux setup script
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── venv/                  # Virtual environment (created after setup)
├── rag_index.faiss        # FAISS index file (created after processing docs)
└── rag_index.pkl          # Document texts pickle file (created after processing docs)
```

## Components

### DocumentProcessor
- Extracts text from PDF files
- Splits text into overlapping chunks for better context

### OllamaEmbeddings
- Connects to local Ollama server
- Generates embeddings using `nomic-embed-text` model

### FAISSVectorStore
- Creates and manages FAISS vector index
- Performs similarity search for document retrieval
- Saves/loads index for persistence

### LLMClient
- Generates responses using Ollama LLM
- Combines retrieved context with user queries

## Configuration

### Model Parameters
- **Top K**: Number of document chunks to retrieve (default: 5)
- **Temperature**: Controls response randomness (default: 0.7)

### Models Used
- **Embeddings**: `nomic-embed-text` - Specialized for text embeddings
- **Generation**: `llama3.2` - Conversation and text generation

## Troubleshooting

### Common Issues

1. **Ollama Connection Error**:
   - Ensure Ollama is running: `ollama serve`
   - Check if models are installed: `ollama list`

2. **PDF Processing Error**:
   - Ensure PDFs are not password-protected
   - Try with different PDF files

3. **Memory Issues**:
   - Reduce chunk size for large documents
   - Process fewer documents at once

4. **No Relevant Documents Found**:
   - Upload more relevant documents
   - Try different question phrasing
   - Increase Top K value

### Performance Tips

1. **Faster Processing**:
   - Use smaller PDF files when possible
   - Reduce chunk overlap for faster indexing

2. **Better Responses**:
   - Upload documents relevant to your questions
   - Use specific questions rather than vague ones
   - Adjust temperature for desired response style

## Development

### Adding New Features
The code is modular and easy to extend:

- **New Document Types**: Extend `DocumentProcessor` class
- **Different Embeddings**: Modify `OllamaEmbeddings` class
- **Alternative LLMs**: Update `LLMClient` class
- **UI Improvements**: Modify the Streamlit interface

### Dependencies
See `requirements.txt` for the complete list of Python packages used.

## License

This project is open source. Feel free to modify and distribute.

## Support

For issues and questions:
1. Check the troubleshooting section
2. Ensure all prerequisites are met
3. Verify Ollama is running and models are installed

## Future Enhancements

- Support for more document types (Word, PowerPoint, etc.)
- Integration with cloud LLM providers
- Advanced chunking strategies
- User authentication and session management
- Document metadata and filtering
