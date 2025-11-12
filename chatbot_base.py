# app_enhanced.py
"""
PDF Chat Assistant - An intelligent document Q&A system
Built with Streamlit, LangChain, and OpenAI
Author: [Your Name]
"""

import streamlit as st
import os
from datetime import datetime
import json
from typing import List, Dict, Optional
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain_community.chat_models import ChatOpenAI
from langchain.callbacks import get_openai_callback
import hashlib
import time

# ---------- PAGE CONFIG ----------
st.set_page_config(
    page_title="PDF Chat Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------- CUSTOM CSS ----------
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
    .stButton>button {
        background-color: #667eea;
        color: white;
        border-radius: 20px;
        border: none;
        padding: 0.5rem 2rem;
        font-weight: bold;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        background-color: #764ba2;
        transform: translateY(-2px);
    }
    .chat-message {
        padding: 1rem;
        border-radius: 10px;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e8f4fd;
        border-left: 4px solid #667eea;
    }
    .assistant-message {
        background-color: #f0f2f6;
        border-left: 4px solid #764ba2;
    }
    </style>
    """, unsafe_allow_html=True)

# ---------- HEADER ----------
st.markdown('<h1 class="main-header">📚 PDF Chat Assistant</h1>', unsafe_allow_html=True)
st.markdown("<p style='text-align: center; color: #666;'>Upload a PDF and ask questions about its content using AI</p>", unsafe_allow_html=True)

# ---------- SESSION STATE INITIALIZATION ----------
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []
if "vector_store" not in st.session_state:
    st.session_state.vector_store = None
if "document_info" not in st.session_state:
    st.session_state.document_info = {}
if "total_tokens_used" not in st.session_state:
    st.session_state.total_tokens_used = 0
if "total_cost" not in st.session_state:
    st.session_state.total_cost = 0.0

# ---------- HELPER FUNCTIONS ----------
def get_pdf_hash(file):
    """Generate a hash for the PDF to detect if it's the same file"""
    file_content = file.read()
    file.seek(0)  # Reset file pointer
    return hashlib.md5(file_content).hexdigest()

def extract_pdf_metadata(pdf_reader):
    """Extract metadata from PDF"""
    metadata = {}
    try:
        info = pdf_reader.metadata
        if info:
            metadata = {
                "title": getattr(info, 'title', 'Unknown'),
                "author": getattr(info, 'author', 'Unknown'),
                "subject": getattr(info, 'subject', 'Unknown'),
                "pages": len(pdf_reader.pages),
            }
    except:
        metadata = {"pages": len(pdf_reader.pages)}
    return metadata

def process_pdf(file, api_key):
    """Process PDF and create vector store"""
    try:
        with st.spinner("📖 Reading PDF..."):
            pdf_reader = PdfReader(file)
            metadata = extract_pdf_metadata(pdf_reader)
            
            # Extract text
            text = ""
            for i, page in enumerate(pdf_reader.pages):
                page_text = page.extract_text()
                if page_text:
                    text += f"\n--- Page {i+1} ---\n{page_text}"
            
            if not text.strip():
                st.error("❌ No text found in PDF")
                return None, None
        
        with st.spinner("✂️ Splitting text into chunks..."):
            text_splitter = RecursiveCharacterTextSplitter(
                separators=["\n\n", "\n", ".", "!", "?", ",", " ", ""],
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len
            )
            chunks = text_splitter.split_text(text)
            st.info(f"📊 Created {len(chunks)} text chunks")
        
        with st.spinner("🧠 Creating embeddings..."):
            embeddings = OpenAIEmbeddings(openai_api_key=api_key)
            vector_store = FAISS.from_texts(chunks, embeddings)
        
        return vector_store, metadata
    
    except Exception as e:
        st.error(f"❌ Error processing PDF: {str(e)}")
        return None, None

def get_answer(vector_store, question, api_key, model_name="gpt-3.5-turbo"):
    """Get answer from the vector store"""
    try:
        # Find relevant chunks
        relevant_docs = vector_store.similarity_search(question, k=4)
        
        # Setup LLM
        llm = ChatOpenAI(
            openai_api_key=api_key,
            temperature=0.3,
            model_name=model_name
        )
        
        # Create QA chain
        chain = load_qa_chain(llm, chain_type="stuff")
        
        # Get answer with token tracking
        with get_openai_callback() as cb:
            response = chain.run(input_documents=relevant_docs, question=question)
            tokens_used = cb.total_tokens
            cost = cb.total_cost
        
        return response, tokens_used, cost, relevant_docs
    
    except Exception as e:
        st.error(f"❌ Error getting answer: {str(e)}")
        return None, 0, 0, []

def export_chat_history():
    """Export chat history as JSON"""
    export_data = {
        "document_info": st.session_state.document_info,
        "conversation": st.session_state.conversation_history,
        "export_date": datetime.now().isoformat(),
        "total_tokens": st.session_state.total_tokens_used,
        "total_cost": st.session_state.total_cost
    }
    return json.dumps(export_data, indent=2)

# ---------- SIDEBAR ----------
with st.sidebar:
    st.markdown("## 🔧 Configuration")
    
    # API Key input
    api_key = st.text_input(
        "OpenAI API Key",
        type="password",
        placeholder="sk-...",
        help="Get your API key from https://platform.openai.com/api-keys"
    )
    
    if not api_key:
        st.warning("⚠️ Please enter your OpenAI API key to continue")
    
    # Model selection
    model_name = st.selectbox(
        "Select Model",
        ["gpt-3.5-turbo", "gpt-4", "gpt-3.5-turbo-16k"],
        help="Choose the AI model (GPT-4 is more accurate but costs more)"
    )
    
    st.markdown("---")
    
    # File upload
    st.markdown("## 📁 Upload Document")
    file = st.file_uploader(
        "Choose a PDF file",
        type=["pdf"],
        help="Upload the PDF you want to chat with"
    )
    
    if file and api_key:
        file_hash = get_pdf_hash(file)
        
        # Check if it's a new file
        if "current_file_hash" not in st.session_state or st.session_state.current_file_hash != file_hash:
            if st.button("🚀 Process Document", use_container_width=True):
                vector_store, metadata = process_pdf(file, api_key)
                if vector_store:
                    st.session_state.vector_store = vector_store
                    st.session_state.document_info = metadata
                    st.session_state.current_file_hash = file_hash
                    st.session_state.conversation_history = []  # Reset conversation
                    st.success("✅ Document processed successfully!")
                    st.balloons()
    
    # Document info
    if st.session_state.document_info:
        st.markdown("---")
        st.markdown("## 📄 Document Info")
        info = st.session_state.document_info
        st.write(f"**Pages:** {info.get('pages', 'Unknown')}")
        if info.get('title') and info.get('title') != 'Unknown':
            st.write(f"**Title:** {info.get('title')}")
        if info.get('author') and info.get('author') != 'Unknown':
            st.write(f"**Author:** {info.get('author')}")
    
    # Stats
    if st.session_state.conversation_history:
        st.markdown("---")
        st.markdown("## 📊 Usage Stats")
        st.metric("Total Tokens", f"{st.session_state.total_tokens_used:,}")
        st.metric("Estimated Cost", f"${st.session_state.total_cost:.4f}")
        st.metric("Questions Asked", len(st.session_state.conversation_history))
        
        # Export button
        st.markdown("---")
        st.download_button(
            label="📥 Export Chat History",
            data=export_chat_history(),
            file_name=f"chat_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
            mime="application/json",
            use_container_width=True
        )
        
        if st.button("🗑️ Clear History", use_container_width=True):
            st.session_state.conversation_history = []
            st.session_state.total_tokens_used = 0
            st.session_state.total_cost = 0
            st.rerun()

# ---------- MAIN CONTENT ----------
if not api_key:
    st.info("👈 Please enter your OpenAI API key in the sidebar to get started")
    
    # Instructions
    with st.expander("📖 How to use this app"):
        st.markdown("""
        1. **Get an OpenAI API Key**: Visit [OpenAI Platform](https://platform.openai.com/api-keys)
        2. **Enter your API key** in the sidebar
        3. **Upload a PDF document** using the file uploader
        4. **Click "Process Document"** to analyze the PDF
        5. **Ask questions** about your document in the chat interface
        6. **View conversation history** and export it if needed
        
        ### Features:
        - 💬 Interactive Q&A with your PDF
        - 📊 Token usage and cost tracking
        - 💾 Export conversation history
        - 🎨 Beautiful, responsive UI
        - 🔒 Secure API key handling (not stored)
        """)
    
    # Sample questions
    with st.expander("💡 Sample Questions to Try"):
        st.markdown("""
        - What is the main topic of this document?
        - Can you summarize the key points?
        - What are the important dates mentioned?
        - Extract all the numerical data
        - What conclusions does the author make?
        """)

elif not st.session_state.vector_store:
    st.info("📤 Please upload and process a PDF document to start chatting")

else:
    # Chat interface
    col1, col2 = st.columns([3, 1])
    
    with col1:
        # Question input
        with st.form(key="question_form", clear_on_submit=True):
            user_question = st.text_area(
                "Ask a question about your document:",
                placeholder="E.g., What is the main topic of this document?",
                height=100
            )
            col_submit, col_sample = st.columns([1, 2])
            with col_submit:
                submit_button = st.form_submit_button("🤔 Ask Question", use_container_width=True)
    
    with col2:
        # Quick actions
        st.markdown("### 🎯 Quick Questions")
        quick_questions = [
            "Summarize this document",
            "What are the key points?",
            "List important dates",
            "Extract conclusions"
        ]
        for qq in quick_questions:
            if st.button(qq, use_container_width=True, key=f"quick_{qq}"):
                user_question = qq
                submit_button = True
    
    # Process question
    if submit_button and user_question:
        with st.spinner("🔍 Searching for answer..."):
            answer, tokens, cost, sources = get_answer(
                st.session_state.vector_store,
                user_question,
                api_key,
                model_name
            )
            
            if answer:
                # Update stats
                st.session_state.total_tokens_used += tokens
                st.session_state.total_cost += cost
                
                # Add to history
                st.session_state.conversation_history.append({
                    "question": user_question,
                    "answer": answer,
                    "timestamp": datetime.now().isoformat(),
                    "tokens": tokens,
                    "cost": cost
                })
                
                st.success("✅ Answer found!")
    
    # Display conversation history
    if st.session_state.conversation_history:
        st.markdown("---")
        st.markdown("## 💬 Conversation History")
        
        for i, exchange in enumerate(reversed(st.session_state.conversation_history)):
            # User message
            st.markdown(f"""
            <div class="chat-message user-message">
                <strong>🧑 You:</strong> {exchange['question']}
            </div>
            """, unsafe_allow_html=True)
            
            # Assistant message
            st.markdown(f"""
            <div class="chat-message assistant-message">
                <strong>🤖 Assistant:</strong> {exchange['answer']}
                <br><small style='color: #888;'>Tokens: {exchange['tokens']} | Cost: ${exchange['cost']:.4f}</small>
            </div>
            """, unsafe_allow_html=True)

# ---------- FOOTER ----------
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #888; padding: 1rem;'>
    Built with ❤️ using Streamlit, LangChain, and OpenAI | 
    <a href='https://github.com/yourusername/pdf-chat-assistant' target='_blank'>GitHub</a>
</div>
""", unsafe_allow_html=True)