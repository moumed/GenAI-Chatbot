
import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.embeddings.openai import OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain_community.chat_models import ChatOpenAI


#upload pdf
st.header("My Chatbot")

with st.sidebar:
    st.title("your Documents")
    file = st.file_uploader("Upload PDF file and start asking questions", type="pdf")
    

# get user question
user_question = st.text_input("type your question here")
    
#Extract text

if file is not None:
    pdf_reader = PdfReader(file)
    text = ""
    for page in pdf_reader.pages:
        text+= page.extract_text()
        #st.write(text)
        
    # split into chunks
    text_splitter = RecursiveCharacterTextSplitter(
                                                  separators = "\n",
                                                  chunk_size = 1000,
                                                  chunk_overlap=150,
                                                  length_function = len 
                                                   )
    chunks = text_splitter.split_text(text)
    #st.write(chunks)
    
    # generating empeddings
    embeddings = OpenAIEmbeddings(openai_api_key= APT_KEY)
        
    # creting vector store - FAISS
    vector_store = FAISS.from_texts(chunks, embeddings)
    
    # do similarity search
    if user_question:
        match = vector_store.similarity_search(user_question)
        #st.write(match)
        # defin llm
        llm = ChatOpenAI(
            openai_api_key = APT_KEY,
            temperature = 0,
            max_tokens = 1000,
            model_name = "gpt-3.5-turbo"
        )
        # output results
        chain = load_qa_chain(llm, chain_type="stuff") 
        response = chain.run(input_documents = match , question = user_question )
        st.write(response)