import streamlit as st
from langchain_community.llms import Ollama
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
import os

# --- CONFIGURACIÓN DE PÁGINA ---
st.set_page_config(page_title="FIIS BizModeler Pro", layout="wide", page_icon="📊")

# Custom CSS para diseño moderno y profesional
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stButton>button { width: 100%; border-radius: 5px; height: 3em; background-color: #004a99; color: white; }
    .stSidebar { background-color: #ffffff; border-right: 1px solid #e0e0e0; }
    h1 { color: #004a99; font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; }
    </style>
    """, unsafe_allow_html=True)

# --- LÓGICA DEL MOTOR RAG ---
def procesar_tesis(file_path):
    loader = PyPDFLoader(file_path)
    data = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = text_splitter.split_documents(data)
    
    # Embeddings y Vector Store locales (ChromaDB)
    embeddings = OllamaEmbeddings(model="llama3")
    vectorstore = Chroma.from_documents(documents=docs, embedding=embeddings, persist_directory="./chroma_db")
    return vectorstore

# --- INTERFAZ DE USUARIO ---
st.title("📊 FIIS BizModeler Pro")
st.caption("Arquitectura de Sistemas Analíticos para Modelamiento de Negocios - UNI")

with st.sidebar:
    st.header("⚙️ Configuración")
    uploaded_file = st.file_uploader("Cargar Tesis de Maestría (PDF)", type="pdf")
    
    if uploaded_file:
        with open("temp_tesis.pdf", "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        if st.button("🚀 Inicializar Motor Analítico"):
            with st.spinner("Indexando tesis..."):
                st.session_state.vectorstore = procesar_tesis("temp_tesis.pdf")
                st.success("Motor Listo")

# --- FLUJO DE TRABAJO ---
if "vectorstore" in st.session_state:
    tab1, tab2, tab3 = st.tabs(["🎯 Generación de Modelos", "🔍 Análisis Comparativo", "💬 Chat Consultor"])

    with tab1:
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("Generar Mapa de Empatía"):
                query = "Generar un Mapa de Empatía detallado basado en el cliente objetivo de la tesis."
                qa_chain = RetrievalQA.from_chain_type(Ollama(model="llama3"), retriever=st.session_state.vectorstore.as_retriever())
                st.write(qa_chain.run(query))
                
            if st.button("Diseñar Propuesta de Valor"):
                query = "Diseñar el Value Proposition Canvas (Customer Profile y Value Map) según Osterwalder."
                qa_chain = RetrievalQA.from_chain_type(Ollama(model="llama3"), retriever=st.session_state.vectorstore.as_retriever())
                st.markdown(qa_chain.run(query))

        with col2:
            if st.button("Construir Business Model Canvas"):
                query = "Generar el Business Model Canvas completo (9 bloques) en formato tabla."
                qa_chain = RetrievalQA.from_chain_type(Ollama(model="llama3"), retriever=st.session_state.vectorstore.as_retriever())
                st.markdown(qa_chain.run(query))

    with tab2:
        st.subheader("Informe Comparativo: GPT vs Tesis")
        if st.button("Ejecutar Auditoría de Modelo"):
            query = "Comparar el modelo de negocio generado por la IA vs la propuesta original de la tesis. Evaluar escalabilidad y sostenibilidad."
            qa_chain = RetrievalQA.from_chain_type(Ollama(model="llama3"), retriever=st.session_state.vectorstore.as_retriever())
            st.info(qa_chain.run(query))

    with tab3:
        user_query = st.text_input("Haz una pregunta específica sobre el modelamiento:")
        if user_query:
            qa_chain = RetrievalQA.from_chain_type(Ollama(model="llama3"), retriever=st.session_state.vectorstore.as_retriever())
            st.write(qa_chain.run(user_query))
else:
    st.warning("👈 Por favor, carga una tesis en la barra lateral para comenzar.")