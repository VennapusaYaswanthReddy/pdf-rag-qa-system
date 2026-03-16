import streamlit as st
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama

from langchain.chains import RetrievalQA


st.set_page_config(page_title="PDF RAG QA System")

st.title("📄 PDF Question Answering System")


# Upload PDF
uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")

if uploaded_file:

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        pdf_path = tmp_file.name


    # Load PDF
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()


    # Split text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    texts = text_splitter.split_documents(documents)


    # Create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


    # Create vector store
    vectorstore = FAISS.from_documents(texts, embeddings)


    # Create retriever
    retriever = vectorstore.as_retriever()


    # Load LLM
    llm = Ollama(model="llama3")


    # Create QA chain
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever
    )


    st.success("PDF processed successfully! Ask your question below.")


    # Question input
    question = st.text_input("Enter your question")


    if question:
        answer = qa_chain.run(question)

        st.subheader("Answer")
        st.write(answer)