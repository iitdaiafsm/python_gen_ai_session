import os
import pandas as pd
import streamlit as st
import cassio
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Cassandra
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_classic.chains.retrieval_qa.base import RetrievalQA
from langchain_community.document_loaders import PyPDFLoader

# -----------------------------
# Load Environment Variables
# -----------------------------

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
ASTRA_DB_APPLICATION_TOKEN = os.getenv("ASTRA_DB_APPLICATION_TOKEN")
ASTRA_DB_ID = os.getenv("ASTRA_DB_ID")

# -----------------------------
# Streamlit UI
# -----------------------------

st.title("📄 Lathe machine maintenance Chatbot")

st.sidebar.title("Settings")

api_key = st.sidebar.text_input(
    "Enter OpenAI API Key:",
    type="password",
    value=OPENAI_API_KEY if OPENAI_API_KEY else ""
)

llm_model = st.sidebar.selectbox(
    "Select an OpenAI model",
    ["gpt-4o-mini", "gpt-4o", "gpt-4"]
)

temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.7)
max_tokens = st.sidebar.slider("Max Tokens", 50, 500, 200)

# -----------------------------
# Initialize Astra DB
# -----------------------------

if api_key:
    os.environ["OPENAI_API_KEY"] = api_key

    cassio.init(
        token=ASTRA_DB_APPLICATION_TOKEN,
        database_id=ASTRA_DB_ID,
        keyspace="default_keyspace"
    )

# -----------------------------
# Create Vector DB (Astra)
# -----------------------------

@st.cache_resource
def create_vector_db():

    loader = PyPDFLoader("Lathe-Maintenance-40214-201-Rev-B.pdf")
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    vectorstore = Cassandra.from_documents(
        documents=chunks,
        embedding=embeddings,
        table_name="lathe_maintenance"
    )

    return vectorstore


if api_key:
    vectorDB = create_vector_db()

# -----------------------------
# RetrievalQA Setup
# -----------------------------

def generate_response(question):

    llm = ChatOpenAI(
        model=llm_model,
        temperature=temperature,
        max_tokens=max_tokens
    )

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorDB.as_retriever(search_kwargs={"k": 5}),
        return_source_documents=False
    )

    response = qa.invoke({"query": question})

    return response["result"]

# -----------------------------
# User Input
# -----------------------------

st.write("Ask a question about lathe maintenance")

user_input = st.text_input("You:")

if user_input:
    if api_key:
        response = generate_response(user_input)
        st.write(response)
    else:
        st.warning("Please enter your OpenAI API key.")
else:
    st.write("Please provide a query.")
