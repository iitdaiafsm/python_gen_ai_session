import os
import pandas as pd
import streamlit as st
import cassio
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Cassandra
from langchain_community.docstore.document import Document
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_classic.chains.retrieval_qa.base import RetrievalQA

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

st.title("Predictive Maintenance Q&A")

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

    df = pd.read_csv("predictive_maintenance.csv")

    documents = []

    for idx, row in df.iterrows():
        text = (
            f"UDI: {row['UDI']}\n"
            f"Product ID: {row['Product ID']}\n"
            f"Type: {row['Type']}\n"
            f"Air temperature: {row['Air temperature [K]']} K\n"
            f"Process temperature: {row['Process temperature [K]']} K\n"
            f"Rotational speed: {row['Rotational speed [rpm]']} rpm\n"
            f"Torque: {row['Torque [Nm]']} Nm\n"
            f"Tool wear: {row['Tool wear [min]']} min\n"
            f"Target: {row['Target']}\n"
            f"Failure Type: {row['Failure Type']}"
        )

        documents.append(Document(page_content=text))

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = text_splitter.split_documents(documents)

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small"
    )

    vectorstore = Cassandra.from_documents(
        documents=chunks,
        embedding=embeddings,
        table_name="predictive_maintenance_vectors"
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

st.write("Ask a question about predictive maintenance data")

user_input = st.text_input("You:")

if user_input:
    if api_key:
        response = generate_response(user_input)
        st.write(response)
    else:
        st.warning("Please enter your OpenAI API key.")
else:
    st.write("Please provide a query.")
