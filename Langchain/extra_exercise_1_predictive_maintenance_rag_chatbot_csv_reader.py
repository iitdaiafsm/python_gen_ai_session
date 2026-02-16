import os
import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.docstore.document import Document
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# -----------------------------
# Load API Key from .env
# -----------------------------

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# -----------------------------
# Streamlit UI
# -----------------------------

st.title("Predictive Maintenance Q&A Chatbot")

st.sidebar.title("Settings")

api_key = st.sidebar.text_input(
    "Enter OpenAI API Key:",
    type="password",
    value=OPENAI_API_KEY if OPENAI_API_KEY else ""
)

llm_model = st.sidebar.selectbox(
    "Select an OpenAI model",
    ["gpt-4o", "gpt-4-turbo", "gpt-4"]
)

temperature = st.sidebar.slider(
    "Temperature",
    min_value=0.0,
    max_value=1.0,
    value=0.7
)

max_tokens = st.sidebar.slider(
    "Max Tokens",
    min_value=50,
    max_value=500,
    value=200
)

# -----------------------------
# Load and Prepare Data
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

        doc = Document(
            page_content=text,
            metadata={"row": idx, "udi": row["UDI"]}
        )

        documents.append(doc)

    print(f"Doc length: {len(documents)}")

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    print(f"Creating chuncks....")

    chunks = text_splitter.split_documents(documents)

    print(f"Creating embeddings....")
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-large",
        api_key=api_key
    )

    print(f"Creating Vector DB....")
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    print(f"Vector DB Created")
    return vectordb


if api_key:
    vectorDB = create_vector_db()

# -----------------------------
# Prompt Template
# -----------------------------

prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the context below.

Context:
{context}

Question:
{question}

Answer:
""")

# -----------------------------
# Generate Response Function
# -----------------------------

def generate_response(question, llm_model, api_key, temperature, max_tokens):

    retrieved_docs = vectorDB.similarity_search(question, k=5)

    context = "\n\n".join([doc.page_content for doc in retrieved_docs])

    llm = ChatOpenAI(
        api_key=api_key,
        model=llm_model,
        temperature=temperature,
        max_tokens=max_tokens
    )

    output_parser = StrOutputParser()

    chain = prompt | llm | output_parser

    answer = chain.invoke({
        "question": question,
        "context": context
    })

    return answer

# -----------------------------
# User Input
# -----------------------------

st.write("Ask a question about predictive maintenance data")

user_input = st.text_input("You:")

if user_input:
    if api_key:
        response = generate_response(
            user_input,
            llm_model,
            api_key,
            temperature,
            max_tokens
        )
        st.write(response)
    else:
        st.warning("Please enter your OpenAI API key.")
else:
    st.write("Please provide a query.")
