import os
import streamlit as st
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# -----------------------------
# Load API Key
# -----------------------------

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# -----------------------------
# Streamlit UI
# -----------------------------

st.title("📄 PDF Q&A Chatbot (Transformer Paper)")

st.sidebar.title("Settings")

api_key = st.sidebar.text_input(
    "Enter OpenAI API Key:",
    type="password",
    value=OPENAI_API_KEY if OPENAI_API_KEY else ""
)

llm_model = st.sidebar.selectbox(
    "Select OpenAI model",
    ["gpt-4o", "gpt-4-turbo", "gpt-4"]
)

temperature = st.sidebar.slider(
    "Temperature",
    min_value=0.0,
    max_value=1.0,
    value=0.3
)

max_tokens = st.sidebar.slider(
    "Max Tokens",
    min_value=50,
    max_value=500,
    value=300
)

# -----------------------------
# Load and Prepare PDF
# -----------------------------

@st.cache_resource
def create_vector_db(api_key):

    # Load PDF
    loader = PyPDFLoader("attention.pdf")
    documents = loader.load()

    # Split text
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_documents(documents)

    # Create embeddings
    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-large",
        api_key=api_key
    )

    # Create vector DB
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vectordb


if api_key:
    vectorDB = create_vector_db(api_key)

# -----------------------------
# Prompt Template
# -----------------------------

prompt = ChatPromptTemplate.from_template("""
You are an AI research assistant.

Answer the question using ONLY the context from the paper below.
If the answer is not in the document, say:
"I cannot find this information in the paper."

Context:
{context}

Question:
{question}

Answer:
""")

# -----------------------------
# Response Function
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

st.write("Ask a question about the Transformer paper")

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
    st.write("Please provide a question.")
