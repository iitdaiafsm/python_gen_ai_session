import streamlit as st
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv

load_dotenv()

os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACKING_V2"] = "true"
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT")

prompt = ChatPromptTemplate.from_messages(
    [
        ("system","You are a helpful assistant. Please response to the user queries"),
        ("user","Question:{question}")
    ]
)

def generate_response(question,llm,api_key,temperature):
    llm = ChatOpenAI(api_key=api_key, model=llm,temperature=temperature)
    output_parser = StrOutputParser()
    chain = prompt | llm | output_parser
    
    answer = chain.invoke({"question":question})
    return answer

#Title of the app
st.title("Q&A Chatbot with OpenAI")

# Sidebar for settings
st.sidebar.title("Settings")
api_key = st.sidebar.text_input("Enter OpenAI API Key:",type="password")

#Dropdown to select various OpenAI Model
llm = st.sidebar.selectbox("Select an OpenAI model",["gpt-4o","gpt-4-turbo","gpt-4"])

# Adjust response parameters
temperature = st.sidebar.slider("temperature",min_value=0.0,max_value=1.0,value=0.7)
max_tokens = st.sidebar.slider("Max Tokens",min_value=50,max_value=300,value=150)

st.write("go ahead and ask any question")

user_input = st.text_input("You:")

if user_input:
    response = generate_response(user_input,llm,api_key=api_key,temperature=temperature)
    st.write(response)
else:
    st.write("Please provide the query.")