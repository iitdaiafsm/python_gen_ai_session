import os
import io
import json
import contextlib
import streamlit as st
import pandas as pd
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage

# -----------------------------
# Load API Key
# -----------------------------
load_dotenv()
DEFAULT_API_KEY = os.getenv("OPENAI_API_KEY")

st.set_page_config(page_title="Predictive Maintenance Chatbot", layout="wide")
st.title("🔧 Predictive Maintenance CSV Chatbot")

# Sidebar Settings
st.sidebar.header("Settings")

api_key = st.sidebar.text_input(
    "Enter OpenAI API Key:",
    type="password",
    value=DEFAULT_API_KEY if DEFAULT_API_KEY else ""
)

model_name = st.sidebar.selectbox("Select Model", ["gpt-4o", "gpt-4-turbo"])
temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.0)

# -----------------------------
# Load CSV Dataset
# -----------------------------
@st.cache_data
def load_csv():
    return pd.read_csv("predictive_maintenance.csv")

df = load_csv()

st.write("### Dataset Preview")
st.dataframe(df.head())

if not api_key:
    st.warning("⚠️ Please enter your OpenAI API key.")
    st.stop()

llm = ChatOpenAI(model=model_name, temperature=temperature, api_key=api_key)

# -----------------------------
# Tool: run pandas/python on df
# -----------------------------
def run_pandas(code: str) -> str:
    """
    Execute python code with access to df (pandas DataFrame).
    Must print output (or return a string) to show results.
    """
    local_vars = {"df": df, "pd": pd}

    stdout = io.StringIO()
    try:
        with contextlib.redirect_stdout(stdout):
            exec(code, {}, local_vars)

        out = stdout.getvalue().strip()
        if not out:
            # If code didn't print, try to return a common variable if present
            for key in ["result", "output", "answer"]:
                if key in local_vars:
                    return str(local_vars[key])
            return "✅ Code executed successfully (no printed output)."
        return out

    except Exception as e:
        return f"❌ Python error: {e}"

tools = [
    {
        "type": "function",
        "function": {
            "name": "run_pandas",
            "description": "Run python/pandas code on the dataframe df to answer the user's question. Use print(...) to show results.",
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code using df (pandas DataFrame). Must print results."}
                },
                "required": ["code"],
            },
        },
    }
]

SYSTEM_PROMPT = """
You are a data analyst chatbot. You have access to a pandas dataframe called df.
Answer the user's question about the dataset.

Rules:
- If computation is needed, call the tool run_pandas with python code using df.
- Keep code minimal and safe (no file/network access).
- Always print final results in the code.
- After tool results, summarize clearly for the user.
"""


# -----------------------------
# Chat History
# -----------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # store dicts: {role, content}

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# -----------------------------
# Chat loop with tool calling
# -----------------------------
user_input = st.chat_input("Ask any question about the dataset...")

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):

            # Build message list for LLM
            lc_messages = [SystemMessage(content=SYSTEM_PROMPT)]
            for m in st.session_state.messages:
                if m["role"] == "user":
                    lc_messages.append(HumanMessage(content=m["content"]))
                else:
                    lc_messages.append(HumanMessage(content=f"Assistant: {m['content']}"))

            # First model call (may request tool)
            response = llm.bind_tools(tools).invoke(lc_messages)

            # If tool calls exist, run them and send back tool results
            if getattr(response, "tool_calls", None):
                tool_outputs = []
                for call in response.tool_calls:
                    name = call["name"]
                    args = call["args"]
                    if name == "run_pandas":
                        tool_result = run_pandas(args["code"])
                        tool_outputs.append(
                            ToolMessage(content=tool_result, tool_call_id=call["id"])
                        )

                # Second model call: final answer using tool results
                final = llm.invoke(lc_messages + [response] + tool_outputs)
                answer = final.content
            else:
                # No tool needed, direct answer
                answer = response.content

            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})
