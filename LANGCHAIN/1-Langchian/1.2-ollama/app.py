
import os
from dotenv import load_dotenv

import streamlit as st

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# --------------------------------------------------
# 1. Load environment variables
# --------------------------------------------------

load_dotenv()

# --------------------------------------------------
# 2. LangSmith tracking configuration
# --------------------------------------------------

langsmith_api_key = os.getenv("LANGCHAIN_API_KEY")
langsmith_project = os.getenv("LANGCHAIN_PROJECT")

if langsmith_api_key:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = langsmith_api_key
    os.environ["LANGCHAIN_PROJECT"] = (
        langsmith_project or "ollama-streamlit-demo"
    )

# --------------------------------------------------
# 3. Streamlit application
# --------------------------------------------------

st.title("LangChain Demo with Ollama")

# --------------------------------------------------
# 4. Prompt template
# --------------------------------------------------

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant. "
            "Please respond to the question asked."
        ),
        (
            "human",
            "Question: {question}"
        )
    ]
)

# --------------------------------------------------
# 5. Initialize Ollama Chat Model
# --------------------------------------------------

llm = ChatOllama(
    model="llama3.2:1b",
    temperature=0.3,
    base_url="http://localhost:11434"
)

# --------------------------------------------------
# 6. Output parser
# --------------------------------------------------

output_parser = StrOutputParser()

# --------------------------------------------------
# 7. Build LCEL chain
# --------------------------------------------------

chain = prompt | llm | output_parser

# --------------------------------------------------
# 8. User input
# --------------------------------------------------

input_text = st.text_input(
    "What question do you have in mind?"
)

# --------------------------------------------------
# 9. Invoke chain
# --------------------------------------------------

if input_text:

    with st.spinner("Generating response..."):

        try:
            response = chain.invoke(
                {"question": input_text}
            )

            st.write(response)

        except Exception as e:
            st.error(f"Error: {e}")
