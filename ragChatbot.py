import os

import pdfplumber
import streamlit as st
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)


def reset_chat():
    st.session_state.messages = []


if "messages" not in st.session_state:
    st.session_state.messages = []


st.header("My first chatbot")

if not OPENAI_API_KEY:
    st.error("Missing OPENAI_API_KEY. Add it to a .env file before using the chatbot.")
    st.stop()

with st.sidebar:
    st.title("your documents")
    file = st.file_uploader(
        "upload a file and start asking questions",
        type="pdf",
        on_change=reset_chat,
    )

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

if file is not None:
    with pdfplumber.open(file) as pdf:
        text=""
        for page in pdf.pages:
            text = text + (page.extract_text() or "") + "\n"

    # st.write(text)

    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n","\n","."," ",""],
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_text(text)
    # st.write(chunks)

    embeddings = OpenAIEmbeddings(
        model = "text-embedding-3-small",
        openai_api_key = OPENAI_API_KEY
    )

    vector_store = FAISS.from_texts(
        chunks,
        embeddings,
    )

    retriever = vector_store.as_retriever(
        search_type="mmr",
        search_kwargs={"k":4}
    )

    llm = ChatOpenAI(
        model="gpt-4o-mini",
        temperature=0.3,
        max_tokens=1000,
        openai_api_key=OPENAI_API_KEY

    )

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
    You are a precise, reliable AI assistant.

    Follow these rules:
    1. Answer the user's question directly.
    2. Use clear, structured reasoning.
    3. If context is provided, use only that context unless the user asks for general knowledge.
    4. If the answer is not in the context, say you do not know.
    5. Do not invent facts, citations, file names, or code.
    6. Keep the answer concise unless the user asks for detail.
    7. For code, provide working examples and mention required imports.
    """
        ),
        (
            "human",
            """
    Context:
    {context}

    Question:
    {question}
    """
        )
    ])

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )

    user_question = st.chat_input("Ask your question")

    if user_question:
        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.write(user_question)

        response = chain.invoke(user_question)
        st.session_state.messages.append({"role": "assistant", "content": response})
        with st.chat_message("assistant"):
            st.write(response)
else:
    st.info("Upload a PDF to enable questions.")
