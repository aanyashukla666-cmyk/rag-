import os
import re
import streamlit as st
from groq import Groq

from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

st.set_page_config(page_title="Board Game RAG", page_icon="🎲")

st.title("🎲 Board Game RAG Assistant")
st.write("Ask questions about Monopoly and Ticket to Ride.")

PROMPT_TEMPLATE = """
Answer using only the context below.
If the answer is not available, say you don't know.

Context:
{context}

Question: {question}
"""

@st.cache_resource
def load_documents():
    loader = PyPDFDirectoryLoader("data")
    documents = loader.load()

    if not documents:
        raise ValueError("No PDF documents found in data folder.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=80
    )

    return splitter.split_documents(documents)


def search_documents(question, chunks, k=5):
    words = set(re.findall(r"\b\w+\b", question.lower()))

    results = []

    for doc in chunks:
        content = doc.page_content.lower()
        score = sum(
            1 for word in words
            if len(word) > 2 and word in content
        )

        if score > 0:
            results.append((score, doc))

    results.sort(key=lambda x: x[0], reverse=True)

    return [doc for score, doc in results[:k]]


try:
    chunks = load_documents()
    st.success("Knowledge base loaded successfully!")

except Exception as e:
    st.error(f"Document error: {e}")
    st.stop()


question = st.text_input("Ask your question:")

if st.button("Get Answer") and question.strip():

    try:
        api_key = st.secrets["GROQ_API_KEY"]
    except Exception:
        api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        st.error("Groq API key is not configured.")
        st.stop()

    with st.spinner("Searching documents and generating answer..."):

        results = search_documents(question, chunks)

        if not results:
            st.warning("No relevant information found in the PDFs.")
            st.stop()

        context = "\n\n---\n\n".join(
            doc.page_content for doc in results
        )

        prompt = PROMPT_TEMPLATE.format(
            context=context,
            question=question
        )

        client = Groq(api_key=api_key)

        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {"role": "user", "content": prompt}
            ],
            temperature=0.2
        )

        answer = response.choices[0].message.content

    st.subheader("Answer")
    st.write(answer)

    st.subheader("Sources")

    for doc in results:
        st.write(
            f"- {os.path.basename(doc.metadata.get('source', 'Unknown'))}"
            f" — Page {doc.metadata.get('page', 'Unknown')}"
        )