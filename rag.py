# rag.py - FINAL WORKING VERSION
from langchain_qdrant import QdrantVectorStore
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from qdrant_client import QdrantClient
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings

load_dotenv()

# Setup
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

client = QdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))
collection_name = "physical_ai_book"

vectorstore = QdrantVectorStore(
    client=client,
    collection_name=collection_name,
    embedding=embeddings,
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

llm = ChatOllama(model="llama3.2:1b", temperature=0.2)

# Prompt
template = """You are an expert assistant for the book "Physical AI and Humanoid Robots – A 13-Week Course".

Answer using ONLY the provided context from the book.
If selected text is provided, focus heavily on explaining it.
Be accurate, clear, and cite sources when possible.

Context:
{context}

Selected text:
{selected_text}

Question: {question}

Answer:"""

prompt = ChatPromptTemplate.from_template(template)

def format_docs(docs):
    return "\n\n".join([
        f"Source: {d.metadata.get('source', 'Unknown')}\n{d.page_content.strip()}"
        for d in docs
    ])

# CRITICAL: Extract only the question for retrieval
# Selected text goes directly to prompt, bypassing embedding
chain = (
    {
        "context": RunnableLambda(lambda x: x["question"]) | retriever | format_docs,
        "question": RunnableLambda(lambda x: x["question"]),
        "selected_text": RunnableLambda(lambda x: x.get("selected_text", "None")),
    }
    | prompt
    | llm
    | StrOutputParser()
)

def run_rag_query(question: str, selected_text: str = "") -> str:
    return chain.invoke({
        "question": question,
        "selected_text": selected_text
    })