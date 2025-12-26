import os
import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin, urlparse
from dotenv import load_dotenv
load_dotenv()
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import UnstructuredHTMLLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from langchain_ollama import OllamaEmbeddings
from qdrant_client.http.models import Distance, VectorParams

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

client = QdrantClient(url=os.getenv("QDRANT_URL"), api_key=os.getenv("QDRANT_API_KEY"))
collection_name = "physical_ai_book"

if not client.collection_exists(collection_name):
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=768, distance=Distance.COSINE),  # ← Fixed to 768
    )

def get_all_doc_links():
    return {
        "https://course-book-three.vercel.app/docs/intro",
        "https://course-book-three.vercel.app/docs/topic-overview",
        "https://course-book-three.vercel.app/docs/hardware-requirements",
        "https://course-book-three.vercel.app/docs/assessments",
        "https://course-book-three.vercel.app/docs/glossary",
        "https://course-book-three.vercel.app/docs/module-1-foundations/chapter-1",
        "https://course-book-three.vercel.app/docs/module-1-foundations/chapter-2",
        "https://course-book-three.vercel.app/docs/module-1-foundations/chapter-3",
        "https://course-book-three.vercel.app/docs/module-1-foundations/chapter-4",
        "https://course-book-three.vercel.app/docs/module-1-foundations/chapter-5",
        "https://course-book-three.vercel.app/docs/module-2-robotics-basics/chapter-1-dof-joint-types",
        "https://course-book-three.vercel.app/docs/module-2-robotics-basics/chapter-2-kinematics",
        "https://course-book-three.vercel.app/docs/module-2-robotics-basics/chapter-3-dynamics-torque",
        "https://course-book-three.vercel.app/docs/module-2-robotics-basics/chapter-4",
        "https://course-book-three.vercel.app/docs/module-3-ai-integration/chapter-1-rl-physical-worlds",
        "https://course-book-three.vercel.app/docs/module-3-ai-integration/chapter-2-kinematics",
        "https://course-book-three.vercel.app/docs/module-3-ai-integration/chapter-3-imitation-learning",
        "https://course-book-three.vercel.app/docs/module-3-ai-integration/chapter-4-llm-robot-brains",
        "https://course-book-three.vercel.app/docs/module-3-ai-integration/chapter-5-training-envs",
        "https://course-book-three.vercel.app/docs/module-4-humanoid-design/chapter-1",
        "https://course-book-three.vercel.app/docs/module-4-humanoid-design/chapter-2",
        "https://course-book-three.vercel.app/docs/module-4-humanoid-design/chapter-3",
        "https://course-book-three.vercel.app/docs/module-4-humanoid-design/chapter-4",
        "https://course-book-three.vercel.app/docs/module-5-control-navigation",
        "https://course-book-three.vercel.app/docs/module-5-control-navigation/chapter-1",
        "https://course-book-three.vercel.app/docs/module-5-control-navigation/chapter-2",
        "https://course-book-three.vercel.app/docs/module-5-control-navigation/chapter-3",
        "https://course-book-three.vercel.app/docs/module-5-control-navigation/chapter-4",
        "https://course-book-three.vercel.app/docs/module-5-control-navigation/chapter-5",
        "https://course-book-three.vercel.app/docs/module-6-applications-ethics/humanoid-robots-comparison",
        "https://course-book-three.vercel.app/docs/module-6-applications-ethics/real-deployments",
        "https://course-book-three.vercel.app/docs/module-6-applications-ethics/economic-impact",
        "https://course-book-three.vercel.app/docs/module-6-applications-ethics/ethical-frameworks",
        "https://course-book-three.vercel.app/docs/module-6-applications-ethics/safety-standards"
    }

doc_urls = get_all_doc_links()
print(f"Found {len(doc_urls)} pages to ingest.")

documents = []
for url in doc_urls:
    try:
        response = requests.get(url, headers={"User-Agent": "BookBot/1.0"})
        html_path = f"temp_{urlparse(url).path.replace('/', '_')}.html"
        with open(html_path, "w", encoding="utf-8") as f:
            f.write(response.text)
        
        loader = UnstructuredHTMLLoader(html_path)
        docs = loader.load()
        for doc in docs:
            doc.metadata["source"] = url
        documents.extend(docs)
        
        os.remove(html_path)
        print(f"Ingested: {url}")
    except Exception as e:
        print(f"Error on {url}: {e}")

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
chunks = text_splitter.split_documents(documents)

print(f"Generated {len(chunks)} chunks. Preparing to upload to Qdrant...")

# Delete old collection if exists
if client.collection_exists(collection_name):
    print(f"Deleting old collection {collection_name}...")
    client.delete_collection(collection_name)
    import time
    time.sleep(5)  # Wait for deletion

# Create new collection
print(f"Creating new collection {collection_name} with 384 dimensions...")
client.create_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(size=384, distance=Distance.COSINE),
)

# Upload in batches
print("Uploading chunks to Qdrant in batches to avoid timeouts...")

batch_size = 50
for i in range(0, len(chunks), batch_size):
    batch = chunks[i:i + batch_size]
    vectorstore = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
    )
    vectorstore.add_documents(batch)
    print(f"Uploaded batch {i//batch_size + 1}/{(len(chunks)-1)//batch_size + 1} ({len(batch)} chunks)")

# Final check
count = client.count(collection_name=collection_name)
print(f"✅ Success! {count.count} points ingested into Qdrant with 384-dim embeddings!")