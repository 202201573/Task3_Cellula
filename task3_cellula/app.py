import os
from typing import List

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TXT_PATH = os.path.join(BASE_DIR, "about_me.txt")
DB_DIR = os.path.join(BASE_DIR, "chroma_db")
COLLECTION = "about_me"

TOP_K = 3  

def build_vectorstore() -> Chroma:
    docs = TextLoader(TXT_PATH, encoding="utf-8").load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=350,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " "]
    )
    chunks = splitter.split_documents(docs)

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR,
        collection_name=COLLECTION,
    )

    return vectorstore

def dedupe_docs(docs: List) -> List:
    unique = []
    seen = set()
    for d in docs:
        content = d.page_content.strip()
        if content not in seen:
            seen.add(content)
            unique.append(d)
    return unique

def main():
    if not os.path.exists(TXT_PATH):
        raise FileNotFoundError(
            f"Can't find {TXT_PATH}. Put your txt file next to app.py"
        )

    vectorstore = build_vectorstore()

    retriever = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={"k": TOP_K, "fetch_k": 15}
    )

    print("RAG bot ready (offline). Ask questions about you. Type 'exit' to quit.\n")

    while True:
        q = input("You: ").strip()
        if q.lower() in ("exit", "quit"):
            break

        docs = retriever.invoke(q)
        docs = dedupe_docs(docs)

        if not docs:
            print("\nAssistant: I don't know based on the file.\n")
            continue

        q_lower = q.lower()
        docs = sorted(
            docs,
            key=lambda d: q_lower not in d.page_content.lower()
        )

        print("\nAssistant (from file context):")

        for i, doc in enumerate(docs, start=1):
            print(f"\n--- Source {i} ---\n{doc.page_content}\n")

        print("(Answer is grounded strictly in your text file.)\n")


if __name__ == "__main__":
    main()