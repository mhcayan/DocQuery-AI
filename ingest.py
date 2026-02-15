from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

#load pdf. then dividie it into chunks. the create and save vector store locally
def process_pdf(file_path: str):
    # Load and Split pdf
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(pages)
    
    print(f"Loaded {len(pages)} pages.")
    print(f"Created {len(chunks)} text chunks.")
    
    # Initialize the Brain (Embeddings)
    model_name = "all-MiniLM-L6-v2"
    embeddings = HuggingFaceEmbeddings(model_name=model_name)
    
    # Create and Save the Vector Store
    vector_db = FAISS.from_documents(chunks, embeddings)
    vector_db.save_local("faiss_index")
    print("Vector store saved to 'faiss_index' folder!")
    
    return vector_db

DATA_PATH = "data/"
DB_FAISS_PATH = "faiss_index/"

import os
def create_vector_db():
    all_documents = []
    #iterate over the all the pdfs in data folder add them to all_documents
    for file in os.listdir(DATA_PATH):
        print(f"Processing: {file}")
        loader = PyPDFLoader(os.path.join(DATA_PATH, file))
        docs = loader.load()
        for doc in docs:
            doc.metadata["source_file"] = file
        all_documents.extend(docs)

    #split text
    text_splitter = RecursiveCharacterTextSplitter(chunk_size = 1000, chunk_overlap = 100)
    splits = text_splitter.split_documents(all_documents)

    #create embeddings and store
    embeddings = HuggingFaceEmbeddings(model_name = "all-MiniLM-L6-v2")
    db = FAISS.from_documents(splits, embeddings)
    db.save_local(DB_FAISS_PATH)
    

if __name__ == "__main__":
    create_vector_db()