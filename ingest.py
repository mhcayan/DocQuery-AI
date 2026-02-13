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

if __name__ == "__main__":
    process_pdf("designing-data-intensive-applications.pdf")