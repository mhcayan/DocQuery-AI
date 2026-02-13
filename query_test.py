from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

#load the locally stored vector db, then lookup the query in that db
def search_test(query : str):

    # oad the same "Brain" (Embeddings mode)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # 2. Load the Vector Store
    vector_db = FAISS.load_local("faiss_index", 
                                 embeddings=embeddings, 
                                 allow_dangerous_deserialization=True
                                 )
    print(f"chunks : {vector_db.index.ntotal}")
    # 3. Search the Vector Store with the query
    results = vector_db.similarity_search(query, k=3)  # Adjust 'k' for more/fewer results

    print(f"🔍 Search results for query: '{query}'")
    print("-" * 30)
    for i, doc in enumerate(results):
        print(f"Result {i + 1} (Page {doc.metadata.get('page', 'Unknown')}):")
        print(f"{doc.page_content[:300]}...")
        print("-" * 30)

if __name__ == "__main__":
    search_test("What is Big Data?")



