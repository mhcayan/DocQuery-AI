from langchain_community.embeddings import HuggingFaceBgeEmbeddings

model_name = "all-MiniLM-L6-v2"
embeddings = HuggingFaceBgeEmbeddings(model_name = model_name)

text =  "How do I build an AI app?"
query_result = embeddings.embed_query(text)

print(f"Vector length : {len(query_result)}")
print(f"First 5 numbers: {query_result[:5]}")