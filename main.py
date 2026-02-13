from fastapi import FastAPI
from pydantic import BaseModel
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

#user request definition
class QueryRequest(BaseModel):
    question: str

#1. load the vector db. create retriver from the db
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vector_db = FAISS.load_local(
    "faiss_index",
    embeddings=embeddings,
    allow_dangerous_deserialization=True
)

retriever = vector_db.as_retriever(search_kwargs = {"k" : 3})

#2. initialize local LLM
llm = ChatOllama(model="llama3.2:1b")

#3. create prompt template
template = """
answer the question based on the following context:
{context}

question: {question}
"""

prompt = ChatPromptTemplate.from_template(template=template)

#4. define the RAG chain

def format_retriver_response(docs):
    return "\n\n".join([doc.page_content for doc in docs])

rag_chain = (
    {
        "context": retriever | format_retriver_response, 
        "question": RunnablePassthrough()
    } |
    prompt |
    llm |
    StrOutputParser()
)


app = FastAPI()

@app.get("/")
def home():
    return {"status":"online", "chunks":vector_db.index.ntotal}


@app.post("/ask")
def ask_ai(request: QueryRequest):
    
    llm_response = rag_chain.invoke(request.question)
    return {"answer" : llm_response}