import os
import gradio as gr
from dotenv import load_dotenv

# Updated Imports for LangChain 1.0+
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain

load_dotenv()

# Step 1: Google AI Embeddings
# Using gemini-embedding-001 (standard replacement for text-embedding-004)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

DB_DIR = "./db_google_ai"

if os.path.exists(DB_DIR):
    vector_db = Chroma(persist_directory=DB_DIR, embedding_function=embeddings)
else:
    if not os.path.exists("./data"):
        os.makedirs("./data")
        print("Notice: Created './data' folder. Add PDF files and restart.")

    loader = DirectoryLoader("./data", glob="*.pdf", loader_cls=PyPDFLoader)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = text_splitter.split_documents(docs)

    # In newer Chroma, we use the collection name and directory
    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=DB_DIR
    )

# Step 2: Gemini LLM (Gemini 1.5 Flash is efficient for RAG)
llm = ChatGoogleGenerativeAI(model="gemini-flash-latest")

# Step 3: Initialize RAG Chain with MMR
retriever = vector_db.as_retriever(
    search_type="mmr",
    search_kwargs={'k': 5, 'fetch_k': 10}
)

system_prompt = (
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, say that you don't know. "
    "\n\n"
    "{context}"
)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}")
])

# Create the chains using the updated functional approach
question_answer_chain = create_stuff_documents_chain(llm, prompt)
rag_chain = create_retrieval_chain(retriever, question_answer_chain)

# Step 4: Gradio Interface
def chat(query):
    # The output of create_retrieval_chain uses "answer" as the key
    response = rag_chain.invoke({"input": query})
    return response.get("answer", "I'm sorry, I couldn't find an answer.")

examples = [
    ["What is LEARNING OBJECTIVES of the uploaded documents AST1- and AST-2?"],
    ["what are the Title of the documents AST1- and AST-2"],
    ["Summarize the methodology or data sources used in these documents."],
    ["What is the difference between research code and production code?"],
    ["Explain the purpose of the data_manager.py file"],
    ["Which command should I run to install the project dependencies?"]
]

demo = gr.Interface(
    fn=chat,
    inputs=gr.Textbox(label="Ask a question about your documents"),
    outputs=gr.Textbox(label="Gemini RAG Response"),
    title="U4_Mini_Hackathon_Gemini RAG System",
    description="Ask questions about documents AST1/AST2 using MMR retrieval.",
    examples=examples
)

if __name__ == "__main__":
    demo.launch()
