import os
import tempfile
from typing import List

# --- Core LangChain Components ---
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
from langchain_huggingface import HuggingFaceEmbeddings 
from langchain_community.vectorstores import FAISS
from langchain_perplexity import ChatPerplexity
from langchain_core.prompts import PromptTemplate # <-- 1. ADD THIS IMPORT

# --- Classic (Legacy) Components ---
from langchain_classic.chains import ConversationalRetrievalChain
from langchain_classic.memory import ConversationBufferMemory


def load_pdfs(uploaded_files) -> List:
    """Load and extract text from multiple PDF files."""
    documents = []
    
    for uploaded_file in uploaded_files:
        # Save uploaded file to temporary location
        # Use .pdf suffix so PyPDFLoader knows how to handle it
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
        
        try:
            # Load PDF using PyPDFLoader
            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            documents.extend(docs)
        except Exception as e:
            print(f"Error loading PDF {uploaded_file.name}: {e}")
        finally:
            # Clean up temporary file
            os.unlink(tmp_path)
    
    return documents

def split_documents(documents) -> List:
    """Split documents into smaller chunks for processing."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    chunks = text_splitter.split_documents(documents)
    return chunks

def create_vector_store(chunks):
    """Create FAISS vector store from document chunks using free HuggingFace embeddings."""
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    
    vector_store = FAISS.from_documents(chunks, embeddings)
    return vector_store

def create_conversational_chain(vector_store, api_key: str):
    """Create a conversational retrieval chain with memory."""
    
    llm = ChatPerplexity(
        api_key=api_key,
        model="sonar", 
        temperature=0.7
    )
    
    # Create memory to maintain conversation context
    memory = ConversationBufferMemory(
        memory_key="chat_history", # This must match the key used in the chain
        return_messages=True,
        output_key="answer" # Specifies which key in the output dict contains the AI's response
    )
    
    # Create retriever from vector store
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3} # Retrieve top 3 relevant chunks
    )
    
    # --- 2. ADD THIS NEW PROMPT DEFINITION ---
    # Define a strict prompt template to force the LLM to use *only* the context
    _template = """
Use the following pieces of context to answer the question at the end.
You MUST answer only based on the provided context. If the context does not contain the answer, just say "I'm sorry, that information is not in the documents you provided."
Do not use any of your internal knowledge. Do not try to make up an answer.

Context:
{context}

Question:
{question}

Helpful Answer:"""
    
    QA_PROMPT = PromptTemplate(
        template=_template, 
        input_variables=["context", "question"]
    )
    # --- End of New Prompt Definition ---

    # Create conversational retrieval chain
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=retriever,
        memory=memory,
        return_source_documents=True, # Include source documents in the output
        verbose=False,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT} # <-- 3. PASS THE PROMPT HERE
    )
    
    return chain

def get_response(chain, query: str):
    """Get response from the conversational chain."""
    # The chain expects a dictionary with the 'question' key
    # This was changed from chain(...) to chain.invoke(...)
    result = chain.invoke({"question": query})
    return result["answer"], result.get("source_documents", [])




