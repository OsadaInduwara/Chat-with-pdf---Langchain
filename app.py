import streamlit as st
import os
from dotenv import load_dotenv
from utils import (
    load_pdfs,
    split_documents,
    create_vector_store,
    create_conversational_chain,
    get_response
)

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="PDF Chat Tool",
    layout="wide"
)

# Initialize session state variables
if "conversation_chain" not in st.session_state:
    st.session_state.conversation_chain = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pdfs_processed" not in st.session_state:
    st.session_state.pdfs_processed = False

# Title
st.title("PDF Chat Tool with LangChain")
st.markdown("Upload PDFs and chat with them using Perplexity AI")

# --- Sidebar for PDF upload and processing ---
with st.sidebar:
    st.header("Upload PDFs")
    
    # API Key input
    api_key = st.text_input(
        "Perplexity API Key",
        type="password",
        value=os.getenv("PERPLEXITY_API_KEY", "")
    )
    
    # File uploader
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=['pdf'],
        accept_multiple_files=True
    )
    
    # Process button
    if st.button("Process PDFs"):
        if not api_key:
            st.error("Please provide Perplexity API key")
        elif not uploaded_files:
            st.error("Please upload at least one PDF file")
        else:
            with st.spinner("Processing PDFs... This may take a moment."):
                try:
                    # Load PDFs
                    documents = load_pdfs(uploaded_files)
                    st.success(f"Loaded {len(documents)} pages from {len(uploaded_files)} PDF(s)")
                    
                    # Split into chunks
                    chunks = split_documents(documents)
                    st.success(f"Split into {len(chunks)} text chunks")
                    
                    # Create vector store
                    vector_store = create_vector_store(chunks)
                    st.success("Created vector embeddings")
                    
                    # Create conversational chain
                    st.session_state.conversation_chain = create_conversational_chain(
                        vector_store, 
                        api_key
                    )
                    st.session_state.pdfs_processed = True
                    # Clear chat history on new PDF processing
                    st.session_state.chat_history = []
                    
                    st.success("PDFs processed successfully! You can now chat.")
                    
                except Exception as e:
                    st.error(f"Error processing PDFs: {str(e)}")
                    st.exception(e) # Show full traceback
    
    # Display uploaded files
    if uploaded_files:
        st.markdown("### Uploaded Files")
        for file in uploaded_files:
            st.text(f"- {file.name}")

# --- Main chat interface ---
if st.session_state.pdfs_processed:
    st.markdown("### Chat with your PDFs")
    
    # Display chat history
    chat_container = st.container()
    with chat_container:
        for message in st.session_state.chat_history:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
    
    # Chat input
    user_query = st.chat_input("Ask a question about your PDFs")
    
    if user_query:
        # Add user message to history and display it
        st.session_state.chat_history.append({
            "role": "user",
            "content": user_query
        })
        with st.chat_message("user"):
            st.markdown(user_query)
        
        # Get response
        with st.spinner("Thinking..."):
            try:
                answer, sources = get_response(
                    st.session_state.conversation_chain,
                    user_query
                )
                
                # Add assistant response to history and display it
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": answer
                })
                with st.chat_message("assistant"):
                    st.markdown(answer)
                    
                    # Optionally display sources
                    if sources:
                        with st.expander("Show Sources"):
                            for i, doc in enumerate(sources):
                                st.write(f"**Source {i+1} (Page {doc.metadata.get('page', 'N/A')
                                }):**")
                                st.caption(f"{doc.page_content[:200]}...")
                                
            except Exception as e:
                st.error(f"Error generating response: {str(e)}")
    
else:
    st.info("Please upload and process PDFs from the sidebar to start chatting")

