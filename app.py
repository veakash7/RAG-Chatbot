import os
import streamlit as st
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from rag_engine import build_or_refresh_vector_store, get_existing_vector_store

st.set_page_config(page_title="Production CPU Bot", page_icon="⚡", layout="centered")
st.title("Chatbot (in progress)")

# --- SIDEBAR RESTRICTED STRICTLY TO HISTORICAL LOGS ---
st.sidebar.header("📜 Chat History")
if "messages" not in st.session_state:
    st.session_state.messages = []

if st.sidebar.button("🗑️ Clear History"):
    st.session_state.messages = []
    st.rerun()

# --- RUNTIME CORE OPTIMIZATION ---
@st.cache_resource
def load_optimized_llm():
    return Ollama(
        base_url="http://localhost:11434", 
        model="phi3",
        temperature=0.0,    
        num_ctx=2048,        
        num_thread=2        
    )

llm = load_optimized_llm()
retriever = get_existing_vector_store()

# --- ONE-SHOT DIRECT PROMPT (ZERO FLUFF) ---
raw_prompt = """Task: Answer the question directly using ONLY the context blocks provided. 
Rules: Do NOT use phrases like "based on the context" or "according to the documents." Give the raw, direct fact immediately.

Example:
Context: Cristiano Ronaldo signed with Al-Nassr FC in 2023.
Question: Who does Ronaldo play for?
Answer: Al-Nassr FC.

Now your turn:
Context: {context}
Question: {question}
Answer:"""

prompt = ChatPromptTemplate.from_template(raw_prompt)

if retriever:
    rag_chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
else:
    rag_chain = None

# Render active chat history logs in UI
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# --- UNIFIED CHAT INTERACTION LAYER ---
if user_input := st.chat_input("Ask a question OR paste a website link to index it..."):
    
    # 1. USER-DRIVEN RUNTIME INGESTION PATH (URL Detection)
    if user_input.strip().startswith(("http://", "https://")):
        st.session_state.messages.append({"role": "user", "content": f"🌐 System Ingestion: {user_input}"})
        with st.chat_message("user"):
            st.markdown(f"🌐 Indexing Link: {user_input}")
            
        with st.chat_message("assistant"):
            with st.spinner("Scraping and updating vector storage files..."):
                retriever = build_or_refresh_vector_store(web_urls=[user_input.strip()])
                response = "✅ Link successfully indexed! Ask me anything about it."
                st.markdown(response)
                
        st.session_state.messages.append({"role": "assistant", "content": response})
        st.rerun() 

    # 2. STANDARD CHAT CONVERSATION PATH (Direct Pass-through)
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Streaming response from CPU cores..."):
            if rag_chain:
                # ✅ FIX: We pass user_input DIRECTLY to the chain. No rewriter loop corruption.
                response = st.write_stream(rag_chain.stream(user_input))
            else:
                response = st.write_stream(llm.stream(user_input))
                
    st.session_state.messages.append({"role": "assistant", "content": response})