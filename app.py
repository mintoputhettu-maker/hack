import streamlit as st
import os
import json
from typing import TypedDict, List, Annotated
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_community.tools import DuckDuckGoSearchRun
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
import re

def parse_file(uploaded_file):
    name = uploaded_file.name
    content = ""
    try:
        if name.endswith(".pdf"):
            import pypdf
            reader = pypdf.PdfReader(uploaded_file)
            pages_text = []
            for page in reader.pages:
                text = page.extract_text()
                if text:
                    pages_text.append(text)
            content = "\n".join(pages_text)
        elif name.endswith(".csv"):
            content = uploaded_file.getvalue().decode("utf-8", errors="ignore")
        elif name.endswith(".json"):
            content = uploaded_file.getvalue().decode("utf-8", errors="ignore")
        else: # txt, md, etc.
            content = uploaded_file.getvalue().decode("utf-8", errors="ignore")
    except Exception as e:
        content = f"Error reading file {name}: {str(e)}"
    return {"name": name, "content": content}

def chunk_document(doc, chunk_size=800, overlap=200):
    text = doc["content"]
    name = doc["name"]
    chunks = []
    if not text:
        return chunks
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end]
        chunks.append({
            "source": name,
            "text": chunk_text
        })
        start += (chunk_size - overlap)
        if start >= len(text):
            break
    return chunks

def retrieve_relevant_chunks(query, chunks, top_k=4):
    query_terms = set(re.findall(r'\w+', query.lower()))
    stopwords = {"the", "a", "an", "and", "or", "but", "in", "on", "at", "to", "for", "with", "is", "are", "was", "were", "of", "it", "this", "that", "how", "what", "where", "why", "who", "which"}
    query_terms = query_terms - stopwords
    
    if not query_terms or not chunks:
        return chunks[:top_k]
        
    scored_chunks = []
    for chunk in chunks:
        chunk_text_lower = chunk["text"].lower()
        score = 0
        for term in query_terms:
            score += chunk_text_lower.count(term)
        scored_chunks.append((score, chunk))
        
    scored_chunks.sort(key=lambda x: x[0], reverse=True)
    matched = [chunk for score, chunk in scored_chunks if score > 0]
    if matched:
        return matched[:top_k]
    return chunks[:top_k]

# ----------------------------------------------------------------------
# 1. STATE DEFINITION & INITIALIZATION
# ----------------------------------------------------------------------
class AgentState(TypedDict):
    """Holds the conversation state and routing metrics for LangGraph."""
    messages: Annotated[List[BaseMessage], add_messages]
    route_decision: str       # "general", "web_search", or "rag"
    search_results: str       # Stores raw data pulled from external tools
    response_metadata: dict   # Tracks system execution metrics

# Page config (must be the first Streamlit command)
st.set_page_config(page_title="Perplexity Engine Clone", page_icon="🔍", layout="wide")

# Inject Custom Premium Styles
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&family=Inter:wght@300;400;500;600&display=swap');

/* Main app view container styling */
html {
    scroll-behavior: smooth !important;
}

.stApp {
    background-color: #0b0f19 !important;
    color: #f8fafc !important;
    font-family: 'Inter', sans-serif !important;
}

/* Sidebar styling */
[data-testid="stSidebar"] {
    background-color: #0f172a !important;
    border-right: 1px solid #1e293b !important;
}

/* Chat container message bubbles */
[data-testid="stChatMessage"] {
    background-color: rgba(30, 41, 59, 0.4) !important;
    border: 1px solid rgba(255, 255, 255, 0.05) !important;
    border-radius: 16px !important;
    padding: 1.5rem !important;
    margin-bottom: 1.2rem !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.15) !important;
    backdrop-filter: blur(10px) !important;
    transition: all 0.3s ease !important;
}

[data-testid="stChatMessage"]:hover {
    border-color: rgba(56, 189, 248, 0.3) !important;
    box-shadow: 0 4px 25px rgba(56, 189, 248, 0.05) !important;
}

/* Sidebar styling overrides */
div[data-testid="stSidebarCollapseButton"] {
    color: #f8fafc !important;
}

/* Custom titles and badges */
.main-header {
    font-family: 'Outfit', sans-serif;
    font-weight: 700;
    font-size: 2.8rem;
    letter-spacing: -0.02em;
    background: linear-gradient(135deg, #38bdf8 0%, #818cf8 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.1rem;
    margin-top: -1rem;
}

.sub-header {
    color: #94a3b8;
    font-size: 1.1rem;
    margin-bottom: 2rem;
    font-weight: 400;
}

.route-pill {
    background-color: rgba(56, 189, 248, 0.1) !important;
    color: #38bdf8 !important;
    border: 1px solid rgba(56, 189, 248, 0.2) !important;
    padding: 0.25rem 0.75rem !important;
    border-radius: 9999px !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    display: inline-block !important;
    margin-bottom: 0.75rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.05em !important;
}

/* Streamlit elements overrides */
.stButton>button {
    background: linear-gradient(135deg, #38bdf8 0%, #6366f1 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.5rem !important;
    transition: all 0.2s ease !important;
}

.stButton>button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 4px 12px rgba(56, 189, 248, 0.3) !important;
}

input[type="text"] {
    background-color: #0f172a !important;
    border: 1px solid #334155 !important;
    color: #f8fafc !important;
    border-radius: 8px !important;
}

/* Custom source box */
.source-card {
    background-color: rgba(15, 23, 42, 0.6);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 8px;
    padding: 0.75rem;
    margin-top: 0.5rem;
    margin-bottom: 0.5rem;
}

/* Active document file chips above chat input */
.file-chip {
    background-color: rgba(56, 189, 248, 0.1) !important;
    color: #38bdf8 !important;
    border: 1px solid rgba(56, 189, 248, 0.2) !important;
    padding: 0.2rem 0.6rem !important;
    border-radius: 6px !important;
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    display: inline-flex !important;
    align-items: center !important;
    gap: 4px !important;
    margin-right: 0.5rem !important;
    margin-bottom: 0.5rem !important;
    font-family: 'Inter', sans-serif !important;
}

/* Make sidebar buttons compact */
div[data-testid="stSidebar"] .stButton > button {
    padding: 0.2rem 0.4rem !important;
    font-size: 0.8rem !important;
    line-height: 1 !important;
    background: transparent !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    color: #94a3b8 !important;
    min-height: auto !important;
    height: auto !important;
}
div[data-testid="stSidebar"] .stButton > button:hover {
    color: #f8fafc !important;
    border-color: rgba(56, 189, 248, 0.5) !important;
    background: rgba(56, 189, 248, 0.1) !important;
}
</style>
""", unsafe_allow_html=True)

# Validate API Key presence
# Sidebar Configuration Expander
config_expander = st.sidebar.expander("⚙️ API Configuration", expanded=True)

env_key = os.environ.get("GROQ_API_KEY", "")

if "edit_api_key" not in st.session_state:
    st.session_state.edit_api_key = not bool(env_key)

with config_expander:
    if st.session_state.edit_api_key or not env_key:
        groq_api_key = st.text_input(
            "Enter Groq API Key", 
            value=env_key,
            type="password", 
            help="Get your API key from https://console.groq.com/keys"
        )
        if st.button("Save API Key"):
            if groq_api_key:
                os.environ["GROQ_API_KEY"] = groq_api_key
                st.session_state.edit_api_key = False
                st.rerun()
    else:
        st.success("✅ Groq API Connected")
        if st.button("Change API Key"):
            st.session_state.edit_api_key = True
            st.rerun()

# If no key is set anywhere, block main content execution
if not os.environ.get("GROQ_API_KEY"):
    st.markdown("<h1 class='main-header'>🔍 Perplexity Answering Engine</h1>", unsafe_allow_html=True)
    st.markdown("<p class='sub-header'>Powered by LangGraph + Groq + Streamlit Tool Routing Architecture</p>", unsafe_allow_html=True)
    st.info("💡 Please enter your Groq API Key in the sidebar expander to activate the answering engine.")
    st.stop()

# Initialize our low-latency open-source models via Groq
# Llama-3.1-8b is blazing fast for structural intents, Llama-3.3-70b handles rich synthesis
router_llm = ChatGroq(model_name="llama-3.1-8b-instant", temperature=0.0)
synthesis_llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0.3)
search_tool = DuckDuckGoSearchRun()

# ----------------------------------------------------------------------
# 2. LANGGRAPH NODE WORKFLOWS
# ----------------------------------------------------------------------

def intent_router_node(state: AgentState):
    """The 'Brain' node.

    Analyzes intent to prevent executing tools unnecessarily.
    """
    last_message = state["messages"][-1].content
    
    # Get uploaded and selected files to help router decide
    uploaded_docs = st.session_state.get("uploaded_docs", [])
    active_files_list = [doc["name"] for doc in uploaded_docs if st.session_state.get(f"active_doc_{doc['name']}", True)]
    if active_files_list:
        files_context = f"\nCurrently uploaded and selected files in the system: {', '.join(active_files_list)}. Route to 'rag' if the user asks about these files or references them."
    else:
        files_context = "\nCurrently, no custom files are selected or uploaded. Route to 'general' or 'web_search' instead of 'rag' unless they explicitly ask for file/enterprise knowledge."
        
    router_prompt = ChatPromptTemplate.from_messages([
        ("system", (
            "You are an expert query router. Classify the user input into exactly ONE of these categories:\n"
            "- 'general': For casual talk, greetings, math, code generation, or general reasoning.\n"
            "- 'web_search': For real-time updates, news, weather, current events, or factual lookups.\n"
            "- 'rag': For queries explicitly targeting proprietary enterprise knowledge bases, uploaded documents, or files.\n\n"
            f"Context:{files_context}\n\n"
            "Respond with a raw valid JSON object containing exactly one key: 'choice'."
        )),
        ("human", "{user_input}")
    ])
    
    # Execute routing call
    chain = router_prompt | router_llm
    response = chain.invoke({"user_input": last_message})
    
    # Robust parsing
    try:
        content = response.content.strip()
        # Remove code blocks if present
        if content.startswith("```"):
            lines = content.split("\n")
            if lines[0].startswith("```"):
                lines = lines[1:]
            if lines[-1].startswith("```"):
                lines = lines[:-1]
            content = "\n".join(lines).strip()
            
        # Try JSON search first
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            try:
                decision = json.loads(json_match.group(0)).get("choice", "general")
            except Exception:
                decision = "general"
        else:
            try:
                decision = json.loads(content).get("choice", "general")
            except Exception:
                # Text-matching fallback
                content_lower = content.lower()
                if "web_search" in content_lower:
                    decision = "web_search"
                elif "rag" in content_lower:
                    decision = "rag"
                else:
                    decision = "general"
    except Exception:
        decision = "general"
        
    return {"route_decision": decision}


def web_search_node(state: AgentState):
    """Executes search queries using DuckDuckGoSearchResults and stores structured results with links."""
    last_message = state["messages"][-1].content
    existing_results = state.get("search_results", "")
    existing_metadata = state.get("response_metadata", {})
    existing_sources = existing_metadata.get("sources", []) if isinstance(existing_metadata, dict) else []
    
    try:
        from langchain_community.tools import DuckDuckGoSearchResults
        import re
        
        search = DuckDuckGoSearchResults(max_results=5)
        results_str = search.invoke(last_message)
        
        # Parse output pattern 'snippet: ..., title: ..., link: ...'
        matches = re.findall(r'snippet:\s*(.*?),\s*title:\s*(.*?),\s*link:\s*(https?://\S+?)(?=,\s*snippet:|$)', results_str)
        
        formatted_text = []
        new_sources = []
        for snippet, title, link in matches:
            link = link.rstrip(',')
            formatted_text.append(f"Title: {title}\nURL: {link}\nContent: {snippet}")
            new_sources.append({"title": title, "url": link})
            
        if not formatted_text:
            # Fallback to general search run if regex format matches nothing
            from langchain_community.tools import DuckDuckGoSearchRun
            search_run = DuckDuckGoSearchRun()
            fallback_res = search_run.invoke(last_message)
            formatted_text.append(f"Content: {fallback_res}")
            
        new_results = "\n\n".join(formatted_text)
        
        # Accumulate results
        combined_results = f"{existing_results}\n\n=== Web Search Results ===\n{new_results}" if existing_results else new_results
        combined_sources = existing_sources + new_sources
        
        return {"search_results": combined_results, "response_metadata": {"sources": combined_sources}}
    except Exception as e:
        error_results = f"Search tool experienced an error: {str(e)}"
        combined_results = f"{existing_results}\n\n{error_results}" if existing_results else error_results
        return {"search_results": combined_results, "response_metadata": {"sources": existing_sources}}


def rag_retrieval_node(state: AgentState):
    """RAG Retrieval Node.
    
    Reads uploaded documents from st.session_state, chunks them,
    and retrieves the most relevant chunks using simple text search.
    """
    last_message = state["messages"][-1].content
    existing_results = state.get("search_results", "")
    existing_metadata = state.get("response_metadata", {})
    existing_sources = existing_metadata.get("sources", []) if isinstance(existing_metadata, dict) else []
    
    # Check if documents are uploaded and selected in session state
    uploaded_docs = st.session_state.get("uploaded_docs", [])
    active_docs = [doc for doc in uploaded_docs if st.session_state.get(f"active_doc_{doc['name']}", True)]
    
    if not active_docs:
        return {"search_results": existing_results, "response_metadata": {"sources": existing_sources}}
        
    # Chunk all active documents
    all_chunks = []
    for doc in active_docs:
        all_chunks.extend(chunk_document(doc))
        
    if not all_chunks:
        return {"search_results": existing_results, "response_metadata": {"sources": existing_sources}}
        
    # Retrieve top chunks
    relevant_chunks = retrieve_relevant_chunks(last_message, all_chunks, top_k=4)
    
    if not relevant_chunks:
        # Fallback to top chunks of the first document if no keywords matched
        relevant_chunks = all_chunks[:3]
        
    # Format chunks beautifully for the LLM
    formatted_results = []
    for i, chunk in enumerate(relevant_chunks):
        formatted_results.append(
            f"--- Chunk {i+1} (Source: {chunk['source']}) ---\n"
            f"{chunk['text'].strip()}"
        )
        
    context_str = "\n\n".join(formatted_results)
    
    # Extract sources
    new_sources = []
    seen = set()
    for chunk in relevant_chunks:
        if chunk["source"] not in seen:
            new_sources.append({"title": chunk["source"], "url": "local"})
            seen.add(chunk["source"])
            
    combined_results = f"{existing_results}\n\n=== Local Document Context ===\n{context_str}" if existing_results else f"=== Local Document Context ===\n{context_str}"
    combined_sources = existing_sources + new_sources
    
    return {"search_results": combined_results, "response_metadata": {"sources": combined_sources}}


def response_synthesis_node(state: AgentState):
    """Synthesizes historical messages and gathered context into a unified output."""
    messages = state["messages"]
    decision = state.get("route_decision", "general")
    context = state.get("search_results", "No external context pulled.")
    
    if decision == "rag":
        system_instructions = (
            "You are a Perplexity-style answering engine. The user has uploaded files and asked a query.\n"
            "You must structure your answer exactly as follows:\n"
            "1. First, provide a brief, clear explanation of what the uploaded file(s) say regarding the query.\n"
            "2. After that, do not write a long synthesis of the web search text. Instead, list the related web search titles and URLs as clickable markdown links (e.g. - [Title](URL)) under a '🌐 Related Web Resources' section at the bottom.\n\n"
            f"Retrieved Context:\n{context}\n\n"
            "Remember: First explain the local document context briefly, and then only show the related web search links at the end."
        )
    elif decision == "web_search":
        system_instructions = (
            f"You are a Perplexity-style generative answering engine. Generate an answer "
            f"grounded tightly in the following retrieved context:\n\n{context}\n\n"
            f"Be precise, directly address the user, and cite sources contextually where appropriate."
        )
    else:
        system_instructions = "You are a helpful, direct conversational assistant. Answer using your internal training knowledge."

    synthesis_prompt = ChatPromptTemplate.from_messages([
        ("system", system_instructions),
        *messages[:-1], # Inject session context window
        ("human", "{user_input}")
    ])
    
    chain = synthesis_prompt | synthesis_llm
    final_output = chain.invoke({"user_input": messages[-1].content})
    
    return {"messages": [AIMessage(content=final_output.content)]}

# ----------------------------------------------------------------------
# 3. GRAPH COMPOSITION & ORCHESTRATION
# ----------------------------------------------------------------------
workflow = StateGraph(AgentState)

# Append structural components to the graph mapping
workflow.add_node("intent_router", intent_router_node)
workflow.add_node("web_search_tool", web_search_node)
workflow.add_node("rag_retrieval_tool", rag_retrieval_node)
workflow.add_node("response_synthesis", response_synthesis_node)

# Set execution entry boundary
workflow.add_edge(START, "intent_router")

# Define conditional runtime paths dependent on Router output
def route_conditional_path(state: AgentState):
    decision = state["route_decision"]
    if decision == "web_search":
        return "web_search_tool"
    elif decision == "rag":
        return "rag_retrieval_tool"
    else:
        return "response_synthesis"

workflow.add_conditional_edges(
    "intent_router",
    route_conditional_path,
    {
        "web_search_tool": "web_search_tool",
        "rag_retrieval_tool": "rag_retrieval_tool",
        "response_synthesis": "response_synthesis"
    }
)

# Pipe tool outcomes safely into final rendering state
workflow.add_edge("web_search_tool", "response_synthesis")
workflow.add_edge("rag_retrieval_tool", "web_search_tool")
workflow.add_edge("response_synthesis", END)

# Compile memory-less app engine graph 
compiled_agent = workflow.compile()

# ----------------------------------------------------------------------
# 4. STREAMLIT FRONT-END INTERFACE
# ----------------------------------------------------------------------

# User Login Page function
def show_login_page():
    if "users" not in st.session_state:
        st.session_state.users = {}
    if "user_db" not in st.session_state:
        st.session_state.user_db = {}
        
    st.markdown("""
    <style>
    .auth-container {
        max-width: 450px;
        margin: 60px auto;
        padding: 2.5rem;
        background-color: rgba(30, 41, 59, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.08);
        border-radius: 16px;
        box-shadow: 0 10px 25px rgba(0, 0, 0, 0.3);
        backdrop-filter: blur(10px);
    }
    .auth-title {
        font-family: 'Outfit', sans-serif;
        font-size: 2.2rem;
        font-weight: 700;
        text-align: center;
        background: linear-gradient(135deg, #38bdf8 0%, #818cf8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .auth-subtitle {
        text-align: center;
        color: #94a3b8;
        font-size: 0.95rem;
        margin-bottom: 1.5rem;
    }
    </style>
    """, unsafe_allow_html=True)
    
    st.markdown("<div class='auth-container'>", unsafe_allow_html=True)
    st.markdown("<h2 class='auth-title'>🔍 Perplexity Engine</h2>", unsafe_allow_html=True)
    st.markdown("<p class='auth-subtitle'>Sign in or Register to access the Answering Engine</p>", unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["🔐 Log In", "📝 Register"])
    
    with tab1:
        login_user = st.text_input("Username", key="login_username", placeholder="Enter username")
        login_pass = st.text_input("Password", type="password", key="login_password", placeholder="Enter password")
        
        if st.button("Log In", use_container_width=True):
            if not login_user or not login_pass:
                st.error("⚠️ Please fill in all fields.")
            elif login_user in st.session_state.users and st.session_state.users[login_user] == login_pass:
                st.session_state.authenticated = True
                st.session_state.current_user = login_user
                if login_user not in st.session_state.user_db:
                    st.session_state.user_db[login_user] = {
                        "chat_history": [],
                        "uploaded_docs": []
                    }
                st.success("🎉 Logged in successfully!")
                st.rerun()
            else:
                st.error("❌ Invalid Username or Password.")
                
    with tab2:
        reg_user = st.text_input("Choose Username", key="reg_username", placeholder="Enter desired username")
        reg_pass = st.text_input("Choose Password", type="password", key="reg_password", placeholder="Enter password")
        reg_confirm = st.text_input("Confirm Password", type="password", key="reg_confirm", placeholder="Confirm password")
        
        if st.button("Create Account", use_container_width=True):
            if not reg_user or not reg_pass:
                st.error("⚠️ Please fill in all fields.")
            elif reg_pass != reg_confirm:
                st.error("⚠️ Passwords do not match.")
            elif reg_user in st.session_state.users:
                st.error("⚠️ Username already exists.")
            else:
                st.session_state.users[reg_user] = reg_pass
                st.session_state.user_db[reg_user] = {
                    "chat_history": [],
                    "uploaded_docs": []
                }
                st.success("✅ Account created successfully! You can now Log In.")
                
    st.markdown("</div>", unsafe_allow_html=True)

# Authentication enforcement
if "authenticated" not in st.session_state:
    st.session_state.authenticated = False

if not st.session_state.authenticated:
    show_login_page()
    st.stop()

# User is authenticated, display main app
st.sidebar.markdown(f"👤 **User:** `{st.session_state.current_user}`")
if st.sidebar.button("🚪 Log Out"):
    st.session_state.authenticated = False
    st.rerun()

st.markdown("<h1 class='main-header'>🔍 Perplexity Answering Engine</h1>", unsafe_allow_html=True)
st.markdown("<p class='sub-header'>Powered by LangGraph + Groq + Streamlit Tool Routing Architecture</p>", unsafe_allow_html=True)

# Bind session references to active user's document database and chat history
username = st.session_state.current_user
if username not in st.session_state.get("user_db", {}):
    if "user_db" not in st.session_state:
        st.session_state.user_db = {}
    st.session_state.user_db[username] = {
        "chat_history": [],
        "uploaded_docs": []
    }

# Point active references to user-specific arrays in our DB
st.session_state.chat_history = st.session_state.user_db[username]["chat_history"]
st.session_state.uploaded_docs = st.session_state.user_db[username]["uploaded_docs"]

# Sidebar Documents Uploader
st.sidebar.markdown("---")
st.sidebar.markdown("### 📁 Enterprise Documents (RAG)")
uploaded_files = st.sidebar.file_uploader(
    "Upload files to query via RAG",
    type=["txt", "md", "pdf", "json", "csv"],
    accept_multiple_files=True,
    help="Supported formats: .txt, .md, .pdf, .json, .csv"
)

if uploaded_files:
    docs = []
    for f in uploaded_files:
        parsed = parse_file(f)
        docs.append(parsed)
    st.session_state.uploaded_docs = docs
    
    # Display document names instead of count badge
    st.sidebar.markdown("**📚 Select Active RAG Files:**")
    for doc in docs:
        st.sidebar.checkbox(f"📄 {doc['name']}", value=True, key=f"active_doc_{doc['name']}")
else:
    st.session_state.uploaded_docs = []

# Initialize editing index for history
if "editing_hist_idx" not in st.session_state:
    st.session_state.editing_hist_idx = None

# Sidebar Search History (Activity logs)
st.sidebar.markdown("---")
st.sidebar.markdown("### ⏳ Search History")
if st.session_state.chat_history:
    history_count = 0
    for idx, message in enumerate(st.session_state.chat_history):
        if isinstance(message, HumanMessage):
            display_q = message.content if len(message.content) < 32 else message.content[:29] + "..."
            
            # Check if this query is being renamed
            if st.session_state.get("editing_hist_idx") == idx:
                new_name = st.sidebar.text_input("Rename query", value=message.content, key=f"rename_input_{idx}")
                col_save, col_cancel = st.sidebar.columns(2)
                if col_save.button("Save", key=f"save_rename_{idx}"):
                    message.content = new_name
                    st.session_state.editing_hist_idx = None
                    st.rerun()
                if col_cancel.button("Cancel", key=f"cancel_rename_{idx}"):
                    st.session_state.editing_hist_idx = None
                    st.rerun()
            else:
                col_link, col_edit, col_del = st.sidebar.columns([6, 2, 2])
                with col_link:
                    st.markdown(
                        f"<a href='#msg-{idx}' target='_self' style='text-decoration: none; color: #38bdf8; display: block; margin-top: 6px; font-size: 0.9rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;'>🔍 {display_q}</a>",
                        unsafe_allow_html=True
                    )
                with col_edit:
                    if st.button("✏️", key=f"edit_hist_btn_{idx}", help="Rename this entry"):
                        st.session_state.editing_hist_idx = idx
                        st.rerun()
                with col_del:
                    if st.button("🗑️", key=f"del_hist_btn_{idx}", help="Delete this entry"):
                        if idx + 1 < len(st.session_state.chat_history) and isinstance(st.session_state.chat_history[idx + 1], AIMessage):
                            st.session_state.chat_history.pop(idx + 1)
                        st.session_state.chat_history.pop(idx)
                        st.rerun()
            history_count += 1
    if history_count == 0:
        st.sidebar.info("No recent queries.")
else:
    st.sidebar.info("No recent queries.")

# Initialize edit index and resubmit trigger index
if "editing_chat_idx" not in st.session_state:
    st.session_state.editing_chat_idx = None
if "resubmit_trigger_idx" not in st.session_state:
    st.session_state.resubmit_trigger_idx = None

# Display persistent session chat entries
for idx, message in enumerate(st.session_state.chat_history):
    # Anchor target div for scrolling
    st.markdown(f"<div id='msg-{idx}'></div>", unsafe_allow_html=True)
    if isinstance(message, HumanMessage):
        with st.chat_message("user"):
            if st.session_state.editing_chat_idx == idx:
                # Show editor inside the chat message bubble
                edited_prompt = st.text_area("Edit your prompt", value=message.content, key=f"edit_area_{idx}")
                col_save, col_cancel = st.columns(2)
                if col_save.button("🚀 Resubmit", key=f"save_resubmit_{idx}"):
                    # Truncate chat history up to this index, keeping the edited message
                    st.session_state.chat_history = st.session_state.chat_history[:idx] + [HumanMessage(content=edited_prompt)]
                    st.session_state.resubmit_trigger_idx = idx
                    st.session_state.editing_chat_idx = None
                    st.rerun()
                if col_cancel.button("❌ Cancel", key=f"cancel_edit_{idx}"):
                    st.session_state.editing_chat_idx = None
                    st.rerun()
            else:
                # Display message with a small edit button next to it
                col_text, col_edit = st.columns([9, 1])
                col_text.markdown(message.content)
                if col_edit.button("✏️", key=f"edit_btn_{idx}", help="Edit this prompt"):
                    st.session_state.editing_chat_idx = idx
                    st.rerun()

        # If this index was just resubmitted, execute the answering engine inline
        if st.session_state.resubmit_trigger_idx == idx:
            with st.chat_message("assistant"):
                status_placeholder = st.empty()
                response_placeholder = st.empty()
                
                try:
                    with status_placeholder.status("Analyzing intent & routing query...", expanded=True) as status:
                        # Graph input uses the history up to the edited prompt
                        input_messages = st.session_state.chat_history[:idx+1]
                        
                        outputs = compiled_agent.invoke({"messages": input_messages})
                        decision = outputs.get("route_decision", "general").upper()
                        status.update(label=f"Routing Decision: {decision} Mode Activated.", state="complete", expanded=False)
                    
                    final_answer = outputs["messages"][-1].content
                    st.markdown(f"<span class='route-pill'>Route: {decision}</span>", unsafe_allow_html=True)
                    response_placeholder.markdown(final_answer)
                    
                    if decision in ["WEB_SEARCH", "RAG"]:
                        with st.expander("📚 Retrieved Context / Sources", expanded=False):
                            sources = outputs.get("response_metadata", {}).get("sources", [])
                            if sources:
                                st.markdown("**Sources Referenced:**")
                                for src in sources:
                                    if src["url"] == "local":
                                        st.markdown(f"- 📄 `{src['title']}` *(Uploaded Document)*")
                                    else:
                                        st.markdown(f"- 🌐 [{src['title']}]({src['url']})")
                                st.markdown("---")
                            st.markdown(f"<div class='source-card'>{outputs.get('search_results', 'No external context.')}</div>", unsafe_allow_html=True)
                    
                    # Append response to the chat history and clear trigger
                    st.session_state.chat_history.append(AIMessage(content=final_answer))
                    st.session_state.resubmit_trigger_idx = None
                    st.rerun()
                    
                except Exception as e:
                    status_placeholder.empty()
                    error_msg = str(e)
                    if "invalid_api_key" in error_msg.lower() or "401" in error_msg:
                        st.error("🔑 Invalid Groq API Key. Please verify the key entered in the sidebar and try again.")
                    else:
                        st.error(f"❌ An error occurred during execution: {error_msg}")
                    st.session_state.resubmit_trigger_idx = None
                    
    elif isinstance(message, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(message.content)

# Display active document chips right above the chat input
if st.session_state.get("uploaded_docs", []):
    active_docs = [doc for doc in st.session_state.uploaded_docs if st.session_state.get(f"active_doc_{doc['name']}", True)]
    if active_docs:
        st.markdown("**Active Documents for Prompt:**")
        chips_html = ""
        for doc in active_docs:
            chips_html += f"<span class='file-chip'>📄 {doc['name']}</span>"
        st.markdown(f"<div style='margin-bottom: 0.5rem;'>{chips_html}</div>", unsafe_allow_html=True)

# Accept real-time user questions
user_prompt = st.chat_input("Ask anything (e.g., 'Who won yesterday's game?' or 'Write a fastsort algorithm')")

if user_prompt:
    with st.chat_message("user"):
        st.markdown(user_prompt)
    
    # Construct complete graph history context to append
    input_messages = st.session_state.chat_history + [HumanMessage(content=user_prompt)]
    
    # Execute real-time visualization block
    with st.chat_message("assistant"):
        status_placeholder = st.empty()
        response_placeholder = st.empty()
        
        try:
            with status_placeholder.status("Analyzing intent & routing query...", expanded=True) as status:
                # Propagate values directly through compiled LangGraph architecture
                outputs = compiled_agent.invoke({"messages": input_messages})
                
                decision = outputs.get("route_decision", "general").upper()
                status.update(label=f"Routing Decision: {decision} Mode Activated.", state="complete", expanded=False)
            
            # Pull final synthesized message item
            final_answer = outputs["messages"][-1].content
            
            # Display custom routing badge and final synthesized response
            st.markdown(f"<span class='route-pill'>Route: {decision}</span>", unsafe_allow_html=True)
            response_placeholder.markdown(final_answer)
            
            # Display retrieved context/sources card if applicable
            if decision in ["WEB_SEARCH", "RAG"]:
                with st.expander("📚 Retrieved Context / Sources", expanded=False):
                    sources = outputs.get("response_metadata", {}).get("sources", [])
                    if sources:
                        st.markdown("**Sources Referenced:**")
                        for src in sources:
                            if src["url"] == "local":
                                st.markdown(f"- 📄 `{src['title']}` *(Uploaded Document)*")
                            else:
                                st.markdown(f"- 🌐 [{src['title']}]({src['url']})")
                        st.markdown("---")
                    st.markdown(f"<div class='source-card'>{outputs.get('search_results', 'No external context.')}</div>", unsafe_allow_html=True)
            
            # Commit execution interactions to persistent local window state
            st.session_state.chat_history.append(HumanMessage(content=user_prompt))
            st.session_state.chat_history.append(AIMessage(content=final_answer))

        except Exception as e:
            status_placeholder.empty()
            error_msg = str(e)
            if "invalid_api_key" in error_msg.lower() or "401" in error_msg:
                st.error("🔑 Invalid Groq API Key. Please verify the key entered in the sidebar and try again.")
            else:
                st.error(f"❌ An error occurred during execution: {error_msg}")