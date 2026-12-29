"""
agent_app.py

WHAT THIS FILE DOES (different from app.py):
- app.py = RAG only. Fixed steps: search papers -> send to LLM -> answer.
- agent_app.py = AGENT. The LLM decides WHICH tool to use, and can use MORE THAN ONE
  tool per question (e.g. search your papers, then also search the web, then compare numbers).

This file reuses the same paper database that ingest.py already built (chroma_db folder).
You do NOT need to run ingest.py again if you already have chroma_db from the RAG project.

Run it like this:
    python -m streamlit run agent_app.py

You need TWO free API keys:
- Groq API key (same one you already have): https://console.groq.com
- Tavily API key (new, for web search): https://tavily.com
"""

import os

import streamlit as st
from langchain_classic.agents import AgentExecutor, Tool, create_tool_calling_agent
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

DB_FOLDER = "chroma_db"

st.set_page_config(page_title="Research Paper Agent", page_icon="🤖")
st.title("🤖 Research Paper Agent")
st.write(
    "Ask a question. This agent can search your loaded papers AND the web, "
    "deciding for itself which to use — unlike the plain RAG app, which only searches papers."
)

def get_secret(key: str):
    """Read a secret from Streamlit Secrets (for public deployment) or environment variables."""
    try:
        if key in st.secrets:
            return st.secrets[key]
    except Exception:
        pass
    return os.environ.get(key)


# ----- API KEYS (uses Streamlit Secrets / env vars for public demo; falls back to sidebar input) -----
groq_api_key = get_secret("GROQ_API_KEY")
tavily_api_key = get_secret("TAVILY_API_KEY")

if not groq_api_key:
    groq_api_key = st.sidebar.text_input("Groq API key", type="password")
if not tavily_api_key:
    tavily_api_key = st.sidebar.text_input("Tavily API key", type="password")

if not groq_api_key or not tavily_api_key:
    st.info(
        "Enter both API keys in the sidebar to get started, "
        "or configure GROQ_API_KEY and TAVILY_API_KEY in Streamlit Secrets for public access."
    )
    st.stop()

os.environ["GROQ_API_KEY"] = groq_api_key
os.environ["TAVILY_API_KEY"] = tavily_api_key


@st.cache_resource
def load_paper_database():
    """Loads your existing paper database (built by ingest.py in the RAG project)."""
    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vector_db = Chroma(persist_directory=DB_FOLDER, embedding_function=embedding_model)
    return vector_db


vector_db = load_paper_database()

# Code-level counter — tracks how many times search_papers has been called THIS session.
# We don't rely on the LLM to police itself (it often ignores that instruction);
# instead we force a hard stop by changing the tool's own response after too many calls.
paper_search_call_count = {"count": 0}


def search_papers(query: str) -> str:
    """
    TOOL 1: Search the locally loaded research papers.
    The agent calls this function itself when it decides local papers are relevant.
    """
    paper_search_call_count["count"] += 1

    if paper_search_call_count["count"] > 3:
        return (
            "SYSTEM NOTICE: You have already searched the papers 3 times. "
            "Do not call search_papers again. Answer now using the information "
            "already retrieved above, or use the web_search tool instead."
        )

    results = vector_db.similarity_search(query, k=6)
    if not results:
        return "No relevant information found in the loaded papers."

    combined = ""
    for doc in results:
        source = os.path.basename(
            doc.metadata.get("source", "unknown").replace("\\", "/")
        )
        raw_page = doc.metadata.get("page", None)
        page = raw_page + 1 if isinstance(raw_page, int) else "unknown"
        combined += f"[From {source}, page {page}]: {doc.page_content}\n\n"
    return combined


def calculate(expression: str) -> str:
    """
    TOOL 2: A safe calculator. Only allows numbers and basic math symbols —
    this avoids the security risk of running arbitrary code via Python's eval().
    """
    allowed_characters = set("0123456789+-*/(). ")
    if not all(char in allowed_characters for char in expression):
        return "Invalid expression — only numbers and + - * / ( ) are allowed."
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Could not calculate: {e}"


# ----- DEFINE THE TOOLS THE AGENT CAN CHOOSE FROM -----
paper_search_tool = Tool(
    name="search_papers",
    func=search_papers,
    description=(
        "Use this to answer questions about the content of the loaded research papers. "
        "Input should be a search query related to the papers' topics."
    ),
)

calculator_tool = Tool(
    name="calculator",
    func=calculate,
    description=(
        "Use this to do math — e.g. comparing two accuracy numbers, computing a difference "
        "or percentage. Input should be a plain math expression like '95.2 - 87.4'."
    ),
)

web_search_tool = TavilySearchResults(
    max_results=3,
    name="web_search",
    description=(
        "Use this to find CURRENT information not available in the loaded papers — "
        "for example, whether newer research exists, or recent real-world facts."
    ),
)

tools = [paper_search_tool, calculator_tool, web_search_tool]

# ----- SET UP THE AGENT -----
model_choice = st.sidebar.selectbox(
    "Model",
    ["openai/gpt-oss-20b", "openai/gpt-oss-120b"],
)
llm = ChatGroq(model=model_choice, temperature=0)

# This prompt tells the agent HOW to think, not what the answer is.
agent_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a research assistant with access to tools. "
                "Decide which tool(s) you need to answer the question. "
                "You may use more than one tool if needed — for example, search the papers first, "
                "then use the web search tool to check for newer information. "
                "Always base your answer on what the tools return, not on your own memory. "
                "Cite whether information came from the loaded papers or the web. "
                "IMPORTANT: If search_papers does not return the specific detail you need after "
                "TWO attempts with different search terms, STOP retrying search_papers. "
                "Either answer using the best information you already have (clearly noting it's incomplete), "
                "or switch to the web_search tool instead. Do not call the same tool more than twice in a row "
                "with only minor rewording of the same query."
            ),
        ),
        ("human", "{input}"),
        (
            "placeholder",
            "{agent_scratchpad}",
        ),  # this is where the agent's tool-use steps get recorded
    ]
)

agent = create_tool_calling_agent(llm, tools, agent_prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, max_iterations=8)

# ----- THE QUESTION BOX -----
question = st.text_input("Your question:")

if question:
    with st.spinner("Agent is thinking and choosing tools..."):
        result = agent_executor.invoke({"input": question})

    st.subheader("Answer")
    st.write(result["output"])
