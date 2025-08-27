import os, sys, time
import streamlit as st

st.set_page_config(page_title="Intern Support Chatbot", page_icon="🤖")

st.title("Intern Support Chatbot 🤖")
st.caption("RAG + Transformers • Real-time responses • Source-aware answers")

# Lazy import so the UI renders quickly
from rag_core import RAGPipeline

@st.cache_resource(show_spinner=True)
def get_rag():
    return RAGPipeline()

def rebuild_index():
    with st.spinner("Rebuilding vector index..."):
        os.system(f"{sys.executable} ingest.py")
    st.session_state["rag"].rebuild()
    st.success("Index rebuilt!")

with st.sidebar:
    st.header("⚙️ Controls")
    if st.button("🔁 Rebuild Index"):
        rebuild_index()
    st.markdown("**Data folder:** `data/`  \nUpload new `faqs.csv` or `tickets.csv` and click **Rebuild Index**.")

if "rag" not in st.session_state:
    try:
        st.session_state["rag"] = get_rag()
    except Exception as e:
        st.error(f"{e}")
        st.stop()

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {"role":"assistant", "content":"Assalam-o-Alaikum! I'm your internship support bot. Ask away! 🙂"}
    ]

# Display history
for m in st.session_state["messages"]:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# Chat input
prompt = st.chat_input("Write your question here (e.g., 'When will the stipend be paid?')"
)
if prompt:
    st.session_state["messages"].append({"role":"user", "content":prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # Stream the answer
        try:
            stream = st.session_state["rag"].answer_stream(prompt)
            # Prefer write_stream if available
            if hasattr(st, "write_stream"):
                st.write_stream(stream)
            else:
                # Manual streamer fallback
                placeholder = st.empty()
                acc = ""
                for piece in stream:
                    acc += piece
                    placeholder.markdown(acc)
        except Exception as e:
            st.error(f"Error: {e}")
