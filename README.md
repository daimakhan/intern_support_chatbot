# 🤖 Internship Support Chatbot  

An **AI-powered chatbot** designed to assist interns by answering their queries in real-time. It combines **Natural Language Processing (NLP)** with **Retrieval-Augmented Generation (RAG)** to provide context-aware, accurate, and helpful responses.  

---

## 📌 Project Overview  

Interns often face repetitive questions about company policies, work processes, deadlines, and tools. Instead of reaching out to HR/managers repeatedly, they can use this chatbot to get **instant answers**, reducing workload for mentors and making onboarding smoother.  

---

## 🔑 Key Features  

- **Document Ingestion** → Reads knowledge base documents (e.g., company FAQs, internship guidelines, policies).  
- **Vector Database (FAISS)** → Stores document embeddings for efficient semantic search.  
- **RAG Pipeline** → Retrieves the most relevant document chunks and feeds them into a language model for accurate answers.  
- **Streamlit UI** → Clean and interactive interface where users can ask questions like chatting with a support assistant.  
- **Scalable Setup** → New documents or FAQs can be added easily by re-running the ingestion script.  

---

## 🛠️ Tech Stack  

- **Python**  
- **Streamlit** (for web UI)  
- **LangChain** (for RAG pipeline & LLM orchestration)  
- **FAISS** (for vector search)  
- **OpenAI API** (for LLM responses – can be swapped with local models)  

---

## 🚀 How It Works  

1. **Ingest Documents** → Run `ingest.py` to process PDFs/text files and store embeddings in FAISS.  
2. **Launch Chatbot** → Run `streamlit run app.py` to start the web app.  
3. **Ask Questions** → Chat with the bot and get context-aware answers.  

---

## 🎯 Use Case  

- Answering intern FAQs about policies, deadlines, tools, and workflows.  
- Reducing dependency on HR/managers for repetitive queries.  
- Enhancing intern onboarding with instant support.  

---

## 📂 Project Structure
├── app.py # Streamlit frontend
├── rag_core.py # RAG pipeline (retrieval + generation)
├── ingest.py # Embedding + FAISS storage
├── requirements.txt
└── sample_data/ # Example dataset
