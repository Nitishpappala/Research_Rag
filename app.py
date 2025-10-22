import pandas as pd
import numpy as np
import gradio as gr
from sentence_transformers import SentenceTransformer
import faiss
import os
import google.generativeai as genai
from dotenv import load_dotenv

load_dotenv()
# ----------------------------
# 1. Load data and embeddings
# ----------------------------
print("Loading metadata and FAISS index...")
df = pd.read_csv("metadata.csv")
index = faiss.read_index("papers.index")

# ----------------------------
# 2. Load embedding model
# ----------------------------
print("Loading embedding model...")
model = SentenceTransformer("all-mpnet-base-v2")

# ----------------------------
# 3. Setup Gemini LLM
# ----------------------------
# Make sure you set your Gemini API key in the environment
# e.g., Windows: setx GEMINI_API_KEY "YOUR_KEY"
#       Linux/macOS: export GEMINI_API_KEY="YOUR_KEY"

gemini_api_key = os.getenv("GEMINI_API_KEY")
if not gemini_api_key:
    raise ValueError("Gemini API key not found! Set environment variable GEMINI_API_KEY.")

genai.configure(api_key=gemini_api_key)
gemini_model = genai.GenerativeModel("gemini-2.5-flash")
# ----------------------------
# 4. Retrieval function
# ----------------------------
def retrieve_papers(query, top_k=3):
    query_vec = model.encode([query])
    D, I = index.search(query_vec, top_k)
    
    results = []
    for idx, score in zip(I[0], D[0]):
        results.append({
            "title": df.iloc[idx]["title"],
            "abstract": df.iloc[idx]["abstract"],
            "url": df.iloc[idx]["s2_url"],
            "score": float(score)
        })
    return results

# ----------------------------
# 5. Summarization function (Gemini)
# ----------------------------
def summarize_papers(query, retrieved_docs):
    context = "\n\n".join([f"{i+1}. {doc['abstract']}" for i, doc in enumerate(retrieved_docs)])
    prompt = f"""
You are an AI research assistant.
Based on the following research paper abstracts, answer this query in a clear and concise academic style:

Query: {query}

Papers:
{context}

Provide a summary of insights (around 5–7 sentences).
"""
    response = gemini_model.generate_content(prompt)
    return response.text.strip()

# ----------------------------
# 6. Gradio pipeline
# ----------------------------
def rag_pipeline(query):
    retrieved = retrieve_papers(query)
    summary = summarize_papers(query, retrieved)
    sources = "\n\n".join([f"**{r['title']}** ({r['url']})\nScore: {r['score']:.4f}" for r in retrieved])
    return summary, sources

# ----------------------------
# 7. Gradio UI
# ----------------------------
with gr.Blocks() as demo:
    gr.Markdown("# 🔍 Research Paper Recommender & Summarizer (Gemini-Powered)")
    query_input = gr.Textbox(label="Enter Research Topic", lines=2)
    summary_output = gr.Textbox(label="Generated Summary", lines=10)
    sources_output = gr.Textbox(label="Retrieved Sources", lines=6)
    submit_btn = gr.Button("Search & Summarize")
    submit_btn.click(fn=rag_pipeline, inputs=query_input, outputs=[summary_output, sources_output])

demo.launch()
