import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss

# ----------------------------
# 1. Load dataset
# ----------------------------
df = pd.read_csv("papers.csv")
print(f"Total papers loaded: {len(df)}")
print(df.head())

# ----------------------------
# 1.5. Essential Data Cleaning to fix the TypeError 🛠️
# ----------------------------
print("\nCleaning 'abstract' column for missing values...")
# Replace all non-string values (like NaN floats) with an empty string ""
df["abstract"] = df["abstract"].fillna("")
# Optional: Ensure all entries are strings (a good practice)
df["abstract"] = df["abstract"].astype(str)

df["abstract"] = df["abstract"].fillna("")
# Optional: Ensure all entries are strings (a good practice)
df["abstract"] = df["abstract"].astype(str)

# Remove or handle entries where the abstract is just a placeholder (like "ABSTRACT")
# This line keeps only the abstracts that have meaningful content
df = df[df['abstract'].str.strip().str.len() > 10].reset_index(drop=True)
print(f"Total papers after cleaning: {len(df)}")

# ----------------------------
# 2. Load embedding model
# ----------------------------
print("\nLoading embedding model...")
model = SentenceTransformer("all-mpnet-base-v2")

# ----------------------------
# 3. Convert abstracts to embeddings
# ----------------------------
print("\nEncoding abstracts...")
abstracts = df["abstract"].tolist()
embeddings = model.encode(abstracts, show_progress_bar=True)
print("Embeddings shape:", embeddings.shape)

# ----------------------------
# 4. Create FAISS index
# ----------------------------
print("\nCreating FAISS index...")
dim = embeddings.shape[1]
index = faiss.IndexFlatL2(dim)  # L2 similarity
index.add(np.array(embeddings))
print("FAISS index created. Total vectors:", index.ntotal)

# ----------------------------
# 5. Save FAISS index and metadata
# ----------------------------
faiss.write_index(index, "papers.index")
df.to_csv("metadata.csv", index=False)
print("\n✅ FAISS index saved as 'papers.index'")
print("✅ Metadata saved as 'metadata.csv'")

# ----------------------------
# 6. Example retrieval function
# ----------------------------
def retrieve_papers(query, top_k=3):
    """
    Returns top-k most similar papers for a given query.
    """
    # Convert query to vector
    query_vec = model.encode([query])

    # Load FAISS index
    index = faiss.read_index("papers.index")

    # Search top-k similar abstracts
    D, I = index.search(query_vec, top_k)

    # Load metadata
    meta = pd.read_csv("metadata.csv")

    results = []
    for idx, score in zip(I[0], D[0]):
        results.append({
            "title": meta.iloc[idx]["title"],
            "abstract": meta.iloc[idx]["abstract"],
            "url": meta.iloc[idx]["url"],
            "score": float(score)
        })
    return results

# ----------------------------
# 7. Test retrieval
# ----------------------------
if __name__ == "__main__":
    query = input("\nEnter a research topic to test retrieval: ")
    papers = retrieve_papers(query)
    print("\nTop papers found:\n")
    for p in papers:
        print(f"- {p['title']} (Score: {p['score']:.4f})\n  URL: {p['url']}\n")
