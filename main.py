# ingest_and_query.py
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

# 1) Embedding model (SBERT)
embed_model = SentenceTransformer("all-MiniLM-L6-v2")  # small & fast

# 2) Simple documents
docs = [
  {"id":"doc1","text":"Python is a programming language that lets you work quickly."},
  {"id":"doc2","text":"Java is a compiled language that runs on the JVM."},
  {"id":"doc3","text":"Rust provides memory safety without garbage collection."}
]

# 3) Chunking — here docs are small; otherwise split into chunks
texts = [d["text"] for d in docs]
embs = embed_model.encode(texts, convert_to_numpy=True)

# 4) Build FAISS index (L2 / inner product)
d = embs.shape[1]
index = faiss.IndexFlatIP(d)  # inner product
# normalize for cosine
faiss.normalize_L2(embs)
index.add(embs)

# 5) Query embedding
query = "Which language gives memory safety?"
q_emb = embed_model.encode([query], convert_to_numpy=True)
faiss.normalize_L2(q_emb)
D, I = index.search(q_emb, k=2)  # top-2
print("Top docs:", I[0])

# 6) Compose prompt and generate
retrieved_texts = [texts[i] for i in I[0]]
context = "\n\n".join(retrieved_texts)
prompt = f"Context:\n{context}\n\nQuestion: {query}\nAnswer:"

# Generator model (small T5)
tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
input_ids = tokenizer(prompt, return_tensors="pt", truncation=True).input_ids
out = model.generate(input_ids, max_new_tokens=64)
print(tokenizer.decode(out[0], skip_special_tokens=True))