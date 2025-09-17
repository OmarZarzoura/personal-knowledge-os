from fastapi import FastAPI, UploadFile, File
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import faiss
app = FastAPI(title="Knowledge OS", version="1.0.0")
model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
index = faiss.IndexFlatIP(384); chunks=[]
@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    text=""; 
    if file.filename.lower().endswith(".pdf"):
        r = PdfReader(file.file)
        for p in r.pages: text += p.extract_text() or ""
    else:
        text = (await file.read()).decode("utf-8", errors="ignore")
    parts = [text[i:i+500] for i in range(0,len(text),500)]
    import numpy as np
    X = model.encode(parts, normalize_embeddings=True).astype("float32")
    index.add(X); chunks.extend(parts); return {"chunks": len(parts)}
@app.get("/ask")
def ask(q:str):
    if index.ntotal==0: return {"answer":"No knowledge yet"}
    import numpy as np
    Q = model.encode([q], normalize_embeddings=True).astype("float32")
    D,I = index.search(Q,3)
    ctx = "\n---\n".join(chunks[i] for i in I[0])
    return {"answer": f"Context answer: {ctx[:800]}..."}
