
from typing import List, Dict, Tuple
import os, re, math
from pathlib import Path
from pypdf import PdfReader
from tqdm import tqdm
from rank_bm25 import BM25Okapi

# Embeddings
from sentence_transformers import SentenceTransformer, CrossEncoder
import numpy as np

# Optional OpenAI
import os
USE_OPENAI = bool(os.getenv("OPENAI_API_KEY"))
if USE_OPENAI:
    try:
        from openai import OpenAI
        OPENAI_CLIENT = OpenAI()
    except Exception:
        USE_OPENAI = False

def load_pdf_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    texts = []
    for page in reader.pages:
        texts.append(page.extract_text() or "")
    text = "\n".join(texts)
    text = re.sub(r"[ \t]+", " ", text)
    return text

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> List[str]:
    tokens = re.split(r"(\s+)", text)
    chunks = []
    cur = []
    cur_len = 0
    for tok in tokens:
        tlen = len(tok)
        if cur_len + tlen > chunk_size and cur:
            chunks.append("".join(cur).strip())
            # overlap
            joined = "".join(cur)
            cur = [joined[-overlap:]] if overlap>0 else []
            cur_len = len("".join(cur))
        cur.append(tok)
        cur_len += tlen
    if cur:
        chunks.append("".join(cur).strip())
    # small cleanup
    return [c for c in chunks if c]

def make_parent_child_chunks(text: str, parent_size=2000, child_size=400, child_overlap=80):
    parents = chunk_text(text, parent_size, overlap=200)
    children = []
    mapping = []
    for i, p in enumerate(parents):
        sub = chunk_text(p, child_size, overlap=child_overlap)
        for s in sub:
            children.append(s)
            mapping.append(i)
    return parents, children, mapping

def build_bm25(chunks: List[str]) -> BM25Okapi:
    tokenized = [c.lower().split() for c in chunks]
    return BM25Okapi(tokenized), tokenized

def embedder(model_name: str = "all-MiniLM-L6-v2"):
    return SentenceTransformer(model_name)

def embed(texts: List[str], model) -> np.ndarray:
    return np.array(model.encode(texts, normalize_embeddings=True, convert_to_numpy=True))

def cross_encoder(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
    return CrossEncoder(model_name)

def cosine_sim(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.matmul(a, b.T)

def generate_answer(prompt: str, system: str = "Responda em português do Brasil de forma objetiva, cite trechos quando possível.") -> str:
    if USE_OPENAI:
        # gpt-4o-mini por padrão
        resp = OPENAI_CLIENT.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
        )
        return resp.choices[0].message.content
    else:
        # fallback local (transformers) — FLAN-T5
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        tok = AutoTokenizer.from_pretrained("google/flan-t5-base")
        model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-base")
        inp = tok(prompt, return_tensors="pt", truncation=True, max_length=1024)
        out = model.generate(**inp, max_new_tokens=300)
        return tok.decode(out[0], skip_special_tokens=True)

def ask_with_context(question: str, contexts: List[str]) -> str:
    ctx = "\n\n".join([f"[{i+1}] {c}" for i,c in enumerate(contexts)])
    prompt = f"Pergunta: {question}\n\nUse SOMENTE as passagens abaixo para responder em 2-4 parágrafos e cite os ids [1], [2]...\n\nPassagens:\n{ctx}"
    return generate_answer(prompt)

QUESTIONS = [
"Qual é a visão de Euclides da Cunha sobre o ambiente natural do sertão nordestino e como ele influencia a vida dos habitantes?",
"Quais são as principais características da população sertaneja descritas por Euclides da Cunha? Como se relacionam com o ambiente em que vivem?",
"Qual foi o contexto histórico e político que levou à Guerra de Canudos, segundo Euclides da Cunha?",
"Como Euclides da Cunha descreve a figura de Antônio Conselheiro e seu papel na Guerra de Canudos?",
"Quais são os principais aspectos da crítica social e política presentes em Os Sertões? Como esses aspectos refletem a visão do autor sobre o Brasil da época?"
]
