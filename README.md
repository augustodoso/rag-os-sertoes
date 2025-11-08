
# RAG — *Os Sertões* (Euclides da Cunha)

Este projeto implementa **três abordagens de RAG** em *notebooks* separados para responder a 5 perguntas sobre o livro **Os Sertões**:

- `01_naive_rag.ipynb` — *Naive RAG* (BM25 + Embeddings + Geração)
- `02_parent_rag.ipynb` — *Parent RAG* (chunks filhos com janela e recuperação do pai)
- `03_rerank_rag.ipynb` — *Rerank RAG* (retriever + *cross-encoder* para reranqueamento)

## Estrutura
```
rag-os-sertoes/
  ├── notebooks/
  │   ├── 01_naive_rag.ipynb
  │   ├── 02_parent_rag.ipynb
  │   └── 03_rerank_rag.ipynb
  ├── src/
  │   └── utils.py
  ├── data/
  │   └── os-sertoes.pdf
  ├── requirements.txt
  └── .gitignore
```

## Perguntas
1. Qual é a visão de Euclides da Cunha sobre o ambiente natural do sertão nordestino e como ele influencia a vida dos habitantes?
2. Quais são as principais características da população sertaneja descritas por Euclides da Cunha? Como se relacionam com o ambiente em que vivem?
3. Qual foi o contexto histórico e político que levou à Guerra de Canudos, segundo Euclides da Cunha?
4. Como Euclides da Cunha descreve a figura de Antônio Conselheiro e seu papel na Guerra de Canudos?
5. Quais são os principais aspectos da crítica social e política presentes em *Os Sertões*? Como esses aspectos refletem a visão do autor sobre o Brasil da época?

## Como rodar
```bash
# 1) Python 3.10+ recomendado
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# 2) Instale dependências
pip install -r requirements.txt

# 3) Inicie os notebooks
jupyter notebook
```
Abra cada notebook em `notebooks/` e rode as células de cima para baixo.

### Sem chave de API
Os exemplos usam **modelos locais** para *embeddings* e **FLAN-T5** (transformers) para a geração. A qualidade é suficiente para o trabalho sem depender de API.

### Com OpenAI (opcional)
Se você tiver **OPENAI_API_KEY**, os notebooks detectam a variável e usam GPT para geração, melhorando a qualidade:
```bash
export OPENAI_API_KEY="sua_chave"
# Windows PowerShell: $env:OPENAI_API_KEY="sua_chave"
```

## GitHub (passo a passo rápido)
```bash
# dentro da pasta rag-os-sertoes
git init
git add .
git commit -m "RAG: Os Sertões — Naive, Parent, Rerank"
git branch -M main
git remote add origin https://github.com/SEU_USUARIO/rag-os-sertoes.git
git push -u origin main
# criar release (opcional)
git tag -a v1.0.0 -m "Entrega final RAG Os Sertões"
git push origin v1.0.0
```
