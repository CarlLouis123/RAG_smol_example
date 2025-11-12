# 🧠 SmolLM2 Deep RAG — Local Research Assistant for PDFs

A Retrieval-Augmented Generation (RAG) system that indexes your local PDFs and lets you query them conversationally using SmolLM2-1.7B on your own GPU. No cloud calls — everything runs locally with CUDA.

---

## ⚙️ 1. Requirements
- Python 3.10–3.12
- CUDA-capable GPU (8 GB VRAM+ recommended)
- Disk space: ~4 GB for SmolLM2-1.7B weights + your PDF index

---

## 🧩 2. Installation

### 2.1 Create and activate a virtual environment
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\activate
```

### 2.2 Install dependencies
```powershell
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install transformers accelerate sentence-transformers pypdf faiss-cpu scikit-learn rank-bm25 tqdm
pip install cross-encoder
pip install "huggingface_hub[hf_xet]"
```

---

## 📂 3. Configure paths

Edit the CONFIG block in `rag_smol_pro.py`:
```python
DOC_ROOT  = r"E:\RAG_DOCS"
INDEX_DIR = r"E:\RAG_INDEX"
```

---

## 🏗️ 4. Build the index
```powershell
python rag_smol_pro.py index
```

---

## 🔍 5. Verify index stats
```powershell
python rag_smol_pro.py stats
```

---

## 💬 6. Query your papers
```powershell
python rag_smol_pro.py chat
```

### Examples
```
Q> Summarise how dissolved gas analysis indicates thermal faults.
Q> find on-load tap changer failure modes
```

---

## 🪵 7. Logs and troubleshooting

| Symptom | Fix |
|----------|-----|
| `No module named 'rank_bm25'` | `pip install rank-bm25` |
| CUDA OOM | Use smaller model or reduce `MAX_NEW_TOKENS` |
| Weak answers | Increase `WIDEN_K` or add more PDFs |

Logs are saved to `E:\RAG_INDEX\rag.log`

---

## 🧠 8. Key Parameters

| Variable | Description | Default |
|-----------|-------------|----------|
| `CHUNK_SIZE` | Characters per text chunk | 1100 |
| `TOP_K` | Chunks passed to LLM per query | 6 |
| `WIDEN_K` | Candidate pool before reranking | 100 |
| `VARIANTS_N` | Query paraphrases | 3 |
| `MMR_LAMBDA` | MMR diversity factor | 0.6 |

---

## 🧾 9. Citations Example

```
--- SOURCES ---
[1] Bushing_Failure_Case.pdf (p.7)  score≈0.832
[2] Tap_Changer_Report.pdf (p.12)  score≈0.805
```

---

## 🧱 10. Next Steps

- Adjust parameters for recall vs. precision
- Add a Gradio web UI
- Try smaller model: `HuggingFaceTB/SmolLM2-360M`
