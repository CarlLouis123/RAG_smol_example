"""
RAG over PDFs (recursive) + SmolLM2-1.7B
- Deep retrieval: multi-query expansion, FAISS/sklearn + BM25 hybrid, MMR diversification,
  optional cross-encoder re-ranking, per-document capping.
- Interactive chat with citations (filename + page) and a "find" mode to list best-matching papers/pages.
- Durable index with metadata & embeddings; progress bars and logging.

USAGE:
  python rag_smol_pro.py index   # build/update index from PDFs
  python rag_smol_pro.py chat    # interactive Q&A
  python rag_smol_pro.py stats   # index summary

CONFIGURATION: Edit the CONFIG section below.
"""

from __future__ import annotations
import os, sys, json, time, argparse, hashlib, logging, math
from pathlib import Path
from typing import List, Dict, Any, Tuple, Set

# =========================
# CONFIG — EDIT THESE
# =========================
DOC_ROOT = r"H:\My Drive\Literature [Nynas]"        # Folder containing PDFs (recursively scanned)
INDEX_DIR  = r"E:\RAG_INDEX"        # Folder to store index, embeddings, metadata, logs
LLM_MODEL  = "HuggingFaceTB/SmolLM2-1.7B"
EMB_MODEL  = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE     = 1100   # characters per chunk
CHUNK_OVERLAP  = 160    # character overlap
TOP_K          = 6      # retrieved chunks shown to the LLM
WIDEN_K        = 100    # candidate pool per variant before re-ranking
VARIANTS_N     = 3      # multi-query expansion count
MMR_LAMBDA     = 0.6    # tradeoff for diversity (0..1)
MAX_NEW_TOKENS = 320    # generation length

MAX_EXCERPT = 1000      # truncate context chunks (characters) in prompt
PER_DOC_CAP = 2         # at most N chunks per single source in final context

LOG_LEVEL = "INFO"      # DEBUG/INFO/WARNING/ERROR

# =========================
# Imports (heavy)
# =========================
import numpy as np
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from pypdf import PdfReader

# Optional FAISS; fallback to sklearn
try:
    import faiss  # type: ignore
    _HAS_FAISS = True
except Exception:
    _HAS_FAISS = False
from sklearn.neighbors import NearestNeighbors  # used if FAISS not available

# Optional cross-encoder reranker (mini, fast)
try:
    from cross_encoder import CrossEncoder  # package 'cross-encoder'
except Exception:
    try:
        from sentence_transformers import CrossEncoder  # fallback location
    except Exception:
        CrossEncoder = None  # type: ignore


# =========================
# Logging helpers
# =========================
def setup_logging(index_dir: Path):
    index_dir.mkdir(parents=True, exist_ok=True)
    log_file = index_dir / "rag.log"
    logging.basicConfig(
        level=getattr(logging, LOG_LEVEL.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(str(log_file), encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    logging.info("Logging to %s", log_file)


# =========================
# Utilities
# =========================
def ensure_dir(p: str | Path) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p

def clean_text(s: str) -> str:
    return " ".join(s.replace("\u00a0", " ").split())

def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()[:10]

def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_size)
        chunk = text[start:end]
        if len(chunk) > 100:
            chunks.append(chunk)
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks

def read_pdf_texts(pdf_path: Path) -> List[Tuple[int, str]]:
    """Return list of (page_number_1based, text). Gracefully skip corrupt pages."""
    out = []
    try:
        reader = PdfReader(str(pdf_path))
        for i, page in enumerate(reader.pages):
            try:
                t = page.extract_text() or ""
            except Exception as e:
                logging.warning("Failed page extract: %s p.%d (%s)", pdf_path.name, i+1, e)
                t = ""
            t = clean_text(t)
            if t:
                out.append((i + 1, t))
    except Exception as e:
        logging.warning("Failed to read PDF %s (%s)", pdf_path, e)
    return out

def iter_pdfs(doc_root: Path) -> List[Path]:
    return [p for p in doc_root.rglob("*.pdf") if p.is_file()]

def save_json(obj: Any, path: Path):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")

def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))

# =========================
# Index building
# =========================
def build_documents(doc_root: Path) -> List[Dict[str, Any]]:
    docs = []
    pdfs = iter_pdfs(doc_root)
    if not pdfs:
        logging.warning("No PDFs found under: %s", doc_root)
        return docs

    for pdf in tqdm(pdfs, desc="Scanning PDFs"):
        pages = read_pdf_texts(pdf)
        for (page_no, page_text) in pages:
            chunks = chunk_text(page_text, CHUNK_SIZE, CHUNK_OVERLAP)
            for idx, chunk in enumerate(chunks):
                cid = f"{sha1(str(pdf))}-{page_no}-{idx}"
                docs.append({
                    "text": chunk,
                    "source": str(pdf),
                    "page": page_no,
                    "chunk_id": cid
                })
    return docs

def embed_chunks(emb_model: SentenceTransformer, chunks: List[str]) -> np.ndarray:
    X = emb_model.encode(
        chunks,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )
    if X.dtype != np.float32:
        X = X.astype(np.float32)
    return X

def build_bm25_index(chunks: List[str]) -> Tuple[BM25Okapi, List[List[str]]]:
    tokenized = [t.lower().split() for t in chunks]
    return BM25Okapi(tokenized), tokenized

def faiss_build_index(X: np.ndarray):
    index = faiss.IndexFlatIP(X.shape[1])  # cosine if normalized
    index.add(X)
    return index

def faiss_save(index, path: Path):
    faiss.write_index(index, str(path))

def faiss_load(path: Path):
    return faiss.read_index(str(path))

def sk_build_index(X: np.ndarray):
    nn = NearestNeighbors(n_neighbors=min(max(1, TOP_K), len(X)), metric="cosine")
    nn.fit(X)
    return nn

def sk_search(nn, X: np.ndarray, qv: np.ndarray, top_k: int) -> Tuple[np.ndarray, np.ndarray]:
    distances, indices = nn.kneighbors(qv, n_neighbors=top_k, return_distance=True)
    sims = 1 - distances
    return sims, indices

# =========================
# Deep retrieval components
# =========================
def generate_query_variants(llm_gen, q: str, n: int = 3) -> List[str]:
    prompt = (
        "Rewrite the user question into concise retrieval queries.\n"
        f"User question: {q}\n"
        f"Return {n} bullet points; no commentary."
    )
    out = llm_gen(prompt, max_new_tokens=80, do_sample=False)[0]["generated_text"]
    variants: List[str] = []
    for line in out.splitlines():
        line = line.strip("-•* ").strip()
        if line:
            variants.append(line)
    # deduplicate + keep original first
    seen: Set[str] = set()
    uniq: List[str] = []
    for s in [q] + variants:
        key = s.lower()
        if key not in seen:
            seen.add(key); uniq.append(s)
    return uniq[: (n + 1)]

def mmr_select(candidates: List[int], embeddings: np.ndarray, query_vec: np.ndarray,
               k: int, lambda_mult: float = 0.5) -> List[int]:
    selected: List[int] = []
    cand = candidates.copy()
    while len(selected) < min(k, len(cand)):
        if not selected:
            sims = embeddings[cand] @ query_vec
            i = int(cand[np.argmax(sims)])
            selected.append(i); cand.remove(i)
        else:
            mmr_scores = []
            for c in cand:
                sim_to_query = float(embeddings[c] @ query_vec)
                sim_to_selected = max(float(embeddings[c] @ embeddings[s]) for s in selected)
                mmr = lambda_mult * sim_to_query - (1 - lambda_mult) * sim_to_selected
                mmr_scores.append((mmr, c))
            mmr_scores.sort(reverse=True)
            i = mmr_scores[0][1]
            selected.append(i); cand.remove(i)
    return selected

def rerank_cross_encoder(reranker, query: str, docs_idx: List[int], meta, top_k: int) -> List[int]:
    if reranker is None or not docs_idx:
        return docs_idx[:top_k]
    pairs = [[query, meta["docs"][i]["text"]] for i in docs_idx]
    scores = reranker.predict(pairs)  # higher = better
    order = np.argsort(-scores)
    return [docs_idx[i] for i in order[:top_k]]

def retrieve_deep(
    llm_gen,
    q: str,
    emb: SentenceTransformer,
    meta: Dict[str, Any],
    X: np.ndarray,
    index,
    backend: str,
    top_k: int,
    bm25: BM25Okapi | None = None,
    tokenized = None,
    reranker = None,
    widen_k: int = 50,
    variants_n: int = 3,
    mmr_lambda: float = 0.6
) -> List[Dict[str, Any]]:
    # 1) Variants
    variants = generate_query_variants(llm_gen, q, n=variants_n)
    cand_indices: Set[int] = set()
    q_vecs: List[np.ndarray] = []

    for v in variants:
        vq = emb.encode([v], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)[0]
        q_vecs.append(vq)
        if backend == "faiss":
            scores, idx = index.search(vq.reshape(1,-1), widen_k)
            for j in idx[0]: cand_indices.add(int(j))
        else:
            _, idx = sk_search(index, X, vq.reshape(1,-1), widen_k)
            for j in idx[0]: cand_indices.add(int(j))
        # BM25 candidates
        if bm25 is not None and tokenized is not None:
            qtok = v.lower().split()
            scores = bm25.get_scores(qtok)
            idx = np.argsort(-scores)[:widen_k]
            for j in idx: cand_indices.add(int(j))

    cand_list = list(cand_indices)
    if not cand_list:
        return []

    # 2) MMR diversification against mean query vector
    q_mean = np.mean(np.stack(q_vecs, axis=0), axis=0).astype(np.float32)
    diversified = mmr_select(cand_list, X, q_mean, k=max(top_k*3, top_k), lambda_mult=mmr_lambda)

    # 3) Cross-encoder re-rank (optional)
    reranked = rerank_cross_encoder(reranker, q, diversified, meta, top_k=max(top_k*2, top_k))

    # 4) Per-document cap for breadth
    per_src: Dict[str,int] = {}
    ordered: List[int] = []
    for i in reranked:
        src = meta["docs"][i]["source"]
        per_src[src] = per_src.get(src, 0) + 1
        if per_src[src] <= PER_DOC_CAP:
            ordered.append(i)
        if len(ordered) >= top_k:
            break
    if len(ordered) < top_k:
        extra = [i for i in reranked if i not in ordered][: (top_k - len(ordered))]
        ordered += extra

    results = []
    for i in ordered[:top_k]:
        d = meta["docs"][i]
        results.append({
            "similarity": float(X[i] @ q_mean),  # approx similarity score
            "text": d["text"],
            "source": d["source"],
            "page": d["page"],
            "chunk_id": d["chunk_id"]
        })
    return results

# =========================
# Prompt builder
# =========================
def build_prompt(context_items: List[Dict[str, Any]], question: str) -> str:
    blocks = []
    for i, it in enumerate(context_items, 1):
        fn = Path(it["source"]).name
        pg = it["page"]
        excerpt = it["text"][:MAX_EXCERPT] + (" …" if len(it["text"]) > MAX_EXCERPT else "")
        blocks.append(f"[{i}] {fn} (page {pg})\n{excerpt}")
    context = "\n\n".join(blocks)
    prompt = f"""You are a careful researcher. Use ONLY the context below.

TASKS
1) If the user wants specific papers, list the best filenames explicitly.
2) Answer the question using the context; cite chunks like [1] and include (filename, page).
3) If the context is insufficient, say exactly what is missing or which paper/pages to consult.

CONTEXT
{context}

QUESTION
{question}

ANSWER (cite with [n] and filename+page):
"""
    return prompt

# =========================
# Commands
# =========================
def cmd_index(args):
    doc_root = Path(DOC_ROOT)
    out_dir = ensure_dir(INDEX_DIR)
    meta_path = out_dir / "metadata.json"
    faiss_path = out_dir / "index.faiss"
    sk_marker  = out_dir / "index_sklearn.json"
    mat_path   = out_dir / "embeddings.npy"

    setup_logging(out_dir)
    logging.info("Indexing from: %s", doc_root)

    t0 = time.time()
    docs = build_documents(doc_root)
    if not docs:
        logging.warning("No chunks extracted. Exiting.")
        return

    texts = [d["text"] for d in docs]
    logging.info("Total chunks: %d", len(texts))

    logging.info("Loading embeddings: %s", EMB_MODEL)
    emb_model = SentenceTransformer(EMB_MODEL)

    logging.info("Encoding chunks…")
    X = embed_chunks(emb_model, texts)
    np.save(str(mat_path), X)

    # metadata
    meta = {
        "emb_model": EMB_MODEL,
        "llm_model": LLM_MODEL,
        "doc_root": str(doc_root),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "top_k": TOP_K,
        "widen_k": WIDEN_K,
        "variants_n": VARIANTS_N,
        "mmr_lambda": MMR_LAMBDA,
        "per_doc_cap": PER_DOC_CAP,
        "docs": docs,
    }
    save_json(meta, meta_path)
    logging.info("Saved metadata: %s", meta_path)

    if _HAS_FAISS:
        logging.info("Building FAISS index…")
        index = faiss_build_index(X)
        faiss_save(index, faiss_path)
        logging.info("Saved FAISS index: %s", faiss_path)
        if sk_marker.exists():
            sk_marker.unlink(missing_ok=True)
    else:
        logging.info("FAISS not available. Using sklearn fallback (rebuilt at chat time).")
        save_json({"backend": "sklearn"}, sk_marker)

    dt = time.time() - t0
    logging.info("Index build complete (%.1fs).", dt)

def load_index_and_meta() -> Tuple[Dict[str, Any], np.ndarray, Any, str]:
    out_dir = Path(INDEX_DIR)
    meta_path = out_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No metadata found at {meta_path}. Run 'index' first.")
    meta = load_json(meta_path)
    X = np.load(str(out_dir / "embeddings.npy"))
    if _HAS_FAISS and (out_dir / "index.faiss").exists():
        index = faiss_load(out_dir / "index.faiss")
        backend = "faiss"
    else:
        index = sk_build_index(X)
        backend = "sklearn"
    return meta, X, index, backend

def cmd_stats(args):
    out_dir = Path(INDEX_DIR)
    setup_logging(out_dir)
    meta, X, index, backend = load_index_and_meta()
    n_docs = len(meta["docs"])
    n_pdfs = len(set(Path(d["source"]).name for d in meta["docs"]))
    logging.info("Index backend: %s", backend)
    logging.info("Embedding model: %s", meta["emb_model"])
    logging.info("LLM model: %s", meta["llm_model"])
    logging.info("Chunks: %d | Files: %d", n_docs, n_pdfs)
    logging.info("Chunk size: %d | overlap: %d", meta["chunk_size"], meta["chunk_overlap"])

def cmd_chat(args):
    out_dir = Path(INDEX_DIR)
    setup_logging(out_dir)
    logging.info("Loading index + metadata…")
    meta, X, index, backend = load_index_and_meta()
    top_k = meta.get("top_k", TOP_K)

    logging.info("Loading embeddings: %s", meta["emb_model"])
    emb = SentenceTransformer(meta["emb_model"])

    logging.info("Loading LLM: %s", meta["llm_model"])
    tok = AutoTokenizer.from_pretrained(meta["llm_model"])
    model = AutoModelForCausalLM.from_pretrained(
        meta["llm_model"],
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
    )
    gen = pipeline("text-generation", model=model, tokenizer=tok)

    # BM25
    texts = [d["text"] for d in meta["docs"]]
    logging.info("Building BM25 in-memory index…")
    bm25, tokenized = build_bm25_index(texts)

    # Cross-encoder reranker (optional)
    if CrossEncoder is not None:
        try:
            reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
            logging.info("Cross-encoder reranker loaded.")
        except Exception as e:
            logging.warning("Cross-encoder not available (%s). Continuing without.", e)
            reranker = None
    else:
        reranker = None

    print("\nType your question (or 'find <query>' for a paper search, or 'exit').\n")
    while True:
        try:
            q = input("Q> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            print("Bye.")
            break

        if q.lower().startswith("find "):
            query = q[5:].strip()
            ctx_items = retrieve_deep(
                gen, query, emb, meta, X, index, backend, top_k*3,
                bm25=bm25, tokenized=tokenized, reranker=reranker,
                widen_k=WIDEN_K, variants_n=VARIANTS_N, mmr_lambda=MMR_LAMBDA
            )
            print("\n--- TOP MATCHES ---")
            for i, it in enumerate(ctx_items, 1):
                print(f"[{i}] {Path(it['source']).name} (p.{it['page']})  score≈{it['similarity']:.3f}")
            print("")
            continue

        ctx_items = retrieve_deep(
            gen, q, emb, meta, X, index, backend, top_k,
            bm25=bm25, tokenized=tokenized, reranker=reranker,
            widen_k=WIDEN_K, variants_n=VARIANTS_N, mmr_lambda=MMR_LAMBDA
        )

        if not ctx_items:
            print("\n--- ANSWER ---\nI couldn’t retrieve relevant context. Try rephrasing or use 'find <keywords>'.\n")
            continue

        prompt = build_prompt(ctx_items, q)
        out = gen(
            prompt,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=True,
            temperature=0.3,
            top_p=0.9
        )[0]["generated_text"]

        # strip possible echo
        ans = out[len(prompt):].strip() if out.startswith(prompt) else out.strip()
        print("\n--- ANSWER ---\n", ans)
        print("\n--- SOURCES ---")
        for i, it in enumerate(ctx_items, 1):
            print(f"[{i}] {Path(it['source']).name} (p.{it['page']})  score≈{it['similarity']:.3f}")
        print("")


# =========================
# Main
# =========================
def main():
    parser = argparse.ArgumentParser(description="Deep RAG over PDFs with SmolLM2.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("index", help="Build/update the vector index from PDFs.")
    sub.add_parser("chat", help="Interactive RAG Q&A with citations.")
    sub.add_parser("stats", help="Show index statistics and configuration.")
    args = parser.parse_args()

    if args.cmd == "index":
        cmd_index(args)
    elif args.cmd == "chat":
        cmd_chat(args)
    elif args.cmd == "stats":
        cmd_stats(args)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
