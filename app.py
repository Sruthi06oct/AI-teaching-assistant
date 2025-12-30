import os
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import streamlit as st
from PyPDF2 import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# =========================
# CONFIG & DIRECTORIES
# =========================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
UPLOAD_DIR = os.path.join(DATA_DIR, "uploads")
INDEX_DIR = os.path.join(DATA_DIR, "index")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(INDEX_DIR, exist_ok=True)

# Safe / light settings
MAX_PAGES = 30          # only read first 30 pages to avoid overload
CHUNK_SIZE = 1000       # characters per chunk
CHUNK_OVERLAP = 150
MAX_CHUNKS = 300        # safety cap
TOP_K = 5               # number of chunks for answers
SIMILARITY_THRESHOLD = 0.08  # if lower than this → say "not found"


# =========================
# HELPER FUNCTIONS
# =========================

def save_uploaded_file(uploaded_file) -> str:
    """Save a Streamlit uploaded file to disk and return the path."""
    path = os.path.join(UPLOAD_DIR, uploaded_file.name)
    with open(path, "wb") as f:
        f.write(uploaded_file.read())
    return path


def pdf_to_text(path: str, max_pages: int = MAX_PAGES) -> str:
    """
    Read a PDF and return text from first max_pages pages.
    """
    reader = PdfReader(path)
    pages = []
    for page_no, p in enumerate(reader.pages):
        if max_pages is not None and page_no >= max_pages:
            break
        text = p.extract_text()
        if text:
            pages.append(text)
    return "\n".join(pages).strip()


def detect_sections_from_text(full_text: str) -> List[Tuple[str, str]]:
    """
    Very simple detection of sections like CHAPTER/UNIT/MODULE.
    Returns list of (title, text).
    """
    lines = [l for l in full_text.splitlines() if l.strip()]
    sections: List[Tuple[str, str]] = []

    current_title = "Whole Book"
    current_lines: List[str] = []

    for line in lines:
        upper = line.strip().upper()
        if (
            upper.startswith("CHAPTER ")
            or upper.startswith("UNIT ")
            or upper.startswith("MODULE ")
        ):
            if current_lines:
                sections.append((current_title, "\n".join(current_lines)))
            current_title = line.strip()
            current_lines = []
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_title, "\n".join(current_lines)))

    if not sections:
        return [("Whole Book", full_text)]

    return sections


def simple_sentence_split(text: str) -> List[str]:
    """
    Tiny sentence splitter using ., ?, ! as delimiters.
    Not perfect, but OK for notes/textbooks.
    """
    raw = []
    sent = ""
    for ch in text:
        sent += ch
        if ch in ".?!":
            if sent.strip():
                raw.append(sent.strip())
            sent = ""
    if sent.strip():
        raw.append(sent.strip())
    return raw


# =========================
# RAG ENGINE (TF-IDF + cosine)
# =========================

class RAGEngine:
    def __init__(self):
        pass

    # ---------- Index helpers ----------

    def _index_path(self, pdf_id: str) -> str:
        return os.path.join(INDEX_DIR, f"{pdf_id}.pkl")

    def _save_index(self, pdf_id: str, data: Dict[str, Any]) -> None:
        import pickle
        with open(self._index_path(pdf_id), "wb") as f:
            pickle.dump(data, f)

    def _load_index(self, pdf_id: str) -> Dict[str, Any]:
        import pickle
        path = self._index_path(pdf_id)
        if not os.path.exists(path):
            raise FileNotFoundError(f"No index found for {pdf_id}")
        with open(path, "rb") as f:
            return pickle.load(f)

    def list_indexed_pdfs(self) -> List[Dict[str, str]]:
        """
        Return list of indexed books: [{pdf_id, title}, ...]
        """
        import pickle
        books = []
        for fname in os.listdir(INDEX_DIR):
            if not fname.endswith(".pkl"):
                continue
            pdf_id = os.path.splitext(fname)[0]
            with open(os.path.join(INDEX_DIR, fname), "rb") as f:
                data = pickle.load(f)
            books.append({"pdf_id": pdf_id, "title": data.get("title", pdf_id)})
        return books

    # ---------- Chunking & Indexing ----------

    def _chunk_text(self, text: str) -> List[str]:
        text = text.strip()
        if not text:
            return []

        if len(text) <= CHUNK_SIZE:
            return [text]

        chunks = []
        start = 0
        n = len(text)

        while start < n and len(chunks) < MAX_CHUNKS:
            end = min(start + CHUNK_SIZE, n)
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - CHUNK_OVERLAP
            if start < 0:
                start = 0

        return [c for c in chunks if c.strip()]

    def index_pdf(self, full_text: str, pdf_id: str, title: str = None) -> None:
        """
        Build TF-IDF index for a textbook and save it.
        """
        chunks = self._chunk_text(full_text)
        if not chunks:
            raise ValueError("No text to index from this PDF.")

        # Fit TF-IDF on all chunks
        vectorizer = TfidfVectorizer(stop_words="english")
        chunk_vectors = vectorizer.fit_transform(chunks)  # sparse matrix

        data = {
            "pdf_id": pdf_id,
            "title": title or pdf_id,
            "chunks": chunks,
            "vectorizer": vectorizer,
            "chunk_vectors": chunk_vectors,
        }
        self._save_index(pdf_id, data)

    # ---------- QA ----------

    def _retrieve_chunks(
        self, data: Dict[str, Any], question: str
    ) -> Tuple[List[int], np.ndarray]:
        vectorizer: TfidfVectorizer = data["vectorizer"]
        chunk_vectors = data["chunk_vectors"]  # sparse (n_chunks, vocab)

        q_vec = vectorizer.transform([question])  # (1, vocab)
        sims = cosine_similarity(q_vec, chunk_vectors).flatten()  # (n_chunks,)

        top_idx = np.argsort(-sims)[:TOP_K]
        top_scores = sims[top_idx]
        return top_idx, top_scores

    def answer_question(
        self,
        pdf_id: str,
        question: str,
        mode: str = "short",
    ) -> Tuple[str, str, List[Dict[str, Any]]]:
        """
        Answer by retrieving relevant chunks and extracting sentences.
        No LLM, fully offline.
        """
        try:
            data = self._load_index(pdf_id)
        except FileNotFoundError:
            return "No index for this textbook. Index it first.", "error", []

        chunks = data["chunks"]
        if not chunks:
            return "No content available in this textbook.", "error", []

        top_idx, top_scores = self._retrieve_chunks(data, question)

        if len(top_scores) == 0 or float(top_scores[0]) < SIMILARITY_THRESHOLD:
            msg = (
                "I’m not sure, this answer is not clearly present in the uploaded "
                "textbook content."
            )
            return msg, "not_found", []

        citations: List[Dict[str, Any]] = []
        selected_chunks = [chunks[i] for i in top_idx]

        # build citations + candidate text
        for rank, (idx, score, text) in enumerate(
            zip(top_idx, top_scores, selected_chunks), start=1
        ):
            preview = text[:250].replace("\n", " ")
            citations.append(
                {
                    "rank": rank,
                    "chunk_index": int(idx),
                    "score": float(score),
                    "preview": preview,
                }
            )

        # --- simple extractive answer: pick best sentences from top chunks ---

        all_sentences = []
        for text in selected_chunks:
            all_sentences.extend(simple_sentence_split(text))

        if not all_sentences:
            msg = (
                "I found related parts, but couldn't extract a clean sentence answer."
            )
            return msg, "not_found", citations

        # Score each sentence by TF-IDF similarity to the question
        vectorizer = TfidfVectorizer(stop_words="english")
        sent_vectors = vectorizer.fit_transform(all_sentences)
        q_vec = vectorizer.transform([question])
        sent_sims = cosine_similarity(q_vec, sent_vectors).flatten()
        sent_order = np.argsort(-sent_sims)

        if mode == "short":
            n_sent = 3
        elif mode == "detailed":
            n_sent = 7
        else:  # simple
            n_sent = 4

        picked = []
        for idx in sent_order[: n_sent * 2]:  # small oversampling, then deduplicate
            s = all_sentences[idx].strip()
            if s and s not in picked:
                picked.append(s)
            if len(picked) >= n_sent:
                break

        answer = " ".join(picked)
        if not answer.strip():
            answer = (
                "I tried to search the textbook, but couldn't form a clear answer. "
                "Please try asking in a different way."
            )

        return answer, "ok", citations

    # ---------- Summaries (extractive) ----------

    def summarize_book(self, pdf_id: str) -> str:
        """
        Simple extractive summary: pick top TF-IDF sentences from all chunks.
        """
        data = self._load_index(pdf_id)
        chunks = data["chunks"]
        if not chunks:
            return "No content available to summarize."

        full_text = "\n".join(chunks)
        sentences = simple_sentence_split(full_text)
        if len(sentences) <= 5:
            return full_text

        vectorizer = TfidfVectorizer(stop_words="english")
        sent_vectors = vectorizer.fit_transform(sentences)
        # rank by sentence length * tf-idf norm (gives informative sentences)
        norms = np.linalg.norm(sent_vectors.toarray(), axis=1)
        lengths = np.array([len(s) for s in sentences], dtype=float)
        scores = norms * np.sqrt(lengths)
        order = np.argsort(-scores)

        top_n = min(10, len(sentences))
        picked = [sentences[i] for i in order[:top_n]]

        summary = " ".join(picked)
        return summary

    def summarize_sections(self, full_text: str) -> str:
        """
        For each detected section, pick a few top sentences as summary.
        """
        sections = detect_sections_from_text(full_text)
        if not sections:
            return "No sections detected."

        parts = []
        for title, text in sections:
            sentences = simple_sentence_split(text)
            if not sentences:
                continue
            vectorizer = TfidfVectorizer(stop_words="english")
            sent_vectors = vectorizer.fit_transform(sentences)
            norms = np.linalg.norm(sent_vectors.toarray(), axis=1)
            lengths = np.array([len(s) for s in sentences], dtype=float)
            scores = norms * np.sqrt(lengths)
            order = np.argsort(-scores)

            top_n = min(5, len(sentences))
            picked = [f"- {sentences[i]}" for i in order[:top_n]]

            sec_summary = f"### {title}\n" + "\n".join(picked)
            parts.append(sec_summary)

        return "\n\n---\n\n".join(parts)


# =========================
# STREAMLIT APP
# =========================

st.set_page_config(page_title="AI Teaching Assistant (Offline RAG)", layout="wide")

st.title("📚 AI Teaching Assistant – Offline RAG over Your Textbooks")
st.caption("No API key, no internet. TF-IDF based search & summaries 💛")

if "rag_engine" not in st.session_state:
    st.session_state.rag_engine = RAGEngine()
engine = st.session_state.rag_engine

# ----- Sidebar: Upload & Index -----

st.sidebar.header("Step 1: Upload Textbooks (PDF)")
st.sidebar.caption(
    f"(Safe mode: only first {MAX_PAGES} pages, up to {MAX_CHUNKS} chunks)"
)

uploaded_pdfs = st.sidebar.file_uploader(
    "Upload one or more PDFs",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploaded_pdfs:
    if st.sidebar.button("📖 Index Uploaded Textbooks"):
        total_files = len(uploaded_pdfs)
        file_counter = 0
        progress_bar = st.sidebar.progress(0, text="Starting indexing...")

        for pdf_file in uploaded_pdfs:
            file_counter += 1
            with st.spinner(f"Indexing {pdf_file.name} ..."):
                pdf_path = save_uploaded_file(pdf_file)
                full_text = pdf_to_text(pdf_path, max_pages=MAX_PAGES)

                if not full_text.strip():
                    st.warning(
                        f"⚠ {pdf_file.name}: No readable text found in this PDF. "
                        "It may be a scanned image-only file. Skipping."
                    )
                else:
                    pdf_id = Path(pdf_path).stem
                    try:
                        engine.index_pdf(full_text, pdf_id, title=pdf_file.name)
                        st.success(f"Indexed: {pdf_file.name}")
                    except ValueError as e:
                        st.error(f"Failed to index {pdf_file.name}: {e}")
                    except Exception as e:
                        st.error(f"Unexpected error while indexing {pdf_file.name}: {e}")

            progress_bar.progress(
                int(file_counter * 100 / total_files),
                text=f"Indexed {file_counter}/{total_files} file(s)",
            )

        progress_bar.empty()
        st.sidebar.success("Indexing process finished ✅")

st.sidebar.markdown("---")
st.sidebar.subheader("Indexed Textbooks")

indexed_books = engine.list_indexed_pdfs()
if not indexed_books:
    st.sidebar.info("No textbooks indexed yet.")
else:
    for b in indexed_books:
        st.sidebar.write(f"📘 **{b['title']}**  (ID: `{b['pdf_id']}`)")

# ----- Main Area -----

if not indexed_books:
    st.info("Upload and index at least one textbook using the sidebar.")
else:
    titles = [b["title"] for b in indexed_books]
    ids = [b["pdf_id"] for b in indexed_books]

    choice = st.selectbox(
        "Select active textbook:",
        options=list(range(len(titles))),
        format_func=lambda i: titles[i],
    )

    active_pdf_id = ids[choice]
    active_title = titles[choice]

    st.markdown(f"### 📕 Active Textbook: `{active_title}`")

    tab1, tab2 = st.tabs(["❓ Ask Questions", "📝 Summaries"])

    # ---- Tab 1: Q&A ----
    with tab1:
        st.subheader("Ask a question from this textbook")

        question = st.text_input(
            "Enter your question (e.g., What is Artificial Intelligence?)"
        )

        mode_label = st.radio(
            "Answer style:",
            ["Short definition", "Detailed answer", "Explain like I'm 10"],
            horizontal=True,
        )

        if mode_label == "Short definition":
            mode = "short"
        elif mode_label == "Detailed answer":
            mode = "detailed"
        else:
            mode = "simple"

        if st.button("Get Answer"):
            if not question.strip():
                st.warning("Please type a question first.")
            else:
                with st.spinner("Searching textbook and extracting answer..."):
                    answer, status, citations = engine.answer_question(
                        active_pdf_id, question, mode
                    )

                if status == "ok":
                    st.success("Answer (based only on this textbook):")
                    st.write(answer)

                    if citations:
                        with st.expander("📌 View relevant passages from the textbook"):
                            for c in citations:
                                st.markdown(
                                    f"**Source {c['rank']}** "
                                    f"(chunk #{c['chunk_index']}, score: {c['score']:.3f})"
                                )
                                st.write(c["preview"])
                                st.markdown("---")
                else:
                    st.error(answer)

    # ---- Tab 2: Summaries ----
    with tab2:
        st.subheader("Generate summaries for this textbook")

        col1, col2 = st.columns(2)

        with col1:
            if st.button("Full Book Summary (Indexed Part)"):
                with st.spinner("Creating extractive summary..."):
                    summary = engine.summarize_book(active_pdf_id)
                st.success("Full Summary:")
                st.text_area("Textbook Summary", summary, height=400)

        with col2:
            if st.button("Section-wise Summary (Chapters/Units)"):
                pdf_path_guess = os.path.join(UPLOAD_DIR, active_title)
                if not os.path.exists(pdf_path_guess):
                    st.warning(
                        "Original PDF not found in uploads folder. "
                        "Please re-upload the PDF if you need section-wise summary."
                    )
                else:
                    full_text = pdf_to_text(pdf_path_guess, max_pages=MAX_PAGES)
                    with st.spinner("Summarizing sections..."):
                        sec_summary = engine.summarize_sections(full_text)
                    st.success("Section-wise Summary:")
                    st.markdown(sec_summary)
