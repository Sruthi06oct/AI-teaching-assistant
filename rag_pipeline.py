import os
import pickle
from typing import Dict, Any, List, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder
from openai import OpenAI

from . import config
from .pdf_utils import detect_sections_from_text


# ---------- Helper: cosine similarity ----------

def cosine_sim(query_vec: np.ndarray, doc_matrix: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity between query_vec (d,) and doc_matrix (n, d).
    Returns (n,) similarity scores.
    """
    doc_norms = np.linalg.norm(doc_matrix, axis=1) + 1e-10
    query_norm = np.linalg.norm(query_vec) + 1e-10
    sims = (doc_matrix @ query_vec) / (doc_norms * query_norm)
    return sims


class RAGEngine:
    def __init__(self):
        # Bi-encoder for embeddings
        self.encoder = SentenceTransformer(config.EMBEDDING_MODEL)
        # Cross-encoder for reranking
        self.reranker = CrossEncoder(config.CROSS_ENCODER_MODEL)
        # LLM client
        self.client = OpenAI()  # needs OPENAI_API_KEY set in environment

    # ---------- Index file helpers ----------

    def _index_path(self, pdf_id: str) -> str:
        return os.path.join(config.INDEX_DIR, f"{pdf_id}.pkl")

    def _save_index(self, pdf_id: str, index_data: Dict[str, Any]) -> None:
        with open(self._index_path(pdf_id), "wb") as f:
            pickle.dump(index_data, f)

    def _load_index(self, pdf_id: str) -> Dict[str, Any]:
        path = self._index_path(pdf_id)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"No index found for pdf_id={pdf_id}. Please index it first."
            )
        with open(path, "rb") as f:
            return pickle.load(f)

    def list_indexed_pdfs(self) -> List[Dict[str, str]]:
        """
        List all indexed textbooks: [{pdf_id, title}, ...]
        """
        results = []
        if not os.path.exists(config.INDEX_DIR):
            return results
        for fname in os.listdir(config.INDEX_DIR):
            if not fname.endswith(".pkl"):
                continue
            pdf_id = os.path.splitext(fname)[0]
            data = self._load_index(pdf_id)
            results.append({
                "pdf_id": pdf_id,
                "title": data.get("title", pdf_id),
            })
        return results

    # ---------- Chunking ----------

    def _chunk_text(self, text: str) -> List[str]:
        """
        Simple character chunking with overlap.
        """
        text = text.strip()
        chunks = []
        start = 0
        n = len(text)

        while start < n:
            end = min(start + config.CHUNK_SIZE, n)
            chunk = text[start:end]
            chunks.append(chunk)
            start = end - config.CHUNK_OVERLAP
            if start < 0:
                start = 0

        return [c for c in chunks if c.strip()]

    # ---------- Index building ----------

    def index_pdf(self, full_text: str, pdf_id: str, title: str = None) -> None:
        """
        Build embeddings/index for a given textbook text.
        """
        chunks = self._chunk_text(full_text)
        print(f"[RAG] Number of chunks for {pdf_id}: {len(chunks)}")

        if not chunks:
            raise ValueError("No text found in the PDF to index.")

        embeddings = self.encoder.encode(
            chunks,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

        index_data = {
            "pdf_id": pdf_id,
            "title": title or pdf_id,
            "chunks": chunks,
            "embeddings": embeddings,
        }
        self._save_index(pdf_id, index_data)

    # ---------- LLM call ----------

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        response = self.client.chat.completions.create(
            model=config.OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,
        )
        return response.choices[0].message.content.strip()

    # ---------- Question answering with reranking & citations ----------

    def answer_question(
        self,
        pdf_id: str,
        question: str,
        mode: str = "short",
    ) -> Tuple[str, str, List[Dict[str, Any]]]:
        """
        Answer question using only the indexed textbook.

        Returns:
            answer_text: str
            status: "ok" | "not_found" | "error"
            citations: list of {rank, score, preview}
        """
        try:
            index_data = self._load_index(pdf_id)
        except FileNotFoundError:
            return (
                "No index for this textbook. Please index it first.",
                "error",
                [],
            )

        chunks = index_data["chunks"]
        embeddings = index_data["embeddings"]

        # Embed question
        q_vec = self.encoder.encode(question, convert_to_numpy=True)

        # 1st stage: vector search
        sims = cosine_sim(q_vec, embeddings)
        candidate_idx = np.argsort(-sims)[: config.CANDIDATE_K]
        candidate_scores = sims[candidate_idx]

        if len(candidate_scores) == 0:
            msg = (
                "I’m not sure, this answer is not found in the uploaded textbook "
                "(based on the PDF content)."
            )
            return msg, "not_found", []

        max_sim = float(candidate_scores[0])

        # If similarity too low → answer not found
        if max_sim < config.SIMILARITY_THRESHOLD:
            msg = (
                "I’m not sure, this answer is not found in the uploaded textbook "
                "(based on the PDF content)."
            )
            return msg, "not_found", []

        # 2nd stage: cross-encoder reranking
        candidate_chunks = [chunks[i] for i in candidate_idx]
        pairs = [(question, c) for c in candidate_chunks]
        rerank_scores = self.reranker.predict(pairs)

        rerank_scores = np.array(rerank_scores)
        rerank_order = np.argsort(-rerank_scores)[: config.FINAL_TOP_K]

        final_idx = candidate_idx[rerank_order]
        final_scores = rerank_scores[rerank_order]

        selected_chunks = [chunks[i] for i in final_idx]

        # Prepare context for LLM
        context_parts = []
        citations: List[Dict[str, Any]] = []

        for rank, (idx, score, text) in enumerate(
            zip(final_idx, final_scores, selected_chunks),
            start=1,
        ):
            preview = text[:300].replace("\n", " ")
            context_parts.append(f"[Source {rank}] {text}")
            citations.append(
                {
                    "rank": rank,
                    "chunk_index": int(idx),
                    "score": float(score),
                    "preview": preview,
                }
            )

        context = "\n\n---\n\n".join(context_parts)

        # Style instruction based on mode
        if mode == "short":
            style_instruction = (
                "Give a short, exam-style definition or explanation in 3–4 sentences."
            )
        elif mode == "detailed":
            style_instruction = (
                "Give a detailed answer suitable for a 7-mark university exam."
            )
        elif mode == "simple":
            style_instruction = (
                "Explain like I am 10 years old, using simple words and a small example."
            )
        else:
            style_instruction = "Give a clear and concise explanation."

        system_prompt = (
            "You are an AI Teaching Assistant for a specific textbook. "
            "You MUST answer only using the provided context from that textbook. "
            "If the answer is not clearly present in the context, reply exactly with: "
            "\"I’m not sure, this answer is not found in the provided textbook.\""
        )

        user_prompt = f"""
Context from the textbook:
--------------------------
{context}

Student question:
-----------------
{question}

Answering instructions:
{style_instruction}

Now give the final answer below:
"""
        answer = self._call_llm(system_prompt, user_prompt)
        return answer, "ok", citations

    # ---------- Full textbook summary (map-reduce) ----------

    def summarize_book(self, pdf_id: str) -> str:
        """
        Summarize the entire textbook using map-reduce style.
        """
        index_data = self._load_index(pdf_id)
        chunks = index_data["chunks"]

        if not chunks:
            return "No content available to summarize."

        system_prompt = (
            "You are an AI Teaching Assistant. You will receive parts of a textbook "
            "and must summarize them for students."
        )

        partial_summaries = []
        batch_size = 5
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            joined = "\n\n".join(batch)
            user_prompt = f"""
Summarize the following part of a textbook in clear bullet points.
Focus on main concepts, definitions, and key ideas. Keep it short.

Text:
{joined}
"""
            partial = self._call_llm(system_prompt, user_prompt)
            partial_summaries.append(partial)

        combined = "\n\n".join(partial_summaries)
        final_user_prompt = f"""
You are given partial summaries of different parts of the same textbook.

Combine them into ONE clear summary of the whole textbook.
Write it as:
- A short paragraph overview
- Followed by 5–10 bullet points of key topics and concepts.

Partial summaries:
{combined}
"""
        final_summary = self._call_llm(system_prompt, final_user_prompt)
        return final_summary

    # ---------- Section-wise summary (chapters/units heuristic) ----------

    def summarize_sections(self, pdf_id: str, full_text: str) -> str:
        """
        Try to summarize by detected sections (CHAPTER / UNIT / MODULE).
        """
        sections = detect_sections_from_text(full_text)

        system_prompt = (
            "You are an AI Teaching Assistant. Summarize chapters or units "
            "in a way that is easy for students to revise."
        )

        section_summaries = []
        for title, text in sections:
            user_prompt = f"""
Section title: {title}

Summarize this section in 5–8 bullet points focusing on:
- Main concepts
- Important definitions
- Key formulas / examples (if any)

Section text:
{text}
"""
            summary = self._call_llm(system_prompt, user_prompt)
            section_summaries.append(f"### {title}\n{summary}")

        return "\n\n".join(section_summaries)
