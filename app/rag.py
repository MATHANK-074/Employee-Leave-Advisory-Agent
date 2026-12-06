"""RAG module for Employee Leave Policy retrieval with grading and query rewriting."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_POLICIES_DIR = Path(__file__).resolve().parent.parent / "data" / "policies"

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "if", "in", "is", "it", "many", "may", "me",
    "my", "of", "on", "or", "the", "to", "what", "when", "where", "which",
    "who", "will", "with", "would", "you", "your",
}

_GENERIC_DOMAIN_TERMS = {
    "company", "employee", "employees", "policy", "policies", "rule", "rules",
}

_SYNONYM_EXPANSIONS = {
    "pto": "annual leave",
    "vacation": "annual leave",
    "holiday": "public holiday working days",
    "ill": "sick leave",
    "medical": "sick leave",
    "doctor": "sick leave",
    "lwp": "unpaid leave insufficient balance",
    "shortfall": "insufficient balance alternatives unpaid leave",
    "not enough": "insufficient balance alternatives",
    "maternity": "parental leave",
    "paternity": "parental leave",
    "submit": "leave approval submission",
    "apply": "leave approval submission",
    "notice": "notice period advance",
}


@dataclass
class PolicyChunk:
    """Represents a single section chunk from a policy document."""

    content: str
    document_name: str
    section_name: str
    source_reference: str


class PolicyRAG:
    """Vector-based policy retriever using SentenceTransformers + FAISS with TF-IDF fallback."""

    def __init__(
        self,
        policies_dir: Path | str | None = None,
        model_name: str = "all-MiniLM-L6-v2",
        relevance_threshold: float | None = None,
        dense_relevance_threshold: float = 0.35,
        tfidf_relevance_threshold: float = 0.22,
        prefer_dense: bool = True,
    ) -> None:
        """Initialize PolicyRAG with backend-specific relevance thresholds.

        dense_relevance_threshold applies when SentenceTransformer + FAISS IndexFlatIP
        is actually initialized (dense cosine scores are typically higher for weak
        matches than sparse TF-IDF scores). tfidf_relevance_threshold applies when
        the TF-IDF fallback is active. relevance_threshold, if explicitly provided,
        overrides both.
        """
        self.policies_dir = Path(policies_dir) if policies_dir else DEFAULT_POLICIES_DIR
        self.model_name = model_name
        self._explicit_threshold = relevance_threshold
        self.dense_relevance_threshold = dense_relevance_threshold
        self.tfidf_relevance_threshold = tfidf_relevance_threshold
        self.chunks: list[PolicyChunk] = []
        self.backend: str = "uninitialized"
        self._dense_model: Any = None
        self._faiss_index: Any = None
        self._tfidf_vectorizer: Any = None
        self._tfidf_matrix: Any = None

        self._load_documents()
        self._build_index(prefer_dense=prefer_dense)
        self.relevance_threshold = self._active_relevance_threshold()

    def _is_dense_active(self) -> bool:
        """Return True only when SentenceTransformer and FAISS are genuinely initialized."""
        return self._dense_model is not None and self._faiss_index is not None

    def _active_relevance_threshold(self) -> float:
        """Return the relevance threshold calibrated for the active retrieval backend."""
        if self._explicit_threshold is not None:
            return self._explicit_threshold
        return self.dense_relevance_threshold if self._is_dense_active() else self.tfidf_relevance_threshold

    @staticmethod
    def _read_document_text(file_path: Path) -> str | None:
        """Read text from .md, .txt, and optionally .pdf/.docx policy files."""
        suffix = file_path.suffix.lower()
        if suffix in {".md", ".txt"}:
            return file_path.read_text(encoding="utf-8")
        if suffix == ".pdf":
            try:
                from pypdf import PdfReader  # type: ignore

                reader = PdfReader(str(file_path))
                return "\n".join(page.extract_text() or "" for page in reader.pages)
            except Exception:
                return None
        if suffix == ".docx":
            try:
                import docx  # type: ignore

                doc = docx.Document(str(file_path))
                return "\n".join(p.text for p in doc.paragraphs)
            except Exception:
                return None
        return None

    def _load_documents(self) -> None:
        """Load and split markdown/text/PDF/DOCX policy files into section chunks."""
        self.chunks = []
        if not self.policies_dir.exists():
            return

        for file_path in sorted(self.policies_dir.glob("*")):
            text = self._read_document_text(file_path)
            if not text:
                continue
            doc_name = file_path.name
            current_section = "General"
            buffer: list[str] = []

            for line in text.splitlines():
                heading_match = re.match(r"^#{1,3}\s+(.+)$", line.strip())
                if heading_match:
                    if buffer:
                        body = "\n".join(buffer).strip()
                        if body:
                            self.chunks.append(
                                PolicyChunk(
                                    content=body,
                                    document_name=doc_name,
                                    section_name=current_section,
                                    source_reference=f"{doc_name} > {current_section}",
                                )
                            )
                        buffer = []
                    current_section = heading_match.group(1).strip()
                else:
                    buffer.append(line)

            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    self.chunks.append(
                        PolicyChunk(
                            content=body,
                            document_name=doc_name,
                            section_name=current_section,
                            source_reference=f"{doc_name} > {current_section}",
                        )
                    )

    def _build_index(self, prefer_dense: bool = True) -> None:
        """Build FAISS index with all-MiniLM-L6-v2 if available, else TF-IDF index."""
        if not self.chunks:
            self.backend = "empty"
            return

        corpus = [f"{c.section_name}\n{c.content}" for c in self.chunks]

        if prefer_dense and os.getenv("DISABLE_DENSE_RAG", "").lower() not in {"1", "true", "yes"}:
            try:
                import faiss  # type: ignore
                from sentence_transformers import SentenceTransformer  # type: ignore

                model = SentenceTransformer(self.model_name)
                embeddings = model.encode(corpus, normalize_embeddings=True)
                embeddings = np.asarray(embeddings, dtype="float32")
                index = faiss.IndexFlatIP(embeddings.shape[1])
                index.add(embeddings)

                self._dense_model = model
                self._faiss_index = index
                self.backend = f"sentence-transformers({self.model_name})+faiss"
                return
            except Exception:
                # Fall back cleanly when sentence-transformers/faiss or model weights are unavailable.
                pass

        from sklearn.feature_extraction.text import TfidfVectorizer

        self._tfidf_vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
        )
        self._tfidf_matrix = self._tfidf_vectorizer.fit_transform(corpus)
        self.backend = "tfidf-fallback"

    def _raw_search(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Execute raw similarity search against the active index."""
        if not self.chunks or not query.strip():
            return []

        k = min(top_k, len(self.chunks))

        if self._dense_model is not None and self._faiss_index is not None:
            q_emb = self._dense_model.encode([query], normalize_embeddings=True)
            q_emb = np.asarray(q_emb, dtype="float32")
            scores, indices = self._faiss_index.search(q_emb, k)
            results: list[dict[str, Any]] = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0:
                    continue
                chunk = self.chunks[int(idx)]
                results.append(
                    {
                        "content": chunk.content,
                        "document_name": chunk.document_name,
                        "section_name": chunk.section_name,
                        "source_reference": chunk.source_reference,
                        "relevance_score": round(float(score), 4),
                    }
                )
            return results

        if self._tfidf_vectorizer is not None and self._tfidf_matrix is not None:
            from sklearn.metrics.pairwise import cosine_similarity

            q_vec = self._tfidf_vectorizer.transform([query])
            sims = cosine_similarity(q_vec, self._tfidf_matrix).flatten()
            ranked_indices = np.argsort(sims)[::-1][:k]
            results = []
            for idx in ranked_indices:
                chunk = self.chunks[int(idx)]
                results.append(
                    {
                        "content": chunk.content,
                        "document_name": chunk.document_name,
                        "section_name": chunk.section_name,
                        "source_reference": chunk.source_reference,
                        "relevance_score": round(float(sims[int(idx)]), 4),
                    }
                )
            return results

        return []

    @staticmethod
    def _meaningful_tokens(text: str) -> set[str]:
        tokens = set(re.findall(r"[a-zA-Z]{2,}", text.lower()))
        return tokens - _STOPWORDS - _GENERIC_DOMAIN_TERMS

    def grade_retrieval(self, query: str, results: list[dict[str, Any]]) -> bool:
        """Determine whether retrieved chunks are genuinely relevant to the query."""
        if not results:
            return False

        threshold = self._active_relevance_threshold()
        top_score = results[0]["relevance_score"]
        if top_score < threshold:
            return False

        query_tokens = self._meaningful_tokens(query)
        if not query_tokens:
            return False

        combined_text = " ".join(
            f"{r['section_name']} {r['content']}" for r in results[:2]
        ).lower()
        doc_tokens = self._meaningful_tokens(combined_text)
        overlap = query_tokens & doc_tokens

        # High-score bypass is calibrated per backend (dense embeddings vs sparse TF-IDF).
        high_confidence_threshold = 0.65 if self._is_dense_active() else 0.55
        return len(overlap) >= 1 or top_score >= high_confidence_threshold

    def rewrite_query(self, query: str, context: str | None, attempt: int) -> str:
        """Rewrite an unsuccessful query using synonym expansion and session context."""
        lowered = query.lower()
        expansions: list[str] = []
        for term, replacement in _SYNONYM_EXPANSIONS.items():
            if re.search(rf"\b{re.escape(term)}\b", lowered):
                expansions.append(replacement)

        parts = [query]
        if expansions:
            parts.extend(expansions)
        if attempt >= 2 and context:
            parts.append(context)
        return " ".join(parts).strip()

    def search(
        self,
        query: str,
        top_k: int = 3,
        context: str | None = None,
        max_rewrites: int = 2,
    ) -> dict[str, Any]:
        """Search policy documents with grading and up to max_rewrites query rewrites."""
        attempts: list[dict[str, Any]] = []
        original_query = query.strip()
        current_query = original_query

        for attempt_idx in range(max_rewrites + 1):
            results = self._raw_search(current_query, top_k=top_k)
            relevant = self.grade_retrieval(current_query, results)
            attempts.append(
                {
                    "attempt": attempt_idx + 1,
                    "query": current_query,
                    "top_score": results[0]["relevance_score"] if results else 0.0,
                    "relevant": relevant,
                }
            )
            if relevant:
                return {
                    "found": True,
                    "needs_hr_clarification": False,
                    "query": query,
                    "final_query": current_query,
                    "backend": self.backend,
                    "attempts": attempts,
                    "results": results,
                }

            if attempt_idx < max_rewrites:
                current_query = self.rewrite_query(original_query, context=context, attempt=attempt_idx + 1)

        return {
            "found": False,
            "needs_hr_clarification": True,
            "query": query,
            "final_query": current_query,
            "backend": self.backend,
            "attempts": attempts,
            "results": [],
            "message": (
                "No sufficiently relevant policy section was found after query rewriting. "
                "Please clarify with HR."
            ),
        }


_default_rag: PolicyRAG | None = None


def get_rag_instance() -> PolicyRAG:
    """Return a cached PolicyRAG instance."""
    global _default_rag
    if _default_rag is None:
        _default_rag = PolicyRAG()
    return _default_rag
