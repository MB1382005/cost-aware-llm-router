"""Prompt normalization, structural query features, and lightweight text embedders."""

import re
from typing import Iterable, List, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

CODE_KEYWORDS = (
    "def ", "class ", "import ", "return ", "function ", "select ", "from ",
    "```", "python", "java", "sql", "algorithm", "code", "implement",
)
MATH_SYMBOLS = re.compile(r"[=+\-*/^%<>]|\\frac|\\sum|\\sqrt|\d+\.\d+")
WORD_RE = re.compile(r"\w+")

STRUCTURAL_FEATURE_NAMES = [
    "log_char_len",
    "log_word_count",
    "est_token_count",
    "avg_word_len",
    "line_count",
    "question_marks",
    "digit_ratio",
    "upper_ratio",
    "math_symbol_count",
    "code_keyword_hits",
    "has_multiple_choice",
    "punctuation_ratio",
]


def normalize_prompt(raw_prompt) -> str:
    """Convert RouterBench prompt (str or list of turns) into a clean string."""
    if raw_prompt is None:
        return ""
    if isinstance(raw_prompt, (list, tuple)):
        parts = [str(item).strip() for item in raw_prompt if item is not None]
        text = "\n".join(p for p in parts if p)
    else:
        text = str(raw_prompt)
    return text.strip()


def extract_structural_features(prompts: Iterable[str]) -> np.ndarray:
    """Extract 12 lightweight query-complexity features helpful for cost prediction."""
    rows: List[List[float]] = []
    for text in prompts:
        char_len = max(len(text), 1)
        words = WORD_RE.findall(text)
        word_count = max(len(words), 1)
        est_tokens = char_len / 4.0
        avg_word_len = sum(len(w) for w in words) / word_count
        line_count = text.count("\n") + 1
        q_marks = text.count("?")
        digits = sum(ch.isdigit() for ch in text) / char_len
        uppers = sum(ch.isupper() for ch in text) / char_len
        math_hits = len(MATH_SYMBOLS.findall(text))
        lower = text.lower()
        code_hits = sum(1 for kw in CODE_KEYWORDS if kw in lower)
        has_mc = 1.0 if ("(a)" in lower or "a)" in lower or "\na." in lower) else 0.0
        punct = sum(ch in ".,;:!?()[]{}\"'`-" for ch in text) / char_len

        rows.append([
            float(np.log1p(char_len)),
            float(np.log1p(word_count)),
            float(np.log1p(est_tokens)),
            float(avg_word_len),
            float(np.log1p(line_count)),
            float(q_marks),
            float(digits),
            float(uppers),
            float(np.log1p(math_hits)),
            float(code_hits),
            float(has_mc),
            float(punct),
        ])
    return np.asarray(rows, dtype=np.float32)


class QueryEmbedder:
    """Lightweight prompt encoder supporting SentenceTransformers or TF-IDF+SVD."""

    def __init__(
        self,
        backend: str = "minilm",
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        svd_dim: int = 128,
        batch_size: int = 128,
    ):
        self.backend = backend
        self.model_name = model_name
        self.svd_dim = svd_dim
        self.batch_size = batch_size
        self._st_model = None
        self._tfidf = None
        self._svd = None
        self.struct_scaler = StandardScaler()

    def _load_st_model(self):
        if self._st_model is None:
            from sentence_transformers import SentenceTransformer

            self._st_model = SentenceTransformer(self.model_name, device="cpu")
        return self._st_model

    def fit_transform(self, prompts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Fit embedder and structural scaler on training prompts."""
        struct_raw = extract_structural_features(prompts)
        struct_scaled = self.struct_scaler.fit_transform(struct_raw).astype(np.float32)

        if self.backend == "minilm":
            model = self._load_st_model()
            emb = model.encode(
                prompts,
                batch_size=self.batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(np.float32)
        elif self.backend == "tfidf":
            self._tfidf = TfidfVectorizer(
                max_features=10000,
                ngram_range=(1, 2),
                sublinear_tf=True,
            )
            tfidf_mat = self._tfidf.fit_transform(prompts)
            n_comp = min(self.svd_dim, max(2, min(tfidf_mat.shape) - 1))
            self._svd = TruncatedSVD(n_components=n_comp, random_state=42)
            emb = self._svd.fit_transform(tfidf_mat).astype(np.float32)
        else:
            raise ValueError(f"Unsupported embedder backend: {self.backend}")

        return emb, struct_scaled

    def transform(self, prompts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Transform prompts using the fitted embedder and structural scaler."""
        struct_raw = extract_structural_features(prompts)
        struct_scaled = self.struct_scaler.transform(struct_raw).astype(np.float32)

        if self.backend == "minilm":
            model = self._load_st_model()
            emb = model.encode(
                prompts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(np.float32)
        elif self.backend == "tfidf":
            tfidf_mat = self._tfidf.transform(prompts)
            emb = self._svd.transform(tfidf_mat).astype(np.float32)
        else:
            raise ValueError(f"Unsupported embedder backend: {self.backend}")

        return emb, struct_scaled

    def get_serializable_state(self) -> dict:
        """Return lightweight state for saving (SentenceTransformer reloads by name)."""
        return {
            "backend": self.backend,
            "model_name": self.model_name,
            "svd_dim": self.svd_dim,
            "batch_size": self.batch_size,
            "tfidf": self._tfidf,
            "svd": self._svd,
            "struct_scaler": self.struct_scaler,
        }

    @classmethod
    def from_serializable_state(cls, state: dict) -> "QueryEmbedder":
        obj = cls(
            backend=state["backend"],
            model_name=state["model_name"],
            svd_dim=state["svd_dim"],
            batch_size=state["batch_size"],
        )
        obj._tfidf = state["tfidf"]
        obj._svd = state["svd"]
        obj.struct_scaler = state["struct_scaler"]
        return obj
