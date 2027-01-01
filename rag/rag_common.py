"""rag_common.py: shared configuration and LlamaIndex building blocks for the RAG experiment.

Everything that must be identical between build_index.py and run_rag_eval.py lives here, so the
embeddings written by one are guaranteed to be the ones the other queries with.

Network: netguard is installed at import time (before llama_index / httpx are imported), so the
only reachable destination is the local Ollama on 127.0.0.1:11435.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))          # `python -I` does not add the script directory
sys.path.insert(0, str(HERE.parent))   # eval harness: scoring.py, bible_books.py, run_eval.py

import netguard  # noqa: E402

netguard.install()                      # MUST come before any llama_index import

from llama_index.core import Settings  # noqa: E402
from llama_index.core.bridge.pydantic import PrivateAttr  # noqa: E402
from llama_index.core.schema import MetadataMode, TextNode  # noqa: E402
from llama_index.embeddings.ollama import OllamaEmbedding  # noqa: E402
from llama_index.llms.ollama import Ollama  # noqa: E402

# ---------------------------------------------------------------------------------------
# Configuration (one place; written into every results meta file)
# ---------------------------------------------------------------------------------------
OLLAMA_URL = "http://127.0.0.1:11435"      # the project's own Ollama, never the default 11434
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen2.5vl:3b"                 # same model as the baseline in results/
TOP_K = 5
# nomic-embed-text was trained with task prefixes; LlamaIndex joins them with one space.
TEXT_INSTRUCTION = "search_document:"
QUERY_INSTRUCTION = "search_query:"
EMBED_BATCH = 32
# Explicit on purpose: with the default (-1) the wrapper asks the model for its context length
# (128000 here) and forces num_ctx=128000, which is a huge KV cache on a CPU.
LLM_CONTEXT_WINDOW = 4096
LLM_TIMEOUT_S = 900.0

CORPUS_JSONL = HERE / "corpus" / "kjv_verses.jsonl"
CORPUS_META = HERE / "corpus" / "kjv_verses.meta.json"
STORAGE = HERE / "storage"
EXPECTED_VERSES = 31102

assert OLLAMA_URL.startswith("http://127.0.0.1:"), "Ollama must be on loopback"


def _word_tokenizer(text: str) -> list[str]:
    """Settings.tokenizer replacement. The default is tiktoken, which downloads its BPE file
    from the internet on first use; netguard would block it. Word count is only used by
    LlamaIndex to budget the prompt, and we are far below the window, so this is enough."""
    return text.split()


# ---------------------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------------------
def load_verses() -> list[dict]:
    """Read kjv_verses.jsonl after checking it is the exact file build_corpus.py wrote."""
    if not CORPUS_JSONL.is_file() or not CORPUS_META.is_file():
        raise SystemExit("corpus missing: run `python -I build_corpus.py` first")
    meta = json.loads(CORPUS_META.read_text(encoding="utf-8"))
    raw = CORPUS_JSONL.read_bytes()
    if hashlib.sha256(raw).hexdigest() != meta["output_sha256"]:
        raise SystemExit("corpus sha256 differs from kjv_verses.meta.json: rebuild it")
    verses = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    if len(verses) != EXPECTED_VERSES:
        raise SystemExit(f"expected {EXPECTED_VERSES} verses, found {len(verses)}")
    return verses


def corpus_sha256() -> str:
    return json.loads(CORPUS_META.read_text(encoding="utf-8"))["output_sha256"]


def make_nodes(verses: list[dict]) -> list[TextNode]:
    """One TextNode per verse. `ref` is metadata that IS embedded (so a query naming
    'Haggai 4:10' can land near Haggai) and shown to the LLM; book/chapter/verse are not.
    Nodes carry NO embedding: the vectors live in numpy_store.NumpyVectorStore (a per-node
    list[float] of 768 values cost ~1.4 GB of Python floats for the whole corpus)."""
    nodes = []
    for v in verses:
        node = TextNode(
            id_=v["ref"],                                # unique and human-readable
            text=v["text"],
            metadata={"ref": v["ref"], "book": v["book"],
                      "chapter": v["chapter"], "verse": v["verse"]},
            excluded_embed_metadata_keys=["book", "chapter", "verse"],
            excluded_llm_metadata_keys=["book", "chapter", "verse"],
        )
        nodes.append(node)
    return nodes


def embed_text_of(node: TextNode) -> str:
    """Exactly what gets embedded for a node (before the search_document: prefix)."""
    return node.get_content(metadata_mode=MetadataMode.EMBED)


# ---------------------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------------------
def make_embed_model() -> OllamaEmbedding:
    return OllamaEmbedding(
        model_name=EMBED_MODEL, base_url=OLLAMA_URL, embed_batch_size=EMBED_BATCH,
        text_instruction=TEXT_INSTRUCTION, query_instruction=QUERY_INSTRUCTION,
        keep_alive="30m",
    )


class RecordingOllama(Ollama):
    """Ollama LLM that remembers done_reason / token counts of every chat call, because the
    LlamaIndex Response object does not expose them and 'truncated by the token cap' matters
    when reading the numbers (the baseline reports it)."""

    _calls: list = PrivateAttr(default_factory=list)

    def chat(self, messages, **kwargs):
        resp = super().chat(messages, **kwargs)
        raw = resp.raw if isinstance(resp.raw, dict) else {}
        rec = {k: raw.get(k) for k in ("done_reason", "eval_count", "prompt_eval_count")}
        # The exact prompt sent, so every answer can be audited against what the model saw.
        rec["messages"] = [{"role": str(getattr(m.role, "value", m.role)), "content": m.content}
                           for m in messages]
        self._calls.append(rec)
        return resp

    def pop_calls(self) -> list[dict]:
        calls, self._calls = self._calls, []
        return calls


def make_llm(num_predict: int) -> RecordingOllama:
    """Same decoding as the baseline harness: temperature 0, seed 0, capped length."""
    return RecordingOllama(
        model=LLM_MODEL, base_url=OLLAMA_URL, temperature=0.0,
        context_window=LLM_CONTEXT_WINDOW, request_timeout=LLM_TIMEOUT_S,
        additional_kwargs={"seed": 0, "num_predict": num_predict},
        keep_alive="30m",
    )


def configure_settings(embed_model, llm) -> None:
    """Set the globals explicitly so LlamaIndex never falls back to its OpenAI defaults."""
    Settings.embed_model = embed_model
    Settings.llm = llm
    Settings.tokenizer = _word_tokenizer
