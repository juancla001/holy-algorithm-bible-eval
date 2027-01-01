"""numpy_store.py: a read-only, in-memory LlamaIndex vector store backed by ONE numpy matrix.

Why this exists
---------------
LlamaIndex's SimpleVectorStore keeps every embedding as a Python list[float]. For this corpus
(31,102 verses x 768 dims) that is ~24 million float objects. Measured on this machine: the
harness process peaks at ~1.46 GB just building the index, and together with the 3.3 GB LLM
runner it left ~0.5 GB free (18 GB RAM, browser open), below the guard I set at 700 MB.
It also re-converts the whole list with np.array(...) and loops over 31,102 rows in Python on
EVERY query (indices/query/embedding_utils.get_top_k_embeddings).

Contract: what this class does, and what it refuses
---------------------------------------------------
- Scoring is the same as SimpleVectorStore's default: cosine = dot(a, b) / (|a| * |b|), in
  float64, over the same float32 values the index holds.
- Only the DEFAULT query mode is implemented. Metadata filters and node_ids / doc_ids
  restrictions raise NotImplementedError instead of being silently ignored.
- Read-only: add() and delete() raise. It is built once by from_arrays().
- Ties in score are broken by corpus order (lowest index first). SimpleVectorStore does not
  promise that order, so exact ties are NOT covered by the equivalence claim; the check against
  the stored retrieval run (check_retrieval_equiv.py) is what shows they do not occur in practice.
- Vectors are numeric data in a .npy file read with allow_pickle=False by run_rag_eval.py;
  nothing here deserializes anything.

Run `python -I numpy_store.py` for the offline self-test (no Ollama, no network).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))          # `python -I` does not add the script directory

import numpy as np  # noqa: E402

import rag_common as rc  # noqa: E402  (installs netguard BEFORE llama_index is imported)

from llama_index.core.bridge.pydantic import PrivateAttr  # noqa: E402
from llama_index.core.schema import BaseNode, TextNode  # noqa: E402
from llama_index.core.vector_stores.types import (  # noqa: E402
    BasePydanticVectorStore,
    VectorStoreQuery,
    VectorStoreQueryMode,
    VectorStoreQueryResult,
)


class NumpyVectorStore(BasePydanticVectorStore):
    """Read-only brute-force cosine search over a float64 numpy matrix (see module docstring)."""

    stores_text: bool = True            # query() returns the nodes themselves, no docstore needed
    is_embedding_query: bool = True

    _nodes: list = PrivateAttr(default_factory=list)
    _matrix: Any = PrivateAttr(default=None)    # float64, shape (n, dim)
    _norms: Any = PrivateAttr(default=None)     # float64, shape (n,)

    @classmethod
    def class_name(cls) -> str:
        return "NumpyVectorStore"

    @classmethod
    def from_arrays(cls, nodes: Sequence[BaseNode], vectors: np.ndarray) -> "NumpyVectorStore":
        """Build the store. Row i of `vectors` is the embedding of nodes[i]."""
        vectors = np.asarray(vectors)
        if vectors.ndim != 2 or vectors.shape[0] != len(nodes):
            raise ValueError(f"vectors shape {vectors.shape} does not match {len(nodes)} nodes")
        if not np.issubdtype(vectors.dtype, np.floating):
            raise ValueError(f"vectors dtype {vectors.dtype} is not floating point")
        if not np.isfinite(vectors).all():
            raise ValueError("vectors contain NaN or inf")
        ids = [n.node_id for n in nodes]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate node ids")
        matrix = vectors.astype(np.float64)          # a copy: the caller's float32 array can go
        norms = np.linalg.norm(matrix, axis=1)
        if (norms == 0.0).any():
            raise ValueError("a zero vector has no cosine similarity")
        store = cls()
        store._nodes = list(nodes)
        store._matrix = matrix
        store._norms = norms
        return store

    @property
    def client(self) -> Any:
        return None

    def add(self, nodes: Sequence[BaseNode], **add_kwargs: Any) -> list[str]:
        raise NotImplementedError("NumpyVectorStore is read-only: build it with from_arrays()")

    def delete(self, ref_doc_id: str, **delete_kwargs: Any) -> None:
        raise NotImplementedError("NumpyVectorStore is read-only")

    def query(self, query: VectorStoreQuery, **kwargs: Any) -> VectorStoreQueryResult:
        if self._matrix is None:
            raise RuntimeError("store is empty: build it with from_arrays()")
        if query.mode != VectorStoreQueryMode.DEFAULT:
            raise NotImplementedError(f"query mode {query.mode!r} is not implemented")
        if query.filters is not None or query.node_ids is not None or query.doc_ids is not None:
            raise NotImplementedError("filters / node_ids / doc_ids are not implemented")
        if query.query_embedding is None:
            raise ValueError("query has no embedding")
        q = np.asarray(query.query_embedding, dtype=np.float64)
        if q.shape != (self._matrix.shape[1],):
            raise ValueError(f"query dimension {q.shape} != index dimension {self._matrix.shape[1]}")
        if not np.isfinite(q).all():
            raise ValueError("query embedding contains NaN or inf")
        q_norm = float(np.linalg.norm(q))
        if q_norm == 0.0:
            raise ValueError("query embedding is the zero vector")

        sims = (self._matrix @ q) / (self._norms * q_norm)
        k = min(max(int(query.similarity_top_k), 0), sims.shape[0])
        # Highest score first; equal scores -> lowest corpus index first (deterministic).
        order = np.lexsort((np.arange(sims.shape[0]), -sims))[:k]
        return VectorStoreQueryResult(
            nodes=[self._nodes[i] for i in order],
            similarities=[float(sims[i]) for i in order],
            ids=[self._nodes[i].node_id for i in order],
        )


# ---------------------------------------------------------------------------------------
# Self-test (offline). Compares against LlamaIndex's OWN brute-force routine, goes through the
# real retriever, and proves the comparison can fail (mutation checks).
# ---------------------------------------------------------------------------------------
def selftest() -> None:
    from llama_index.core import MockEmbedding, QueryBundle, VectorStoreIndex
    from llama_index.core.indices.query.embedding_utils import get_top_k_embeddings
    from llama_index.core.llms import MockLLM
    from llama_index.core.retrievers import VectorIndexRetriever

    n, d, k, n_queries = 3000, 64, 5, 50
    rc.configure_settings(MockEmbedding(embed_dim=d), MockLLM())
    rng = np.random.default_rng(0)
    # Rows with very different norms, so cosine and plain dot product rank differently.
    vecs = (rng.standard_normal((n, d)) * rng.uniform(0.2, 5.0, (n, 1))).astype(np.float32)
    nodes = [TextNode(id_=f"n{i}", text=f"text {i}") for i in range(n)]
    ids = [x.node_id for x in nodes]
    store = NumpyVectorStore.from_arrays(nodes, vecs)
    as_lists = vecs.astype(np.float64).tolist()    # the very values SimpleVectorStore would hold
    queries = [rng.standard_normal(d) for _ in range(n_queries)]

    def reference(q):
        return get_top_k_embeddings(q.tolist(), as_lists, similarity_top_k=k, embedding_ids=ids)

    # 1) store.query == LlamaIndex's brute force: same ids in the same order, scores ~equal.
    worst = 0.0
    for q in queries:
        res = store.query(VectorStoreQuery(query_embedding=q.tolist(), similarity_top_k=k))
        ref_sims, ref_ids = reference(q)
        assert res.ids == ref_ids, f"ranking differs: {res.ids} vs {ref_ids}"
        worst = max(worst, max(abs(a - b) for a, b in zip(res.similarities, ref_sims)))
    assert worst < 1e-12, f"scores differ by {worst}"
    print(f"1) {n_queries} queries: same top-{k} ids in the same order as LlamaIndex "
          f"get_top_k_embeddings; max |score diff| = {worst:.1e}")

    # 2) Through the REAL retriever class (VectorStoreIndex.from_vector_store + VectorIndexRetriever).
    # NOT index.as_retriever(): it injects node_ids=list(index_struct.nodes_dict.values()), which is
    # [] for an index built with from_vector_store (nothing registered there), and this store
    # refuses any node_ids restriction rather than ignore it. Found by this very test.
    index = VectorStoreIndex.from_vector_store(store, embed_model=MockEmbedding(embed_dim=d))
    retriever = VectorIndexRetriever(index, similarity_top_k=k)
    for q in queries[:10]:
        got = retriever.retrieve(QueryBundle(query_str="q", embedding=q.tolist()))
        ref_sims, ref_ids = reference(q)
        assert [g.node.node_id for g in got] == ref_ids
        assert all(abs(g.score - s) < 1e-12 for g, s in zip(got, ref_sims))
        assert all(g.node.get_content() == f"text {g.node.node_id[1:]}" for g in got)
    print("2) real VectorIndexRetriever: same ids, same scores, node text intact")

    # 3) The check can fail: break the scorer (cosine -> plain dot) and it must be caught.
    broken = NumpyVectorStore.from_arrays(nodes, vecs)
    broken._norms = np.ones(n)
    caught = sum(
        broken.query(VectorStoreQuery(query_embedding=q.tolist(), similarity_top_k=k)).ids
        != reference(q)[1] for q in queries)
    assert caught > 0, "mutation not detected: the equivalence check cannot fail"
    print(f"3) mutation (dot instead of cosine) detected on {caught}/{n_queries} queries")

    # 4) Edge cases and refusals.
    def raises(exc, fn):
        try:
            fn()
        except exc:
            return True
        raise AssertionError(f"expected {exc.__name__}")

    q0 = queries[0].tolist()
    assert len(store.query(VectorStoreQuery(query_embedding=q0, similarity_top_k=n + 10)).ids) == n
    assert store.query(VectorStoreQuery(query_embedding=q0, similarity_top_k=0)).ids == []
    raises(NotImplementedError, lambda: store.add(nodes[:1]))
    raises(NotImplementedError, lambda: store.delete("x"))
    raises(NotImplementedError, lambda: store.query(
        VectorStoreQuery(query_embedding=q0, similarity_top_k=k, node_ids=["n1"])))
    raises(NotImplementedError, lambda: store.query(
        VectorStoreQuery(query_embedding=q0, similarity_top_k=k, mode=VectorStoreQueryMode.SVM)))
    raises(ValueError, lambda: store.query(
        VectorStoreQuery(query_embedding=q0[:-1], similarity_top_k=k)))
    raises(ValueError, lambda: store.query(
        VectorStoreQuery(query_embedding=[float("nan")] * d, similarity_top_k=k)))
    raises(ValueError, lambda: store.query(VectorStoreQuery(query_embedding=[0.0] * d)))
    raises(ValueError, lambda: store.query(VectorStoreQuery(query_embedding=None)))
    raises(ValueError, lambda: NumpyVectorStore.from_arrays(nodes[:-1], vecs))
    bad = vecs.copy(); bad[3, 3] = np.nan
    raises(ValueError, lambda: NumpyVectorStore.from_arrays(nodes, bad))
    bad = vecs.copy(); bad[5] = 0.0
    raises(ValueError, lambda: NumpyVectorStore.from_arrays(nodes, bad))
    dup = [TextNode(id_="same", text="a"), TextNode(id_="same", text="b")]
    raises(ValueError, lambda: NumpyVectorStore.from_arrays(dup, vecs[:2]))
    print("4) edge cases: top_k > n, top_k = 0; refuses add/delete/filters/other modes/bad input")
    print("numpy_store selftest: OK")


if __name__ == "__main__":
    selftest()
