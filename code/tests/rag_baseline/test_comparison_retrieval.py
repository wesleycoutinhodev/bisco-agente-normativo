"""Per-norm retrieval keeps both documentary sides and the routed scope."""

from collections import Counter

import pytest

from rag_baseline.agentic import AgenticRagService, classify_temporal_intent
from rag_baseline.config import BaselineSettings
from rag_baseline.corpus import load_corpus
from rag_baseline.retrieval_service import RetrievalExecution, StrategyRagService
from rag_baseline.router import NormativeRouter
from rag_baseline.service import RagService
from rag_baseline.vector_store import ChromaVectorStore
from rag_baseline.versioning import REGISTRY_PATH, NormativeRegistry, VersionFilter
from tests.rag_baseline.test_retrieval_strategies import Provider

QUESTION = "Na pós-graduação, o que mudou em relação à Resolução 658/2024?"
OLD, NEW = "ufpi-658-2024", "ufpi-956-2025"


@pytest.fixture
def runtime(tmp_path):
    registry = NormativeRegistry.load()
    store = ChromaVectorStore(tmp_path / "index", "comparison_retrieval")
    chunks = []
    root = REGISTRY_PATH.parent.parent / "evaluation/corpora"
    for prefix, filename in [
        (OLD, "658_2024_temporal_v1.json"),
        (NEW, "pos_graduacao_setor_v2.json"),
        ("ufpi-177-2012", "graduacao_setor_v2.json"),
    ]:
        chunks.extend(load_corpus(root / filename, id_prefix=prefix)[:12])
    store.upsert(chunks, [[1.0, i / 100] for i in range(len(chunks))])
    provider = Provider()
    service = RagService(openrouter=provider, vector_store=store, top_k=2,
                         embedding_model="controlled", llm_model="controlled")
    execution = RetrievalExecution()
    vf = VersionFilter(registry)
    yield StrategyRagService(service, vf, execution), vf, execution, provider
    # Each persistent index holds file handles until its system is stopped.
    store.client._system.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("k", [5, 10])
async def test_graph_recovers_k_per_norm_and_temporal_roles(runtime, monkeypatch, k):
    service, vf, execution, provider = runtime
    monkeypatch.setenv("COMPARISON_PER_NORM_TOP_K", str(k))
    captured = {}
    original = service._service.generate

    async def generate(question, chunks, **kwargs):
        captured["chunks"] = chunks
        captured["grounding"] = kwargs["temporal_grounding"]
        return await original(question, chunks, **kwargs)

    monkeypatch.setattr(service._service, "generate", generate)
    result = await AgenticRagService(service, NormativeRouter(provider), vf).query(QUESTION)
    assert result.references, "comparison must recover evidence from both norms"
    chunks = captured["chunks"]
    assert Counter(vf.registry.record_for(c).norm_id for c in chunks) == {OLD: k, NEW: k}
    assert [c.rank for c in chunks] == list(range(1, 2 * k + 1))
    assert len({c.id for c in chunks}) == 2 * k
    assert [vf.registry.record_for(c).norm_id for c in chunks] == [OLD] * k + [NEW] * k
    assert {(s.source_norm, s.temporal_role) for s in captured["grounding"].evidence_states} == {
        (OLD, "historical"), (NEW, "posterior")}
    assert provider.embeddings == [QUESTION]
    audit = execution.audit
    assert audit["reason_code"] == "comparison_per_norm"
    assert [r["norm_id"] for r in audit["per_norm"]] == [OLD, NEW]
    for row in audit["per_norm"]:
        assert row["candidate_count"] == 12
        assert row["returned_count"] == k
        assert row["filter_applied"]["sector"] == "pos_graduacao"


@pytest.mark.asyncio
async def test_reuses_embedding_and_does_not_exclude_named_norms(runtime):
    service, vf, execution, provider = runtime
    assert callable(getattr(service, "retrieve_comparison", None)), "comparison retrieval missing"
    old_source = next(n.sources[0] for n in vf.registry.norms if n.norm_id == OLD)
    chunks = await service.retrieve_comparison(
        QUESTION, temporal_intent=classify_temporal_intent(QUESTION, registry=vf.registry),
        sector="pos_graduacao", excluded_sources=[old_source], query_embedding=[1.0, 0.0])
    assert {vf.registry.record_for(c).norm_id for c in chunks} == {OLD, NEW}
    assert provider.embeddings == []
    assert all(old_source not in r["filter_applied"]["excluded_sources"]
               for r in execution.audit["per_norm"])


@pytest.mark.asyncio
async def test_missing_norm_still_fails_closed(runtime):
    service, vf, execution, provider = runtime
    collection = service.vector_store.collection
    # These corpora identify norms through ids/source rather than norm_id metadata.
    remaining = collection.get(include=["metadatas"])
    ids = [i for i, m in zip(remaining["ids"], remaining["metadatas"], strict=True)
           if i.startswith(NEW)]
    if ids:
        collection.delete(ids=ids)
    result = await AgenticRagService(service, NormativeRouter(provider), vf).query(QUESTION)
    assert result.version_filter["insufficient_reason"] == "comparison_evidence_missing"
    assert result.references == []


@pytest.mark.asyncio
async def test_noncomparison_keeps_existing_strategy(runtime):
    service, _, execution, _ = runtime
    chunks = await service.retrieve("Na Resolução 956/2025, onde fala sobre cancelamento?",
                                    sector="pos_graduacao", query_embedding=[1.0, 0.0])
    assert chunks
    assert execution.audit["strategy"] == "vector_filtered"
    assert "per_norm" not in execution.audit


def test_per_norm_limit_rejects_zero():
    with pytest.raises(ValueError):
        BaselineSettings(_env_file=None, COMPARISON_PER_NORM_TOP_K=0)


@pytest.mark.asyncio
async def test_comparison_without_per_norm_capability_uses_single_query(monkeypatch):
    from tests.rag_baseline.test_temporal_grounding import chunk

    originals = [chunk("658-2024", "43"), chunk("956-2025", "53", 2)]

    class QueryOnlyStore:
        def __init__(self):
            self.calls = []

        def count(self):
            return len(originals)

        def query(self, embedding, **kwargs):
            self.calls.append((embedding, kwargs))
            return originals

    store, provider = QueryOnlyStore(), Provider()
    service = RagService(openrouter=provider, vector_store=store, top_k=5,
                         embedding_model="controlled", llm_model="controlled")
    vf = VersionFilter(NormativeRegistry.load())
    captured = {}
    original_generate = service.generate

    async def generate(question, chunks, **kwargs):
        captured["chunks"] = chunks
        captured["grounding"] = kwargs["temporal_grounding"]
        return await original_generate(question, chunks, **kwargs)

    monkeypatch.setattr(service, "generate", generate)
    result = await AgenticRagService(service, NormativeRouter(provider), vf).query(
        QUESTION, scope="pos_graduacao")

    assert len(store.calls) == 1
    assert store.calls[0] == ([1.0, 0.0], {"top_k": 5, "sector": "pos_graduacao"})
    assert provider.embeddings == [QUESTION]
    assert [c.id for c in captured["chunks"]] == [c.id for c in originals]
    assert {(s.source_norm, s.temporal_role) for s in captured["grounding"].evidence_states} == {
        (OLD, "historical"), (NEW, "posterior")}
    assert len(result.references) == 2
