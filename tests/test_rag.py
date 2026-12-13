from rag_webapp.doc_loaders import LoadedDoc
from rag_webapp.index_store import IndexStore
from rag_webapp.rag import ingest, retrieve


def _docs(*texts):
    return [LoadedDoc(source_path=f"/docs/{i}.txt", page=None, text=t) for i, t in enumerate(texts)]


def test_reingest_does_not_duplicate(tmp_path):
    store = IndexStore(str(tmp_path))
    for _ in range(3):
        res = ingest(store, "fake", _docs("alpha beta", "gamma delta"), chunk_size=100, chunk_overlap=10)
        assert res.chunks_added == 2
    index, metas = store.load()
    assert index.ntotal == 2 and len(metas) == 2


def test_removed_documents_drop_out(tmp_path):
    store = IndexStore(str(tmp_path))
    ingest(store, "fake", _docs("alpha", "beta"), chunk_size=100, chunk_overlap=10)
    ingest(store, "fake", _docs("alpha"), chunk_size=100, chunk_overlap=10)
    _, metas = store.load()
    assert [m.source_path for m in metas] == ["/docs/0.txt"]


def test_retrieve_returns_unique_hits(tmp_path):
    store = IndexStore(str(tmp_path))
    ingest(store, "fake", _docs("aaaa", "bbbb", "cccc"), chunk_size=100, chunk_overlap=10)
    ingest(store, "fake", _docs("aaaa", "bbbb", "cccc"), chunk_size=100, chunk_overlap=10)
    hits = retrieve(store, "fake", "aaaa", top_k=3)
    assert len({h.meta.id for h in hits}) == len(hits) == 3


def test_empty_source_keeps_existing_index(tmp_path):
    store = IndexStore(str(tmp_path))
    ingest(store, "fake", _docs("alpha"), chunk_size=100, chunk_overlap=10)
    ingest(store, "fake", [], chunk_size=100, chunk_overlap=10)
    assert store.load()[0].ntotal == 1


def test_loader_skips_unreadable_text_and_broken_files(tmp_path):
    from rag_webapp.doc_loaders import load_path

    (tmp_path / "good.txt").write_text("real words here")
    # What pypdf returns for a PDF font with no Unicode mapping.
    (tmp_path / "garbage.txt").write_text("\x01\x01\x01 \x01\x01\n\x01")
    (tmp_path / "mixed.md").write_text("ok\x01 text")
    (tmp_path / "corrupt.pdf").write_bytes(b"not a pdf")

    docs = load_path(str(tmp_path))
    assert sorted(d.text for d in docs) == ["ok text", "real words here"]


def test_failure_classification():
    from rag_webapp.model_progress import classify_failure

    assert classify_failure("torch.OutOfMemoryError: CUDA") == "insufficient_vram"
    assert classify_failure("401 Client Error: Unauthorized for url") == "auth_required"
    assert classify_failure("model.safetensors: 40%| 1.401G/3.5G [00:10<00:20]") is None
