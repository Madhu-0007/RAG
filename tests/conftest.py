"""Integration test markers. Run `pytest -m "not integration"` for the fast unit run."""
import pytest

INTEGRATION = {
    "test_embeddings.py::test_embeddings_init",
    "test_embeddings.py::test_embeddings_normalize_and_dimensions",
    "test_indexing.py::test_embeddings_batch_size_bounded",
    "test_indexing.py::test_vector_store_connection",
    "test_indexing.py::test_vector_store_metadata_filtering",
    "test_indexing.py::test_vector_store_similarity_search",
    "test_ingestion.py::test_formula_detection",
    "test_ingestion.py::test_page_citation_no",
    "test_pipeline.py::test_11_pipeline_forwards_order_by_and_max_parents",
    "test_retrieval.py::test_dense_retriever_basic",
    "test_retrieval.py::test_dense_retriever_candidate_ranking",
    "test_retrieval.py::test_dense_retriever_metadata_filtering",
    "test_retrieval.py::test_reranker_sliding_windows_cover_late_tail_and_respect_max_tokens",
    "test_retrieval.py::test_reranker_table_gating_protects_pure_figures"
}


def pytest_collection_modifyitems(items):
    for item in items:
        if f"{item.fspath.basename}::{item.name}" in INTEGRATION:
            item.add_marker(pytest.mark.integration)
