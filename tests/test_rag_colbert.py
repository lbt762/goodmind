import sys
import threading
from collections import OrderedDict
from pathlib import Path
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.adapters import base
from src.rag_embeddings import ColBERTReranker


def test_maxsim_reuses_only_matching_passage_text():
    reranker = ColBERTReranker.__new__(ColBERTReranker)
    reranker._cache = OrderedDict()
    reranker._device = torch.device("cpu")
    reranker._lock = threading.Lock()
    embeddings = {
        "question": torch.eye(2),
        "matching passage": torch.eye(2),
        "partial passage": torch.tensor([[1.0, 0.0]]),
        "edited passage": -torch.eye(2),
    }
    reranker._encode = Mock(side_effect=lambda texts: [embeddings[text] for text in texts])

    passages = ["matching passage", "partial passage", "matching passage"]
    assert reranker.score("question", passages) == [1.0, 0.5, 1.0]
    assert reranker._encode.call_args_list[0].args == (["matching passage", "partial passage"],)
    reranker._encode.reset_mock()

    assert reranker.score("question", ["edited passage", "partial passage"]) == [0.0, 0.5]
    assert reranker._encode.call_args_list[0].args == (["edited passage"],)


def test_reranking_keeps_all_dense_scores_on_invalid_output():
    hits = [{"text": "first passage", "score": 0.75}, {"text": "second passage", "score": 0.5}]
    for scores in ([0.9], [0.9, float("nan")]):
        reranker = Mock()
        reranker.score.return_value = scores
        with patch.object(base, "_get_reranker", return_value=reranker):
            base.rerank_hits("question", hits)
        assert [hit["score"] for hit in hits] == [0.75, 0.5]


def test_reranking_passes_the_full_chunk_to_colbert():
    text = "中文段落" * 180
    hits = [{"text": text, "score": 0.75}, {"text": "another passage", "score": 0.5}]
    reranker = Mock()
    reranker.score.return_value = [0.2, 0.8]
    with patch.object(base, "_get_reranker", return_value=reranker):
        base.rerank_hits("问题", hits)
    reranker.score.assert_called_once_with("问题", [text, "another passage"])
    assert [hit["score"] for hit in hits] == [0.2, 0.8]
