import unittest

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import CrossEncoder, RerankingRetriever, with_title


def doc(name):
    return Document(id=name, page_content=name, metadata={"file_name": "guide.md", "h1": "Setup"})


A, B, C, D = map(doc, "abcd")


class FakeEncoder(CrossEncoder):
    def __init__(self, scores):
        self.scores, self.seen = scores, []

    def score(self, question, texts):
        self.seen = texts
        return [self.scores[text[-1]] for text in texts]


class FakeHybrid(HybridRetriever):
    def search(self, query):
        return [A, B, C, D], [B, A, C]


class RerankerTest(unittest.TestCase):
    def rank(self, scores, k=4, candidates=4):
        self.encoder = FakeEncoder(scores)
        base = FakeHybrid.model_construct()
        retriever = RerankingRetriever.model_construct(base=base, cross_encoder=self.encoder, k=k, candidates=candidates)
        return [d.id for d in retriever._get_relevant_documents("q", run_manager=None)]

    def test_both_rankings_count(self):
        # By meaning: b a c. By the encoder: c b a d. b is near the top in both, so it wins.
        self.assertEqual(self.rank({"a": 2, "b": 3, "c": 4, "d": 1})[0], "b")

    def test_keyword_only_result_is_kept(self):
        self.assertIn("d", self.rank({"a": 1, "b": 1, "c": 1, "d": 9}))

    def test_limits(self):
        self.assertEqual(len(self.rank({"a": 1, "b": 2}, k=2, candidates=2)), 2)
        self.assertEqual(len(self.encoder.seen), 2)

    def test_encoder_sees_the_title(self):
        self.assertEqual(with_title(A), "guide > Setup\na")

    def test_plain_vector_search_still_works(self):
        class Plain(BaseRetriever):
            def _get_relevant_documents(self, query, *, run_manager):
                return [A, B]

        retriever = RerankingRetriever.model_construct(base=Plain(), cross_encoder=FakeEncoder({"a": 1, "b": 2}), k=1, candidates=2)
        self.assertEqual(len(retriever._get_relevant_documents("q", run_manager=None)), 1)


if __name__ == "__main__":
    unittest.main()
