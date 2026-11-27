"""Fast, network-free unit tests for the TF-IDF NLP search and classification pipeline."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import main as app_main
from src.classifier import build_classifier, evaluate_classifier
from src.config import PipelineConfig
from src.data_loader import DatasetBundle, filter_valid_documents, load_newsgroups_dataset, split_dataset
from src.preprocessor import TextPreprocessor
from src.search_engine import CosineSearchEngine, compute_cosine_similarity, make_snippet
from src.tfidf import NumpyTfidfVectorizer, verify_against_sklearn


class TestDataLoader(unittest.TestCase):
    """Tests for document filtering, mocked dataset loading, and stratified splitting."""

    def test_filter_valid_documents_drops_missing_and_short(self):
        raw_texts = [
            None,
            "",
            "   short  ",
            "This is a valid space shuttle orbit document with enough characters.",
            "Another valid baseball pitcher batting average document for testing.",
        ]
        raw_labels = [0, 0, 1, 1, 0]
        ids, texts, labels = filter_valid_documents(raw_texts, raw_labels, min_doc_chars=20)
        self.assertEqual(ids, [3, 4])
        self.assertEqual(len(texts), 2)
        self.assertEqual(labels.tolist(), [1, 0])

    @patch("src.data_loader.fetch_20newsgroups")
    def test_load_newsgroups_dataset_mocked(self, mock_fetch):
        mock_fetch.return_value = SimpleNamespace(
            data=[
                "NASA launched a new satellite into orbit around Mars.",
                "too short",
                "Baseball pitcher threw a fastball for a strikeout.",
            ],
            target=np.array([1, 1, 0]),
            target_names=["rec.sport.baseball", "sci.space"],
        )
        cfg = PipelineConfig(categories=("rec.sport.baseball", "sci.space"), min_doc_chars=20)
        bundle = load_newsgroups_dataset(cfg)
        self.assertEqual(len(bundle), 2)
        self.assertEqual(bundle.doc_ids, [0, 2])
        self.assertEqual(bundle.target_names, ["rec.sport.baseball", "sci.space"])
        mock_fetch.assert_called_once()

    def test_split_dataset_stratified_80_20(self):
        texts = [f"Document number {i} about topic {i % 2}" for i in range(20)]
        labels = np.array([i % 2 for i in range(20)], dtype=np.int64)
        bundle = DatasetBundle(
            doc_ids=list(range(20)),
            texts=texts,
            labels=labels,
            target_names=["class_a", "class_b"],
        )
        tr_ids, te_ids, tr_x, te_x, y_tr, y_te = split_dataset(bundle, test_size=0.2, random_state=42)
        self.assertEqual(len(tr_ids), 16)
        self.assertEqual(len(te_ids), 4)
        self.assertEqual(int((y_te == 0).sum()), 2)
        self.assertEqual(int((y_te == 1).sum()), 2)


class TestPreprocessor(unittest.TestCase):
    """Tests for text cleaning, regex tokenization, and stopword removal."""

    def setUp(self):
        self.prep = TextPreprocessor(min_token_len=2)

    def test_clean_text_removes_urls_emails_digits_and_punctuation(self):
        raw = "Check https://nasa.gov or test@nasa.gov! Orbit-2026 #1 rocket!!!"
        cleaned = self.prep.clean_text(raw)
        self.assertNotIn("https", cleaned)
        self.assertNotIn("test", cleaned)
        self.assertNotIn("2026", cleaned)
        self.assertIn("orbit", cleaned)
        self.assertIn("rocket", cleaned)

    def test_tokenize_removes_stopwords_and_single_chars(self):
        tokens = self.prep.tokenize("The NASA a b c shuttle is in orbit and flying!")
        self.assertEqual(tokens, ["nasa", "shuttle", "orbit", "flying"])

    def test_empty_and_non_string_inputs(self):
        self.assertEqual(self.prep.tokenize(""), [])
        self.assertEqual(self.prep.tokenize("   "), [])
        self.assertEqual(self.prep.clean_text(None), "")  # type: ignore[arg-type]


class TestNumpyTfidfVectorizer(unittest.TestCase):
    """Tests for NumPy TF-IDF math and exact parity with Scikit-learn."""

    def setUp(self):
        self.corpus = [
            ["nasa", "rocket", "orbit", "space", "rocket"],
            ["space", "shuttle", "launch", "nasa"],
            ["baseball", "pitcher", "home", "run", "game"],
            ["pitcher", "baseball", "bat", "ball", "strike"],
            ["graphics", "polygon", "render", "ray", "image"],
            ["image", "pixel", "render", "graphics", "shader"],
        ]

    def test_matches_sklearn_default_l2_smooth(self):
        vec = NumpyTfidfVectorizer(min_df=1, max_df=1.0, smooth_idf=True, sublinear_tf=False, norm="l2")
        res = verify_against_sklearn(self.corpus, vec, tolerance=1e-6)
        self.assertTrue(res["passed"])
        self.assertTrue(res["vocab_match"])
        self.assertLess(res["max_abs_diff"], 1e-12)

    def test_matches_sklearn_sublinear_and_no_smooth(self):
        vec = NumpyTfidfVectorizer(min_df=1, max_df=0.9, smooth_idf=False, sublinear_tf=True, norm="l2")
        res = verify_against_sklearn(self.corpus, vec, tolerance=1e-6)
        self.assertTrue(res["passed"])
        self.assertLess(res["max_abs_diff"], 1e-12)

    def test_matches_sklearn_with_max_features_and_min_df(self):
        vec = NumpyTfidfVectorizer(min_df=2, max_df=0.85, max_features=4, smooth_idf=True, norm="l2")
        res = verify_against_sklearn(self.corpus, vec, tolerance=1e-6)
        self.assertTrue(res["passed"])
        self.assertEqual(res["matrix_shape"], [6, 4])

    def test_duplicate_token_in_single_doc_does_not_inflate_df(self):
        docs = [["rocket", "rocket", "rocket"], ["baseball", "bat"]]
        vec = NumpyTfidfVectorizer(smooth_idf=False, norm=None).fit(docs)
        expected_idf = np.log(2.0 / 1.0) + 1.0
        self.assertAlmostEqual(vec.idf_[vec.vocabulary_["rocket"]], expected_idf, places=10)

    def test_oov_query_produces_zero_vector_without_nan(self):
        vec = NumpyTfidfVectorizer().fit(self.corpus)
        mat = vec.transform([["completely", "unknown", "tokens"]])
        self.assertFalse(np.isnan(mat).any())
        self.assertEqual(float(np.sum(mat)), 0.0)

    def test_error_conditions(self):
        with self.assertRaises(ValueError):
            NumpyTfidfVectorizer(norm="l1")
        with self.assertRaises(ValueError):
            NumpyTfidfVectorizer().fit([])
        with self.assertRaises(RuntimeError):
            NumpyTfidfVectorizer().transform([["nasa"]])


class TestCosineSearchEngine(unittest.TestCase):
    """Tests for NumPy cosine similarity, tie-breaking, and search edge cases."""

    def setUp(self):
        self.docs = [
            "NASA rocket orbit launch into deep space.",
            "Baseball pitcher throws fastball for home run.",
            "NASA rocket orbit launch into deep space.",
            "3D graphics ray tracing polygon rendering.",
        ]
        self.doc_ids = [10, 20, 5, 30]
        self.prep = TextPreprocessor(min_token_len=2)
        tokens = self.prep.preprocess_corpus(self.docs)
        self.vec = NumpyTfidfVectorizer().fit(tokens)
        self.mat = self.vec.transform(tokens)
        self.engine = CosineSearchEngine(self.prep, self.vec, self.mat, self.doc_ids, self.docs)

    def test_search_ranks_relevant_docs_first_and_breaks_ties_by_doc_id(self):
        results = self.engine.search("NASA rocket space", top_k=3)
        self.assertEqual(len(results), 3)
        # Docs 5 and 10 are identical, so doc_id=5 must come before doc_id=10
        self.assertEqual(results[0][1], 5)
        self.assertEqual(results[1][1], 10)
        self.assertAlmostEqual(results[0][0], results[1][0], places=6)

    def test_zero_and_edge_queries(self):
        self.assertEqual(self.engine.search("", top_k=5), [])
        self.assertEqual(self.engine.search("   ", top_k=5), [])
        self.assertEqual(self.engine.search("the and is", top_k=5), [])
        self.assertEqual(self.engine.search("NASA", top_k=0), [])
        # top_k larger than corpus size clamps safely
        self.assertEqual(len(self.engine.search("NASA", top_k=100)), 4)

    def test_compute_cosine_similarity_zero_vector_safe(self):
        mat = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.float64)
        scores = compute_cosine_similarity(mat, np.array([0.0, 0.0]))
        self.assertEqual(scores.tolist(), [0.0, 0.0])

    def test_make_snippet_truncation(self):
        long_text = "word " * 50
        snip = make_snippet(long_text, max_chars=30)
        self.assertLessEqual(len(snip), 30)
        self.assertTrue(snip.endswith("..."))


class TestClassifierAndCLI(unittest.TestCase):
    """Tests for baseline classifiers and CLI argument parsing."""

    def test_evaluate_classifier_lr_and_svm(self):
        rng = np.random.default_rng(42)
        X_train = np.vstack([
            rng.normal(loc=2.0, scale=0.3, size=(20, 6)),
            rng.normal(loc=-2.0, scale=0.3, size=(20, 6)),
        ])
        y_train = np.array([0] * 20 + [1] * 20)
        X_test = np.vstack([
            rng.normal(loc=2.0, scale=0.3, size=(6, 6)),
            rng.normal(loc=-2.0, scale=0.3, size=(6, 6)),
        ])
        y_test = np.array([0] * 6 + [1] * 6)
        doc_ids = list(range(12))
        texts = [f"Sample test doc {i}" for i in range(12)]

        for model_type in ("logistic_regression", "linear_svm"):
            res = evaluate_classifier(
                X_train, y_train, X_test, y_test, doc_ids, texts, ["neg", "pos"], model_type=model_type
            )
            self.assertGreaterEqual(res.accuracy, 0.9)
            self.assertEqual(len(res.confusion_matrix), 2)

        with self.assertRaises(ValueError):
            build_classifier("random_forest")

    def test_cli_parse_args_and_mocked_query(self):
        args = app_main.parse_args(["--query", "nasa orbit", "--topk", "3"])
        self.assertEqual(args.query, "nasa orbit")
        self.assertEqual(args.topk, 3)

        with patch("main.search", return_value=[(0.9123, 7, "NASA orbit snippet")]):
            exit_code = app_main.main(["--query", "nasa orbit", "--topk", "1"])
            self.assertEqual(exit_code, 0)


if __name__ == "__main__":
    unittest.main()
