import unittest
from unittest.mock import patch
import numpy as np

import app as sentiment_app


class TestModelArtifacts(unittest.TestCase):
    """Tests for the pre-trained TF-IDF vectorizer and LogisticRegression model."""

    def test_model_and_vectorizer_loaded(self):
        self.assertIsNotNone(sentiment_app.model)
        self.assertIsNotNone(sentiment_app.tfidf)
        self.assertTrue(hasattr(sentiment_app.model, "predict"))
        self.assertTrue(hasattr(sentiment_app.tfidf, "transform"))

    def test_vectorizer_output_shape(self):
        vec = sentiment_app.tfidf.transform(["great movie", "bad movie"])
        self.assertEqual(vec.shape[0], 2)
        self.assertEqual(vec.shape[1], len(sentiment_app.tfidf.vocabulary_))

    def test_real_model_positive_prediction(self):
        vec = sentiment_app.tfidf.transform(["great best perfect love well"])
        pred = sentiment_app.model.predict(vec)
        self.assertEqual(pred[0], 1)

    def test_real_model_negative_prediction(self):
        vec = sentiment_app.tfidf.transform(["worst bad poor disappoint"])
        pred = sentiment_app.model.predict(vec)
        self.assertEqual(pred[0], 0)

    def test_edge_case_inputs_do_not_crash_model(self):
        edge_cases = [
            "",
            "   ",
            "1234567890",
            "!@#$%^&*()_+-=[]{}|;:',.<>?/",
            "zzzzunknownwordxyz123",
            "😊🚀🔥",
            "great " * 2000,
        ]
        for text in edge_cases:
            with self.subTest(text=text[:30]):
                vec = sentiment_app.tfidf.transform([text])
                pred = sentiment_app.model.predict(vec)
                self.assertIn(int(pred[0]), (0, 1))


class TestIndexGetRoute(unittest.TestCase):
    """Tests for GET / rendering and initial page state."""

    def setUp(self):
        sentiment_app.app.config["TESTING"] = True
        self.client = sentiment_app.app.test_client()

    def test_get_index_returns_200_html(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("text/html", response.content_type)

    def test_get_index_renders_generic_ui(self):
        html = self.client.get("/").get_data(as_text=True)
        self.assertIn("<title>Sentiment Analysis</title>", html)
        self.assertIn("<h1>Sentiment Analysis</h1>", html)
        self.assertIn('id="analysisForm"', html)
        self.assertIn('name="review"', html)
        self.assertIn("Analyze Sentiment", html)
        self.assertIn("Clear", html)

    def test_get_index_excludes_removed_branding(self):
        html = self.client.get("/").get_data(as_text=True)
        for removed in ("Bellevue University", "Week 5", "5.2 Exercise", "Author:"):
            self.assertNotIn(removed, html)

    def test_get_index_has_no_initial_result_and_empty_textarea(self):
        html = self.client.get("/").get_data(as_text=True)
        self.assertNotIn('id="result"', html)
        self.assertIn('required></textarea>', html)


class TestIndexPostRouteMocked(unittest.TestCase):
    """Unit tests for POST / with mocked model and vectorizer."""

    def setUp(self):
        sentiment_app.app.config["TESTING"] = True
        self.client = sentiment_app.app.test_client()

    @patch.object(sentiment_app, "model")
    @patch.object(sentiment_app, "tfidf")
    def test_post_positive_prediction(self, mock_tfidf, mock_model):
        mock_tfidf.transform.return_value = [[1.0]]
        mock_model.predict.return_value = np.array([1])

        review_text = "This product exceeded all my expectations."
        response = self.client.post("/", data={"review": review_text})
        html = response.get_data(as_text=True)

        self.assertEqual(response.status_code, 200)
        mock_tfidf.transform.assert_called_once_with([review_text])
        mock_model.predict.assert_called_once_with([[1.0]])
        self.assertIn('class="result positive"', html)
        self.assertIn("😊 Positive", html)
        self.assertIn(review_text, html)

    @patch.object(sentiment_app, "model")
    @patch.object(sentiment_app, "tfidf")
    def test_post_negative_prediction(self, mock_tfidf, mock_model):
        mock_tfidf.transform.return_value = [[0.0]]
        mock_model.predict.return_value = np.array([0])

        review_text = "Completely broken and disappointing."
        response = self.client.post("/", data={"review": review_text})
        html = response.get_data(as_text=True)

        self.assertEqual(response.status_code, 200)
        mock_tfidf.transform.assert_called_once_with([review_text])
        mock_model.predict.assert_called_once_with([[0.0]])
        self.assertIn('class="result negative"', html)
        self.assertIn("😞 Negative", html)
        self.assertIn(review_text, html)

    @patch.object(sentiment_app, "model")
    @patch.object(sentiment_app, "tfidf")
    def test_post_non_one_prediction_defaults_to_negative(self, mock_tfidf, mock_model):
        mock_tfidf.transform.return_value = [[0.5]]
        mock_model.predict.return_value = np.array([-1])

        response = self.client.post("/", data={"review": "neutral input"})
        html = response.get_data(as_text=True)

        self.assertEqual(response.status_code, 200)
        self.assertIn('class="result negative"', html)
        self.assertIn("😞 Negative", html)


class TestIndexPostIntegrationAndEdgeCases(unittest.TestCase):
    """Integration and edge-case tests for POST / using the real model."""

    def setUp(self):
        sentiment_app.app.config["TESTING"] = True
        self.client = sentiment_app.app.test_client()

    def test_post_real_positive_review(self):
        review = "great best perfect love"
        response = self.client.post("/", data={"review": review})
        html = response.get_data(as_text=True)

        self.assertEqual(response.status_code, 200)
        self.assertIn('class="result positive"', html)
        self.assertIn("😊 Positive", html)
        self.assertIn(review, html)

    def test_post_real_negative_review(self):
        review = "worst bad poor"
        response = self.client.post("/", data={"review": review})
        html = response.get_data(as_text=True)

        self.assertEqual(response.status_code, 200)
        self.assertIn('class="result negative"', html)
        self.assertIn("😞 Negative", html)
        self.assertIn(review, html)

    def test_post_empty_and_whitespace_review(self):
        for payload in ("", "   \n\t  "):
            with self.subTest(payload=repr(payload)):
                response = self.client.post("/", data={"review": payload})
                html = response.get_data(as_text=True)
                self.assertEqual(response.status_code, 200)
                self.assertIn('id="result"', html)

    def test_post_long_review(self):
        long_review = "great " * 2000
        response = self.client.post("/", data={"review": long_review})
        self.assertEqual(response.status_code, 200)
        self.assertIn('id="result"', response.get_data(as_text=True))

    def test_post_unicode_and_emoji_review(self):
        review = "Très bien! 素晴らしい! great 😊👍"
        response = self.client.post("/", data={"review": review})
        html = response.get_data(as_text=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(review, html)
        self.assertIn('id="result"', html)

    def test_post_xss_payload_is_html_escaped(self):
        xss_payload = "<script>alert('xss')</script>"
        response = self.client.post("/", data={"review": xss_payload})
        html = response.get_data(as_text=True)

        self.assertEqual(response.status_code, 200)
        self.assertNotIn(xss_payload, html)
        self.assertIn("&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;", html)

    def test_post_missing_review_field_returns_400(self):
        response = self.client.post("/", data={})
        self.assertEqual(response.status_code, 400)


class TestHttpMethodsAndStaticAssets(unittest.TestCase):
    """Tests for unsupported HTTP methods, 404 routes, and static assets."""

    def setUp(self):
        sentiment_app.app.config["TESTING"] = True
        self.client = sentiment_app.app.test_client()

    def test_unsupported_http_methods_return_405(self):
        for method in ("put", "delete", "patch"):
            with self.subTest(method=method):
                response = getattr(self.client, method)("/")
                self.assertEqual(response.status_code, 405)

    def test_unknown_route_returns_404(self):
        response = self.client.get("/does-not-exist")
        self.assertEqual(response.status_code, 404)

    def test_static_background_image_served(self):
        response = self.client.get("/static/background-color.jpg")
        self.assertEqual(response.status_code, 200)
        self.assertIn("image/", response.content_type)
        response.close()


if __name__ == "__main__":
    unittest.main()
