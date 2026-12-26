import joblib
import numpy as np
from sentence_transformers import SentenceTransformer


class HotelIntentClassifier:
    def __init__(self, model_path="hotel_intent_classifier.joblib",
                 min_score=None, min_margin=None):
        bundle = joblib.load(model_path)
        self.encoder = SentenceTransformer(bundle["encoder_name"])
        self.classifier = bundle["classifier"]
        self.tfidf_vectorizer = bundle.get("tfidf_vectorizer")
        self.tfidf_classifier = bundle.get("tfidf_classifier")
        self.embedding_weight = float(bundle.get("embedding_weight", 1.0))
        self.classes = list(
            bundle.get("classes", self.classifier.classes_))
        self.min_score = (
            min_score if min_score is not None
            else float(bundle.get("min_score", 0.60))
        )
        self.min_margin = (
            min_margin if min_margin is not None
            else float(bundle.get("min_margin", 0.15))
        )

    def predict(self, text, top_k=3):
        if not text or not text.strip():
            return {
                "status": "no_input",
                "intent": None,
                "score": None,
                "margin": None,
                "alternatives": [],
            }
        embedding = self.encoder.encode(
            [text], normalize_embeddings=True, convert_to_numpy=True)
        probs = self.classifier.predict_proba(embedding)[0]
        if (self.tfidf_vectorizer is not None
                and self.tfidf_classifier is not None):
            tfidf_features = self.tfidf_vectorizer.transform([text])
            tfidf_probs = self.tfidf_classifier.predict_proba(
                tfidf_features)[0]
            probs = (
                self.embedding_weight * probs
                + (1.0 - self.embedding_weight) * tfidf_probs
            )
        order = np.argsort(probs)[::-1]
        class_labels = getattr(
            self.classifier, "classes_", self.classes)
        ranked = [
            {
                "intent": str(class_labels[index]),
                "score": float(probs[index]),
            }
            for index in order[:max(1, top_k)]
        ]
        best = ranked[0]
        second_score = ranked[1]["score"] if len(ranked) > 1 else 0.0
        margin = best["score"] - second_score
        if best["intent"] == "out_of_scope":
            status = "out_of_scope"
        elif best["score"] < self.min_score or margin < self.min_margin:
            status = "uncertain"
        else:
            status = "matched"
        return {
            "status": status,
            "intent": best["intent"] if status == "matched" else None,
            "score": best["score"],
            "margin": margin,
            "alternatives": ranked,
        }
