import csv
import os
from collections import Counter

import joblib
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(HERE, "hotel_intents.csv")
OUTPUT_MODEL = os.path.join(HERE, "hotel_intent_classifier.joblib")
ENCODER_NAME = (
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)


def load_dataset(path):
    texts, labels = [], []
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            text = (row.get("text") or "").strip()
            intent = (row.get("intent") or "").strip()
            if text and intent:
                texts.append(text)
                labels.append(intent)
    return texts, labels


def main():
    texts, labels = load_dataset(DATASET_PATH)
    counts = Counter(labels)
    print(f"Loaded {len(texts)} examples across {len(counts)} intents")
    too_small = sorted(c for c, n in counts.items() if n < 3)
    if too_small:
        raise SystemExit(f"Need at least 3 examples per intent: {too_small}")

    x_train, x_temp, y_train, y_temp = train_test_split(
        texts, labels, test_size=0.30, random_state=42, stratify=labels)
    x_val, x_test, y_val, y_test = train_test_split(
        x_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)
    print(
        f"Split: train={len(x_train)} val={len(x_val)} test={len(x_test)}")

    print("Loading encoder...")
    encoder = SentenceTransformer(ENCODER_NAME)

    def encode(batch):
        return encoder.encode(
            batch,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    train_embeddings = encode(x_train)
    val_embeddings = encode(x_val)
    test_embeddings = encode(x_test)

    def build_tfidf():
        return FeatureUnion([
            ("word", TfidfVectorizer(
                analyzer="word", ngram_range=(1, 2),
                sublinear_tf=True, min_df=1)),
            ("char", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 5),
                sublinear_tf=True, min_df=1)),
        ])

    def fit_models(embeddings, raw_texts, labels):
        emb_model = LogisticRegression(
            max_iter=8000, C=50.0, class_weight="balanced")
        emb_model.fit(embeddings, labels)
        vectorizer = build_tfidf()
        tfidf_features = vectorizer.fit_transform(raw_texts)
        tfidf_model = LogisticRegression(
            max_iter=8000, C=50.0, class_weight="balanced")
        tfidf_model.fit(tfidf_features, labels)
        return emb_model, vectorizer, tfidf_model

    embedding_weight = 0.5

    def blend_proba(emb_model, vectorizer, tfidf_model, emb, raw_texts):
        text_probs = tfidf_model.predict_proba(
            vectorizer.transform(raw_texts))
        return (
            embedding_weight * emb_model.predict_proba(emb)
            + (1.0 - embedding_weight) * text_probs
        )

    print("\nTraining intent classifier...")
    classifier, vectorizer, tfidf_classifier = fit_models(
        train_embeddings, x_train, y_train)
    classes = list(classifier.classes_)

    def predict_blended(emb_model, vec, tf_model, emb, raw_texts):
        probs = blend_proba(emb_model, vec, tf_model, emb, raw_texts)
        return [classes[index] for index in probs.argmax(axis=1)]

    val_predictions = predict_blended(
        classifier, vectorizer, tfidf_classifier,
        val_embeddings, x_val)
    print("\nValidation report:")
    print(classification_report(y_val, val_predictions, zero_division=0))
    print(
        "Validation macro F1: "
        f"{f1_score(y_val, val_predictions, average='macro', zero_division=0):.3f}"
    )

    classifier, vectorizer, tfidf_classifier = fit_models(
        encode(x_train + x_val), x_train + x_val, y_train + y_val)
    classes = list(classifier.classes_)

    test_predictions = predict_blended(
        classifier, vectorizer, tfidf_classifier,
        test_embeddings, x_test)
    print("\nTest report (refit on train+val):")
    print(classification_report(y_test, test_predictions, zero_division=0))
    print(
        "Test macro F1: "
        f"{f1_score(y_test, test_predictions, average='macro', zero_division=0):.3f}"
    )

    print("\nConfusion matrix:")
    print(f"Labels: {classes}")
    print(confusion_matrix(y_test, test_predictions, labels=classes))

    joblib.dump(
        {
            "encoder_name": ENCODER_NAME,
            "classifier": classifier,
            "tfidf_vectorizer": vectorizer,
            "tfidf_classifier": tfidf_classifier,
            "embedding_weight": embedding_weight,
            "classes": classes,
            "min_score": 0.60,
            "min_margin": 0.15,
            "n_examples": len(texts),
        },
        OUTPUT_MODEL,
    )
    print(f"\nModel saved to: {OUTPUT_MODEL}")


if __name__ == "__main__":
    main()
