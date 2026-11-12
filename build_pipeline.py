"""
build_pipeline.py

Fits the auto-repair-shop service search pipeline on the service catalog
and dumps a bundle artifact (pipeline.joblib) for serve.py / Modal to load.

Run this once (or whenever data/services.json changes) to (re)produce
pipeline.joblib:

    python3 build_pipeline.py

This is the ONLY place the pipeline is fit. serve.py just loads the
resulting artifact -- it never calls .fit() itself, so restarting the API
(locally or on Modal) can never silently produce different search results
than what was tested and shipped.
"""

import json
from datetime import datetime, timezone

import joblib
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from pipeline_def import AutoQueryNormalizer, DEFAULT_SYNONYMS

DATA_PATH = "data/services.json"
QUEUE_DATA_PATH = "data/requested_services.json"
ARTIFACT_PATH = "pipeline.joblib"


def load_services(path=DATA_PATH):
    with open(path, "r") as f:
        services = json.load(f)
    ids = [s["id"] for s in services]
    assert len(ids) == len(set(ids)), "duplicate service ids in catalog"
    return services


def service_to_text(service):
    """Combine the fields worth matching against into one text blob."""
    keywords = ", ".join(service.get("keywords", []))
    return (
        f"{service['name']}. {service['description']} "
        f"Related terms: {keywords}."
    )


def build_pipeline():
    # Real feedback (2026-09-16): "make the search query more powerful."
    # TruncatedSVD was removed after a real A/B test (see
    # experiment_svd_vs_raw.py) against 12 realistic test queries: both
    # scored 12/12 top-1 category accuracy once a real vocabulary gap (no
    # "gas smell"/"fumes" keywords under Exhaust & Emissions) was fixed in
    # data/services.json -- so SVD wasn't buying real accuracy on a corpus
    # this small (66 documents). Worse, SVD's cosine-similarity scores ran
    # dangerously high even on a WRONG match (0.97 "confidence" on the one
    # miss found before the vocabulary fix, versus raw TF-IDF's more honest
    # 0.44) -- not something you want when the score is shown to users AND
    # used to gate the recall-match feature. Raw TF-IDF's score range is
    # also just more spread out and interpretable (0.2-0.6 in practice
    # rather than SVD's 0.6-0.99), which matters now that /search's score
    # is a real signal, not just a ranking tiebreaker.
    return Pipeline(
        steps=[
            ("normalize", AutoQueryNormalizer(synonyms=DEFAULT_SYNONYMS)),
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=0.9,
                    sublinear_tf=True,
                    stop_words="english",
                ),
            ),
        ]
    )


def main():
    services = load_services()
    corpus = [service_to_text(s) for s in services]

    pipeline = build_pipeline()
    doc_vectors = pipeline.fit_transform(corpus)  # (n_services, tfidf_vocab_size), sparse

    metadata = {
        "steps": [name for name, _ in pipeline.steps],
        "built_at": datetime.now(timezone.utc).isoformat(),
        "sklearn_version": sklearn.__version__,
        "n_documents": len(services),
        "categories": sorted({s["category"] for s in services}),
        "tfidf_vocab_size": len(
            pipeline.named_steps["tfidf"].vocabulary_
        ),
    }

    # The demo queue's synthetic data is embedded in the same artifact
    # rather than shipped as a separate file -- the assignment's own bundle
    # spec is "pipeline, plus whatever the API needs (matrix, documents,
    # etc.)", and folding this in keeps the Modal image to exactly the
    # three required files (serve.py, pipeline_def.py, pipeline.joblib).
    with open(QUEUE_DATA_PATH, "r") as f:
        queue_data = json.load(f)

    bundle = {
        "pipeline": pipeline,
        "doc_vectors": doc_vectors,
        "documents": services,
        "metadata": metadata,
        "queue_data": queue_data,
    }

    joblib.dump(bundle, ARTIFACT_PATH)

    print(f"Wrote {ARTIFACT_PATH}")
    print(json.dumps(metadata, indent=2))

    # Quick sanity self-test: a query should surface a sensible match.
    from sklearn.metrics.pairwise import cosine_similarity

    test_queries = [
        "my tyres are worn and need to change",
        "brakes squeaking when i stop",
        "ac not blowing cold air",
    ]
    for q in test_queries:
        qvec = pipeline.transform([q])
        sims = cosine_similarity(qvec, doc_vectors)[0]
        top = sims.argsort()[::-1][:3]
        print(f"\nquery: {q!r}")
        for i in top:
            print(f"  {sims[i]:.3f}  {services[i]['name']}")


if __name__ == "__main__":
    main()
