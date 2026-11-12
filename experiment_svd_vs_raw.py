"""One-off experiment (not part of the shipped pipeline): does TruncatedSVD
actually help ranking quality on this 66-document catalog, or is it just
adding noise for a corpus this small? Compares the SAME TfidfVectorizer
fit, with and without the SVD step, against a set of realistic test
queries -- including paraphrases NOT verbatim in the catalog/synonym dict,
which is exactly where a bad choice here would show up.
"""
import json

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics.pairwise import cosine_similarity

from pipeline_def import AutoQueryNormalizer, DEFAULT_SYNONYMS

with open("data/services.json") as f:
    services = json.load(f)

def service_to_text(s):
    keywords = ", ".join(s.get("keywords", []))
    return f"{s['name']}. {s['description']} Related terms: {keywords}."

corpus = [service_to_text(s) for s in services]
norm = AutoQueryNormalizer(synonyms=DEFAULT_SYNONYMS)
normalized_corpus = norm.transform(corpus)

tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_df=0.9, sublinear_tf=True, stop_words="english")
tfidf_matrix = tfidf.fit_transform(normalized_corpus)

svd = TruncatedSVD(n_components=30, random_state=42)
svd_matrix = svd.fit_transform(tfidf_matrix)

# Realistic test set: (query, expected top service id or category). Mix of
# easy (near-verbatim), medium (paraphrased), and hard (no vocab overlap
# with catalog terms at all) cases.
TEST_CASES = [
    ("my brakes are squeaking", "Brakes"),
    ("need an oil change", "Fluids & Filters"),
    ("ac not blowing cold air", "Climate Control"),
    ("check engine light is on", "Inspection & Diagnostics"),
    ("tyres are worn need replacing", "Tires & Wheels"),
    ("car wont start no crank", "Battery & Electrical"),
    ("weird clunking noise when i turn the wheel", "Suspension & Steering"),
    ("transmission slipping when shifting gears", "Transmission & Drivetrain"),
    ("smell of gas fumes inside the car", "Exhaust & Emissions"),
    ("hybrid battery seems weak", "Hybrid & EV"),
    ("steering wheel shakes at highway speed", "Suspension & Steering"),
    ("radiator is overheating", "Cooling System"),
]

def run(matrix, transform_query):
    correct = 0
    for query, expected_category in TEST_CASES:
        qtext = norm.transform([query])
        qvec = transform_query(qtext)
        sims = cosine_similarity(qvec, matrix)[0]
        top_i = sims.argmax()
        got_category = services[top_i]["category"]
        ok = got_category == expected_category
        correct += ok
        mark = "OK" if ok else "MISS"
        print(f"  [{mark}] {query!r:55s} -> {services[top_i]['name']:40s} ({got_category}) score={sims[top_i]:.3f}")
    print(f"  top-1 category accuracy: {correct}/{len(TEST_CASES)}")
    return correct

print("=== Raw TF-IDF (no SVD) ===")
run(tfidf_matrix, lambda qtext: tfidf.transform(qtext))

print("\n=== TF-IDF + TruncatedSVD (30 components, current shipped pipeline) ===")
run(svd_matrix, lambda qtext: svd.transform(tfidf.transform(qtext)))
