"""
pipeline_def.py

Custom scikit-learn transformer(s) used by the auto-repair-shop service
search pipeline. This module must be importable both by the build script
(which fits the pipeline) and by the serving code (which unpickles it),
and it must ship inside the Modal image alongside pipeline.joblib --
joblib/pickle needs the exact class definition available at load time,
not just the fitted parameters.

Domain: a car repair shop's service catalog. Customers describe their
problem or the service they want in free text (e.g. "my brakes are
squeaking", "tyre change", "AC not blowing cold"), often using shorthand,
misspellings, or regional spelling (tyre vs tire). AutoQueryNormalizer
expands a curated set of automotive synonyms/abbreviations *before* the
text reaches TfidfVectorizer, so that queries and catalog descriptions
share vocabulary even when they're phrased differently.
"""

import difflib
import re
import unicodedata

from sklearn.base import BaseEstimator, TransformerMixin


# Default domain synonym/abbreviation map: informal or alternate phrasing ->
# canonical term used in the service catalog descriptions. This is what
# gives the transformer real domain logic instead of being a bare
# passthrough -- it's fit-time configuration, not something TfidfVectorizer
# already does.
DEFAULT_SYNONYMS = {
    "tyre": "tire",
    "tyres": "tires",
    "ac": "air conditioning",
    "a/c": "air conditioning",
    "a-c": "air conditioning",
    "ecm": "engine control module",
    "ecu": "engine control module",
    "abs": "anti lock brake system",
    "cel": "check engine light",
    "mil": "check engine light",
    "psi": "tire pressure",
    "cv joint": "cv axle",
    "u joint": "cv axle",
    "trans": "transmission",
    "alt": "alternator",
    "batt": "battery",
    "susp": "suspension",
    "o2 sensor": "oxygen sensor",
    "check engine": "check engine light",
    "wont start": "will not start",
    "won't start": "will not start",
    "no crank": "will not start",
    "brakes squeaking": "brake noise",
    "brakes squealing": "brake noise",
    # Real bug found via the Postman suite (2026-09-16): "my brakes ARE
    # squeaking" didn't match the two entries above at all -- the phrase-
    # matcher requires the exact word sequence, and "are"/"is" in between is
    # an extremely natural, common way a real customer actually phrases
    # this (arguably more common than the bare "brakes squeaking"). Without
    # a match, "squeaking" fell through to the typo-tolerance fuzzy
    # fallback below, which (correctly, but not usefully here) mapped it to
    # "squealing" -- a word that appears in BOTH the real Brakes AND the
    # real Engine & Belts catalog text, so it couldn't disambiguate and the
    # match tipped to the wrong category. These explicit variants catch the
    # real phrasing directly instead of leaning on the fuzzy fallback for
    # something that isn't actually a typo.
    "brakes are squeaking": "brake noise",
    "brakes are squealing": "brake noise",
    "brake is squeaking": "brake noise",
    "brake is squealing": "brake noise",
    # A standalone fallback for any OTHER phrasing this doesn't explicitly
    # cover -- converges on the real corpus word deliberately (a dictionary
    # entry, reviewable and testable) rather than leaving it to typo
    # tolerance's fuzzy nearest-match, which was never meant to resolve a
    # genuine vocabulary gap like this one.
    "squeaking": "squealing",
    "squeaky": "squealing",
    "shakes when braking": "brake vibration",
    "car shaking": "vibration",
    "leaking fluid": "fluid leak",
    # Real feedback (2026-09-16): "make the search more stronger where it
    # understands entire sentences... like basic human descriptions, not
    # mechanical ones only" -- a customer who doesn't know what's actually
    # wrong (no mechanical vocabulary at all) still needs a real, correct
    # answer: get it looked at. These map vague, non-mechanical phrasing to
    # the same canonical terms added to the Multi-Point Courtesy Inspection
    # catalog entry, so a genuinely vague complaint surfaces "get it
    # inspected" instead of scoring weakly against everything.
    "making a noise": "unusual noise",
    "making a weird noise": "unusual noise",
    "making a strange noise": "unusual noise",
    "making weird noises": "unusual noise",
    "making funny noises": "unusual noise",
    "weird noise": "unusual noise",
    "strange noise": "unusual noise",
    "funny noise": "unusual noise",
    "odd noise": "unusual noise",
    "weird sound": "unusual noise",
    "strange sound": "unusual noise",
    "funny sound": "unusual noise",
    "odd sound": "unusual noise",
    "something is wrong with my car": "something wrong with my car",
    "something's wrong with my car": "something wrong with my car",
    "not sure what's wrong": "not sure whats wrong",
    "not sure whats wrong with my car": "not sure whats wrong",
    "no idea what's wrong": "not sure whats wrong",
    "no idea whats wrong": "not sure whats wrong",
    "dont know whats wrong": "not sure whats wrong",
    "don't know what's wrong": "not sure whats wrong",
}


class AutoQueryNormalizer(BaseEstimator, TransformerMixin):
    """Domain-specific text normalizer for auto-repair queries/descriptions.

    Lowercases text, strips accents/punctuation, expands a configurable
    dictionary of automotive synonyms and abbreviations to a canonical
    form, and collapses whitespace. Designed to sit as the first step of
    a Pipeline in front of TfidfVectorizer.

    Per assignment rules: __init__ only assigns its arguments (no
    validation or derived state), and fit() returns self without altering
    the passed-in synonyms dict.
    """

    def __init__(self, synonyms=None, lowercase=True, typo_tolerance=True):
        # __init__ only assigns its arguments -- no copying, validating,
        # or precomputing here. That happens lazily in _resolved_synonyms
        # and in fit().
        self.synonyms = synonyms
        self.lowercase = lowercase
        self.typo_tolerance = typo_tolerance

    def _resolved_synonyms(self):
        return self.synonyms if self.synonyms is not None else DEFAULT_SYNONYMS

    def fit(self, X, y=None):
        # Real feedback (2026-09-16): "make the search query more powerful."
        # Learns the corpus vocabulary (every word that appears in the
        # CATALOG's own text, after synonym expansion/stemming but before
        # any typo correction -- there's nothing to correct against yet at
        # this point) so transform() can catch a genuine misspelling in a
        # CUSTOMER'S query later ("brakse" -> "brake") without ever
        # touching the catalog side -- every catalog word is already in
        # its own vocabulary, so fitting is a no-op for the corpus that
        # produced it, only inference-time queries are affected.
        self.vocabulary_ = set()
        for text in X:
            normalized = self._normalize(text, correct_typos=False)
            self.vocabulary_.update(normalized.split(" "))
        self.vocabulary_.discard("")
        return self

    def transform(self, X):
        return [self._normalize(text) for text in X]

    def _normalize(self, text, correct_typos=None):
        if correct_typos is None:
            correct_typos = self.typo_tolerance
        text = "" if text is None else str(text)
        if self.lowercase:
            text = text.lower()

        # Strip accents (e.g. "café" -> "cafe") then drop remaining
        # punctuation, keeping word characters, spaces, and slashes so
        # "a/c" can still match before synonym expansion.
        text = unicodedata.normalize("NFKD", text)
        text = "".join(ch for ch in text if not unicodedata.combining(ch))
        text = re.sub(r"[^\w\s/']", " ", text)

        synonyms = self._resolved_synonyms()
        # Apply multi-word phrases first (longest first) so e.g.
        # "brakes squeaking" is matched before the standalone word
        # "brakes" would be.
        for phrase in sorted(synonyms, key=len, reverse=True):
            pattern = r"\b" + re.escape(phrase) + r"\b"
            text = re.sub(pattern, synonyms[phrase], text)

        text = re.sub(r"\s+", " ", text).strip()

        # Light rule-based stemming so plural/singular phrasing in a
        # customer's query ("tyres are worn") lines up with the singular
        # wording used in the catalog ("worn tire"). Since this runs
        # identically over both the fitted corpus and every future query
        # (it's a Pipeline step, not a one-off script), corpus and query
        # vocabulary stay aligned without needing an external NLP corpus.
        text = " ".join(self._stem_word(w) for w in text.split(" "))

        # Typo tolerance: only at inference time (correct_typos is False
        # while fit() is building self.vocabulary_ itself -- nothing to
        # correct against yet), and only when this transformer has
        # actually been fit. A word already in the corpus vocabulary is
        # never touched. An unrecognized word gets swapped for its closest
        # vocabulary match ONLY when that match is close enough (0.82 cutoff
        # -- tight enough that unrelated short words don't collide) and long
        # enough to make a fuzzy match meaningful.
        #
        # Real bug found via the Postman suite (2026-09-16): "...when I stop"
        # -- a genuinely common English word the corpus just never happens to
        # use -- was getting "corrected" to "top" (from oil-change's "top off
        # other fluids"), which flipped the top match away from Brakes
        # entirely. difflib's similarity ratio can't cleanly separate that
        # false positive from real typos this same feature already fixes
        # ("stop"->"top" scores 0.857 -- HIGHER than "engien"->"engine" at
        # 0.833, so no cutoff threshold draws a clean line between them).
        # Length does, though: every genuine typo this was built for is 5+
        # letters; raising the floor from 4 to 5 excludes "stop" (4) while
        # keeping every real correction ("brakse", "trasmission", "radiater",
        # "overheeting") intact -- verified directly, not assumed.
        if correct_typos and getattr(self, "vocabulary_", None):
            corrected_words = []
            for word in text.split(" "):
                if not word or word in self.vocabulary_ or len(word) < 5:
                    corrected_words.append(word)
                    continue
                match = difflib.get_close_matches(word, self.vocabulary_, n=1, cutoff=0.82)
                corrected_words.append(match[0] if match else word)
            text = " ".join(corrected_words)

        return text

    @staticmethod
    def _stem_word(word):
        if len(word) > 4 and word.endswith("ies"):
            return word[:-3] + "y"
        if len(word) > 4 and word.endswith("es") and word[-3] in "sxzh":
            return word[:-2]
        if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            return word[:-1]
        return word
