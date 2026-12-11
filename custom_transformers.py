import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

sight_words = r"\b(?:see|saw|seen|seeing|look|looked|looking|watch|watched|watching|spot|spotted|stare|stared|staring|observe|observed)\b"
sound_words = r"\b(?:hear|heard|hearing|sound|sounds|sounded|scream\w*|howl\w*|knock\w*|whoop\w*|growl\w*|yell\w*|nois\w*)\b"
firsthand_sighting = r"\b(?:i|we) (?:saw|spotted|watched|observed)\b"
firsthand_experience = r"\b(?:i|we) (?:saw|heard|found|smelled|noticed|felt|watched|spotted|observed)\b"
told_by_someone = r"\b(?:told me|told us|was told|were told|heard a story|(?:he|she|they) said (?:he|she|they) saw)\b"
height_estimate = r"\b(?:feet|foot|ft) tall\b"
body_description = r"\b(?:brown hair|black hair|dark brown|long arms?)\b"
good_light_words = r"\b(?:day|daylight|daytime|morning|afternoon|noon|sunny|full moon|headlights?|flashlights?|spotlights?)\b"


def fix_longitude(reports):
    fixed = reports.copy()
    fixed.loc[~fixed["longitude"].between(-180, 180), "longitude"] = np.nan
    return fixed


def experience_type(reports):
    text = reports["observed"].fillna("").str.lower()
    firsthand = text.str.contains(firsthand_sighting)
    clear_look = text.str.contains(height_estimate) | text.str.contains(body_description)
    mostly_sight = text.str.count(sight_words) > 2 * text.str.count(sound_words)
    visual = firsthand | clear_look | mostly_sight
    secondhand = text.str.contains(told_by_someone) & ~text.str.contains(firsthand_experience)

    return pd.Series(
        np.select([secondhand, visual], ["secondhand", "firsthand_visual"], default="other"),
        index=reports.index, name="experience_type",
    )


def checklist_checks(reports):
    witnesses = reports["other_witnesses"].fillna("").str.lower().str.strip()
    conditions = reports["time_and_conditions"].fillna("").str.lower()
    location = reports["location_details"].fillna("")
    clear_full_moon = reports["moon_phase"].between(0.4, 0.6) & reports["cloud_cover"].le(0.3)

    return pd.DataFrame({
        "other_person": witnesses.ne("") & ~witnesses.str.match(r"(?:none|no\b|0\b|n/a|just me|only me)"),
        "good_light": conditions.str.contains(good_light_words) | clear_full_moon,
        "year_1990_plus": pd.to_numeric(reports["year"], errors="coerce").ge(1990),
        "words_200_plus": reports["observed"].fillna("").str.split().str.len().ge(200),
        "known_location": location.ne("") & ~location.str.contains("removed"),
    }).astype(int)


def producer_segment(reports):
    experience = experience_type(reports)
    checks_passed = checklist_checks(reports).sum(axis=1)
    scrap = experience.eq("secondhand") | checks_passed.le(1)
    main = experience.eq("firsthand_visual") & checks_passed.ge(3)

    return pd.Series(
        np.select([scrap, main], ["scrap_segment", "main_segment"], default="sub_segment"),
        index=reports.index, name="producer_segment",
    )


def _text_column(X):
    return pd.DataFrame(X).iloc[:, 0].fillna("").astype(str).str.lower()


class SeeHearScore(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        text = _text_column(X)
        sight = text.str.count(sight_words).to_numpy(dtype=float)
        sound = text.str.count(sound_words).to_numpy(dtype=float)
        total = sight + sound
        score = np.divide(sight - sound, total, out=np.zeros_like(total), where=total > 0)
        return np.column_stack([sight, sound, score])

    def get_feature_names_out(self, input_features=None):
        return np.array(["sight_words", "sound_words", "see_hear_score"], dtype=object)


class PhraseFeatures(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        text = _text_column(X)
        return np.column_stack([
            text.str.contains(height_estimate),
            text.str.contains(body_description),
        ]).astype(int)

    def get_feature_names_out(self, input_features=None):
        return np.array(["height_estimate", "body_description"], dtype=object)


class ClusterSimilarity(BaseEstimator, TransformerMixin):

    def __init__(self, n_clusters=8, gamma=0.1, random_state=None):
        self.n_clusters = n_clusters
        self.gamma = gamma
        self.random_state = random_state

    @staticmethod
    def _valid_rows(coordinates):
        longitude = coordinates[:, 1]
        return ~np.isnan(coordinates).any(axis=1) & (longitude >= -180) & (longitude <= -50)

    def fit(self, X, y=None):
        coordinates = np.asarray(X, dtype=float)
        self.kmeans_ = KMeans(n_clusters=self.n_clusters, n_init=10, random_state=self.random_state)
        self.kmeans_.fit(coordinates[self._valid_rows(coordinates)])
        return self

    def transform(self, X):
        coordinates = np.asarray(X, dtype=float)
        valid = self._valid_rows(coordinates)
        similarities = np.zeros((len(coordinates), self.n_clusters))
        similarities[valid] = rbf_kernel(coordinates[valid], self.kmeans_.cluster_centers_, gamma=self.gamma)
        return similarities

    def get_feature_names_out(self, input_features=None):
        return np.array([f"hotspot_{i}_similarity" for i in range(self.n_clusters)], dtype=object)


def make_preprocessor():
    text_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="")),
        ("flatten", FunctionTransformer(np.ravel)),
        ("tfidf", TfidfVectorizer()),
    ])

    numeric_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    category_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])

    see_hear_pipeline = Pipeline([
        ("score", SeeHearScore()),
        ("scale", StandardScaler()),
    ])

    hotspot_pipeline = Pipeline([
        ("fix_longitude", FunctionTransformer(fix_longitude, feature_names_out="one-to-one")),
        ("similarity", ClusterSimilarity(n_clusters=8, gamma=0.1, random_state=42)),
    ])

    return ColumnTransformer([
        ("narrative", text_pipeline, ["observed"]),
        ("see_hear", see_hear_pipeline, ["observed"]),
        ("phrases", PhraseFeatures(), ["observed"]),
        ("numeric", numeric_pipeline, ["elevation_m", "temperature_mid"]),
        ("hotspots", hotspot_pipeline, ["latitude", "longitude"]),
        ("categorical", category_pipeline, ["state", "season"]),
    ], remainder="drop")
