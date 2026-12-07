"""Funcions auxiliars del projecte (Lichess games). Cap d'elles "aprèn" de les dades:
totes són transformacions determinístiques fila a fila, o el protocol de partició.
Tot el que SÍ s'ajusta (escalat, imputació, codificació) va dins del Pipeline."""
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42

# Variables que es coneixen ABANS de començar la partida
NUM_FEATURES = ["white_rating", "black_rating", "rating_diff", "rating_mean", "base_min", "inc"]
CAT_FEATURES = ["speed"]
BIN_FEATURES = ["rated_int"]
FEATURES = NUM_FEATURES + CAT_FEATURES + BIN_FEATURES


def load_games(path="../data/games.csv"):
    return pd.read_csv(path)


def parse_time_control(df):
    """'15+2' -> base_min=15, inc=2. Categoria 'speed' segons la regla de Lichess
    (temps estimat = base en segons + 40 * increment)."""
    out = df.copy()
    parts = out["increment_code"].astype(str).str.extract(r"^(\d+)\+(\d+)$").astype(float)
    out["base_min"], out["inc"] = parts[0], parts[1]
    est = out["base_min"] * 60 + 40 * out["inc"]
    out["speed"] = pd.cut(est, [-np.inf, 29, 179, 479, 1499, np.inf],
                          labels=["ultrabullet", "bullet", "blitz", "rapid", "classical"]).astype(object)
    return out


def add_features(df):
    """Variables derivades determinístiques (no aprenen res del conjunt)."""
    out = parse_time_control(df)
    out["rating_diff"] = out["white_rating"] - out["black_rating"]
    out["rating_mean"] = (out["white_rating"] + out["black_rating"]) / 2
    out["rated_int"] = out["rated"].astype(int)
    out["white_win"] = np.where(out["winner"] == "white", 1,
                                np.where(out["winner"] == "black", 0, np.nan))
    return out


def binary_subset(df):
    """Tasca binària: blanques guanyen (1) vs negres guanyen (0). Es descarten els empats."""
    return df[df["winner"].isin(["white", "black"])].reset_index(drop=True)


def game_groups(df, max_share=0.25):
    """Assigna un grup a cada partida perquè cap jugador creui train/test.
    1) Intenta components connexos del graf de jugadors (white_id -- black_id): si cap
       component és gegant, un jugador mai queda a les dues bandes.
    2) Si hi ha un component gegant (>max_share de les partides), cau a white_id.
    Retorna (grups, mètode, quota del component més gran)."""
    n = len(df)
    codes, uniques = pd.factorize(pd.concat([df["white_id"], df["black_id"]], ignore_index=True))
    w, b = codes[:n], codes[n:]
    graph = coo_matrix((np.ones(n), (w, b)), shape=(len(uniques), len(uniques)))
    _, labels = connected_components(graph, directed=False)
    game_comp = labels[w]
    share = pd.Series(game_comp).value_counts(normalize=True).iloc[0]
    if share <= max_share:
        return game_comp, "components connexos", share
    return w, "white_id", share


def make_group_split(df, groups, test_size=0.2, seed=RANDOM_STATE):
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    return next(gss.split(df, groups=groups))


def player_overlap(df, idx_train, idx_test):
    """% de partides de test amb algun jugador (blanques o negres) vist a train."""
    seen = set(df.iloc[idx_train]["white_id"]) | set(df.iloc[idx_train]["black_id"])
    te = df.iloc[idx_test]
    return float((te["white_id"].isin(seen) | te["black_id"].isin(seen)).mean())


def build_preprocessor(num=NUM_FEATURES, cat=CAT_FEATURES, binary=BIN_FEATURES, scale=True):
    """ColumnTransformer ajustable dins d'un Pipeline. scale=False per a models d'arbres."""
    num_steps = [("imp", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("num", Pipeline(num_steps), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
        ("bin", "passthrough", binary),
    ])


def win_rate_table(df, by, target="white_win"):
    """Taxa de victòria de blanques per grup, amb n i IC 95% (aprox. normal)."""
    g = df.groupby(by, observed=True)[target].agg(["mean", "size"]).rename(columns={"mean": "p", "size": "n"})
    g["ci"] = 1.96 * np.sqrt(g["p"] * (1 - g["p"]) / g["n"])
    return g