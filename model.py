"""
Unsupervised Learning: Segment, Detect, Propagate with Scikit-Learn

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - blobs_data
from sklearn.datasets import make_blobs

def blobs_data(random_state=42):
    # TODO: make_blobs with the five book centers and cluster_std [0.4, 0.3, 0.1, 0.1, 0.1]; return (X, y).
    centers = [[0.2, 2.3], [-1.5, 2.3], [-2.8, 1.8], [-2.8, 2.8], [-2.8, 1.3]]
    X, y = make_blobs(
        n_samples=2000,
        centers=centers,
        cluster_std=[0.4, 0.3, 0.1, 0.1, 0.1],
        random_state=random_state,
    )
    return X, y

# Step 2 - fit_kmeans
import numpy as np

class _NumpyKMeans:
    def __init__(self, n_clusters, n_init=10, random_state=42, max_iter=300):
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.random_state = random_state
        self.max_iter = max_iter

    def _initialize(self, X, rng):
        centers = [X[rng.randint(len(X))]]
        closest_sq = np.sum((X - centers[0]) ** 2, axis=1)

        for _ in range(1, self.n_clusters):
            total = closest_sq.sum()
            if total == 0:
                idx = rng.randint(len(X))
            else:
                idx = rng.choice(len(X), p=closest_sq / total)
            centers.append(X[idx])
            closest_sq = np.minimum(
                closest_sq, np.sum((X - X[idx]) ** 2, axis=1)
            )

        return np.array(centers, dtype=float)

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        rng = np.random.RandomState(self.random_state)
        best_inertia = np.inf

        for _ in range(self.n_init):
            centers = self._initialize(X, rng)

            for _ in range(self.max_iter):
                distances = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
                labels = distances.argmin(axis=1)
                new_centers = centers.copy()

                for j in range(self.n_clusters):
                    points = X[labels == j]
                    if len(points):
                        new_centers[j] = points.mean(axis=0)
                    else:
                        farthest = distances.min(axis=1).argmax()
                        new_centers[j] = X[farthest]

                if np.allclose(new_centers, centers):
                    centers = new_centers
                    break
                centers = new_centers

            distances = np.sum((X[:, None, :] - centers[None, :, :]) ** 2, axis=2)
            labels = distances.argmin(axis=1)
            inertia = distances[np.arange(len(X)), labels].sum()

            if inertia < best_inertia:
                best_inertia = inertia
                self.cluster_centers_ = centers.copy()
                self.labels_ = labels.copy()
                self.inertia_ = float(inertia)

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        distances = np.sum(
            (X[:, None, :] - self.cluster_centers_[None, :, :]) ** 2,
            axis=2,
        )
        return distances.argmin(axis=1)

def fit_kmeans(X, k, random_state=42):
    return _NumpyKMeans(
        n_clusters=k,
        n_init=10,
        random_state=random_state,
    ).fit(X)

# Step 3 - inertia_curve
def inertia_curve(X, ks):
    # TODO: {k: inertia of fit_kmeans(X, k)}.
    return {k: float(fit_kmeans(X, k).inertia_) for k in ks}

# Step 4 - silhouette_curve
from sklearn.metrics import silhouette_score

def silhouette_curve(X, ks):
    curve = {}
    for k in ks:
        if k < 2:
            raise ValueError("Each k must be at least 2.")
        model = fit_kmeans(X, k)
        curve[k] = float(silhouette_score(X, model.labels_))
    return curve

def best_k_by_silhouette(curve):
    return min(curve, key=lambda k: (-curve[k], k))

# Step 5 - fit_dbscan
from sklearn.cluster import DBSCAN

def fit_dbscan(X, eps=0.2, min_samples=5):
    # TODO: DBSCAN(eps, min_samples).fit(X)
    return DBSCAN(eps=eps, min_samples=min_samples).fit(X)

def dbscan_summary(dbscan):
    # TODO: {'n_clusters': ..., 'n_noise': ..., 'n_core': ...}
    labels = dbscan.labels_

    return {
        "n_clusters": int(len(set(labels) - {-1})),
        "n_noise": int(sum(labels == -1)),
        "n_core": int(len(dbscan.core_sample_indices_))
    }

# Step 6 - dbscan_predict
from sklearn.neighbors import KNeighborsClassifier

def dbscan_predict(dbscan, X_new, n_neighbors=50):
    # TODO: KNN on the core samples and their labels; predict labels for X_new.
    knn = KNeighborsClassifier(n_neighbors=n_neighbors)

    knn.fit(
        dbscan.components_,
        dbscan.labels_[dbscan.core_sample_indices_]
    )

    return knn.predict(X_new).astype(int)

# Step 7 - fit_gmm
from sklearn.mixture import GaussianMixture

def fit_gmm(X, n_components, random_state=42):
    # TODO: GaussianMixture(n_components, n_init=10, random_state).fit(X)
    return GaussianMixture(
        n_components=n_components,
        n_init=10,
        random_state=random_state
    ).fit(X)

def bic_curve(X, ks):
    # TODO: {k: bic of fit_gmm(X, k)}.
    return {
        k: float(fit_gmm(X, k).bic(X))
        for k in ks
    }

# Step 8 - flag_anomalies
def flag_anomalies(gmm, X, contamination=0.04):
    # TODO: score_samples, percentile threshold, boolean mask of low-density points.
    densities = gmm.score_samples(X)
    threshold = np.percentile(densities, 100 * contamination)
    return densities < threshold

# Step 9 - digits_data
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

def digits_data(test_size=0.25, random_state=42):
    # TODO: load_digits + stratified train_test_split; return (X_train, X_test, y_train, y_test).
    digits = load_digits()
    X, y = digits.data, digits.target

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

# Step 10 - baseline_50_random
from sklearn.linear_model import LogisticRegression

def baseline_50_random(X_train, y_train, X_test, y_test, n_labeled=50, random_state=42):
    # TODO: LogisticRegression(max_iter=10000) on the first n_labeled rows; return test accuracy.
    model = LogisticRegression(max_iter=10000)
    
    model.fit(X_train[:n_labeled], y_train[:n_labeled])
    
    return float(model.score(X_test, y_test))

# Step 11 - representative_digits
import numpy as np 
from sklearn.cluster import KMeans
def representative_digits(X_train, k=50, random_state=42):
    # TODO: fit k-means; rep_idx[j] = index of the row nearest centroid j; return (kmeans, rep_idx).
    kmeans = KMeans(
        n_clusters=k,
        random_state=random_state,
        n_init=10
    )

    kmeans.fit(X_train)

    distances = kmeans.transform(X_train)

    rep_idx = np.argmin(distances, axis=0).astype(int)

    return kmeans, rep_idx

# Step 12 - train_on_representatives
from sklearn.linear_model import LogisticRegression

def train_on_representatives(X_train, y_train, rep_idx, X_test, y_test):
    # TODO: logistic regression on the representative rows only; return test accuracy.
    model = LogisticRegression(max_iter=10000)
    
    model.fit(X_train[rep_idx], y_train[rep_idx])
    
    return float(model.score(X_test, y_test))

# Step 13 - propagate_and_train
import numpy as np
from sklearn.linear_model import LogisticRegression

def propagate_and_train(X_train, y_train, kmeans, rep_idx, X_test, y_test, percentile=20):
    # TODO: propagate each cluster's representative label to its closest percentile of points; train; report.

    distances = kmeans.transform(X_train)
    labels = kmeans.labels_

    propagated_labels = y_train[rep_idx][labels]

    selected = np.zeros(len(X_train), dtype=bool)

    for j in range(kmeans.n_clusters):
        cluster_mask = labels == j
        cluster_distances = distances[cluster_mask, j]

        if len(cluster_distances) == 0:
            continue

        threshold = np.percentile(cluster_distances, percentile)

        selected[cluster_mask] = cluster_distances <= threshold

    X_selected = X_train[selected]
    y_selected = propagated_labels[selected]

    model = LogisticRegression(max_iter=10000)
    model.fit(X_selected, y_selected)

    return {
        "n_propagated": int(np.sum(selected)),
        "label_accuracy": float(np.mean(y_selected == y_train[selected])),
        "test_accuracy": float(model.score(X_test, y_test))
    }

# Step 14 - synthetic_image
import numpy as np

def synthetic_image(size=48):
    # TODO: (size, size, 3) float image: red->yellow left half, blue->cyan right half, white top-left square.

    image = np.zeros((size, size, 3), dtype=np.float64)

    mid = size // 2

    # Left half: Red to Yellow
    image[:, :mid, 0] = 1.0
    image[:, :mid, 1] = np.linspace(0, 1, mid)

    # Right half: Blue to Cyan
    image[:, mid:, 2] = 1.0
    image[:, mid:, 1] = np.linspace(0, 1, size - mid)

    # Top-left white square
    square_size = size // 4
    image[:square_size, :square_size] = 1.0

    return image

# Step 15 - segment_colors
import numpy as np

def segment_colors(image, k=4, random_state=42):
    # TODO: k-means on the pixels; replace each pixel with its cluster center; reshape back.

    h, w, c = image.shape

    pixels = image.reshape(-1, 3)

    kmeans = fit_kmeans(pixels, k, random_state)

    segmented_pixels = kmeans.cluster_centers_[kmeans.labels_]

    segmented_image = segmented_pixels.reshape(h, w, 3)

    return segmented_image

# Step 16 - save_and_reload_clusterer
import joblib

def save_and_reload_clusterer(kmeans, rep_labels, path):
    # TODO: joblib.dump a dict with the kmeans and the representative labels; load and return it.
    data = {
        "kmeans": kmeans,
        "rep_labels": rep_labels
    }

    joblib.dump(data, path)

    return joblib.load(path)

# Step 17 - predict_digit_labels
import numpy as np

def predict_digit_labels(bundle, images):
    # TODO: flatten images, predict clusters, map through rep_labels, return a list of ints.

    X = images.reshape(-1, 64)

    clusters = bundle["kmeans"].predict(X)

    predictions = np.asarray(bundle["rep_labels"])[clusters]

    return predictions.astype(int).tolist()

