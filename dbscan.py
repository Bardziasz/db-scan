import numpy as np


class DBSCAN:
    NOISE = -1
    UNVISITED = -2

    def __init__(self, eps=0.5, min_samples=5):
        self.eps = eps
        self.min_samples = min_samples
        self.labels_ = None

    def region_check(self, X, idx): # sprawdza liczbę sąsiadów aby ocenić czy to rdzeń
        distances = np.linalg.norm(X - X[idx], axis=1)
        return np.flatnonzero(distances <= self.eps)

    def fit(self, X): # main pętla
        n_samples = X.shape[0]
        self.labels_ = np.full(n_samples, self.UNVISITED)
        cluster_id = 0

        for i in range(n_samples):
            if self.labels_[i] != self.UNVISITED:
                continue

            neighbors = self.region_check(X, i)
            if len(neighbors) < self.min_samples:
                self.labels_[i] = self.NOISE
                continue

            self.expand(X, i, neighbors, cluster_id)
            cluster_id += 1 # zwiększenie id clustra
        return self

    def expand(self, X, start_idx, neighbors, cluster_id): # rozszerzanie clustra
        self.labels_[start_idx] = cluster_id

        queue = list(neighbors)
        in_queue = np.zeros(X.shape[0], dtype=bool)
        in_queue[neighbors] = True

        pos = 0
        while pos < len(queue):
            j = queue[pos]
            pos += 1

            if self.labels_[j] == self.NOISE:
                self.labels_[j] = cluster_id

            if self.labels_[j] != self.UNVISITED:
                continue

            self.labels_[j] = cluster_id
            j_neighbors = self.region_check(X, j)

            if len(j_neighbors) >= self.min_samples:
                for n in j_neighbors:
                    if not in_queue[n]:
                        in_queue[n] = True
                        queue.append(n)

    def fit_predict(self, X):
        self.fit(X)
        return self.labels_

    @property
    def n_clusters_(self):
        clusters = set(self.labels_)
        clusters.discard(self.NOISE)
        return len(clusters)

    @property
    def n_noise_(self):
        return int(np.sum(self.labels_ == self.NOISE))