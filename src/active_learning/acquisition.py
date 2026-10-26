"""
RAMP-Diabetes Active Query Acquisition Strategies
Implements:
- Informative-Representative Acquisition (Entropy x Feature Density with k-means++ facility location)
- Uniform Random Sampling (Passive)
- Uncertainty / Entropy Sampling (Settles 2009)
- Margin Sampling
- Core-Set Geometric Sampling (Sener & Savarese 2018)
- BADGE Gradient-Space Diversity Sampling (Ash et al. 2020)
"""

import numpy as np
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


def binary_entropy(probs, eps=1e-7):
    """
    Computes Shannon predictive entropy for binary probabilities:
    H(p) = -p * log2(p) - (1-p) * log2(1-p)
    """
    p = np.clip(probs, eps, 1.0 - eps)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


class InformativeRepresentativeSampler:
    """
    RAMP-Diabetes Primary Active Query Strategy:
    alpha(x) = H(f_theta_S(x)) * Density(x)
    followed by k-means++ facility location on the top quantile candidates.
    """
    def __init__(self, k_neighbors=15, top_quantile=0.30, random_state=42):
        self.k_neighbors = k_neighbors
        self.top_quantile = top_quantile
        self.random_state = random_state

    def select_queries(self, X_pool, probs_pool, budget):
        """
        Selects 'budget' indices from unlabelled pool X_pool.
        """
        N = len(X_pool)
        if budget >= N:
            return np.arange(N)

        # 1. Predictive Entropy
        entropy = binary_entropy(probs_pool)

        # 2. Local Target Feature Density
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_pool)
        
        k = min(self.k_neighbors, N - 1)
        nn = NearestNeighbors(n_neighbors=k, algorithm="auto").fit(X_scaled)
        distances, _ = nn.kneighbors(X_scaled)
        # Average distance to k-nearest neighbors -> density is inverse average distance
        mean_dist = np.mean(distances, axis=1)
        density = np.exp(-mean_dist / (np.median(mean_dist) + 1e-6))

        # 3. Joint Acquisition Score
        score = entropy * density

        # 4. Filter top candidate quantile
        threshold = np.percentile(score, (1.0 - self.top_quantile) * 100.0)
        candidate_indices = np.where(score >= threshold)[0]
        if len(candidate_indices) < budget:
            candidate_indices = np.argsort(score)[-max(budget * 2, budget):]

        # 5. k-means++ facility location on candidate subset
        kmeans = KMeans(
            n_clusters=budget,
            init="k-means++",
            n_init=1,
            random_state=self.random_state
        )
        kmeans.fit(X_scaled[candidate_indices])
        centroids = kmeans.cluster_centers_

        # Find closest point in candidate pool to each centroid
        selected_candidates = []
        assigned = set()
        for c in centroids:
            dists = np.linalg.norm(X_scaled[candidate_indices] - c, axis=1)
            for idx in np.argsort(dists):
                actual_pool_idx = candidate_indices[idx]
                if actual_pool_idx not in assigned:
                    assigned.add(actual_pool_idx)
                    selected_candidates.append(actual_pool_idx)
                    break

        return np.array(selected_candidates, dtype=int)


class UncertaintySampler:
    """Standard Entropy / Margin Sampling (Settles 2009)."""
    def __init__(self, mode="entropy"):
        self.mode = mode

    def select_queries(self, X_pool, probs_pool, budget):
        if self.mode == "entropy":
            scores = binary_entropy(probs_pool)
            return np.argsort(scores)[-budget:]
        elif self.mode == "margin":
            # Smallest margin to 0.5
            scores = np.abs(probs_pool - 0.5)
            return np.argsort(scores)[:budget]
        else:
            raise ValueError(f"Unknown mode: {self.mode}")


class UniformRandomSampler:
    """Passive Uniform Random Sampling."""
    def __init__(self, random_state=42):
        self.random_state = random_state

    def select_queries(self, X_pool, probs_pool, budget):
        rng = np.random.RandomState(self.random_state)
        return rng.choice(len(X_pool), size=min(budget, len(X_pool)), replace=False)


class CoreSetSampler:
    """Core-Set Geometric Facility Location (Sener & Savarese 2018)."""
    def __init__(self, random_state=42):
        self.random_state = random_state

    def select_queries(self, X_pool, probs_pool, budget):
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_pool)
        kmeans = KMeans(n_clusters=budget, init="k-means++", n_init=1, random_state=self.random_state)
        kmeans.fit(X_scaled)
        centroids = kmeans.cluster_centers_
        
        selected = []
        for c in centroids:
            dists = np.linalg.norm(X_scaled - c, axis=1)
            for idx in np.argsort(dists):
                if idx not in selected:
                    selected.append(idx)
                    break
        return np.array(selected, dtype=int)


class BADGESampler:
    """BADGE Gradient-Space Diversity Sampling (Ash et al. 2020)."""
    def __init__(self, random_state=42):
        self.random_state = random_state

    def select_queries(self, X_pool, probs_pool, budget):
        # Pseudo-gradient embedding for logistic loss: g(x) = (p - y_hat) * x
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_pool)
        y_hat = (probs_pool >= 0.5).astype(float)
        grad_weights = (probs_pool - y_hat)[:, np.newaxis]
        grad_embeddings = X_scaled * grad_weights

        kmeans = KMeans(n_clusters=budget, init="k-means++", n_init=1, random_state=self.random_state)
        kmeans.fit(grad_embeddings)
        centroids = kmeans.cluster_centers_

        selected = []
        for c in centroids:
            dists = np.linalg.norm(grad_embeddings - c, axis=1)
            for idx in np.argsort(dists):
                if idx not in selected:
                    selected.append(idx)
                    break
        return np.array(selected, dtype=int)
