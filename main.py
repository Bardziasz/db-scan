import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score

from dbscan import DBSCAN
from datasets import load_iris_data, load_mnist_sample


def run(name, X, y, eps, min_samples):
    model =DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)

    #wyniki
    score_ari = adjusted_rand_score(y, labels)
    print(f"{name} -> klastry: {model.n_clusters_}, szum: {model.n_noise_}, ari_score: {score_ari:.3f}")

    X2 = PCA(n_components=2).fit_transform(X)
    title = f"DBSCAN - {name} (eps={eps}, min_samples={min_samples})"
    plot(X2, labels, title)

def plot(X2, labels, title):
    plt.figure(figsize=(7, 5))

    for lab in sorted(set(labels)):
        mask = labels == lab
        if lab == DBSCAN.NOISE:
            # ploty
            plt.scatter(X2[mask, 0], X2[mask, 1], c="black", marker="x", s=15, label="szum")
        else:
            plt.scatter(X2[mask, 0], X2[mask, 1], s=15, label=f"klaster {lab}")

    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


# eps i min_samples to dane wejściowe
if __name__ == "__main__":
    X_iris, y_iris = load_iris_data()
    run("Iris", X_iris, y_iris, eps=1.2, min_samples=5)

    X_mnist, y_mnist = load_mnist_sample(n=2000, pca_dims=30)
    run("MNIST", X_mnist, y_mnist, eps=3.5, min_samples=5)