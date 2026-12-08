import numpy as np
from sklearn.datasets import load_iris, fetch_openml
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def load_iris_data():
    # iris i standaryzacja
    data = load_iris()
    X = StandardScaler().fit_transform(data.data)
    return X, data.target


def load_mnist_sample(n=2000, pca_dims=30, seed=42):
    #mist
    mnist = fetch_openml("mnist_784", version=1, as_frame=False, parser="liac-arff")

    # Losujemy n obrazów
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(mnist.data), size=n, replace=False)

    # piksele normalizujemy do 0-1
    X_raw = mnist.data[idx].astype(float) / 255.0
    y = mnist.target[idx].astype(int)

    # mniej wymiarów
    X = PCA(n_components=pca_dims, random_state=seed).fit_transform(X_raw)
    return X, y