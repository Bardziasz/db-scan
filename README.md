# DBSCAN od podstaw

Implementacja algorytmu DBSCAN na zbiorach MNIST i IRIS w pythonie

## Struktura projektu

```
db-scan/
├── dbscan.py       # implementacja algorytmu (klasa DBSCAN)
├── datasets.py     # wczytywanie i przygotowanie danych
├── main.py         # eksperymenty, tabele wyników i wykresy
└── README.md
```

- **`dbscan.py`** zawiera klasę `DBSCAN`. Nie zna żadnego konkretnego zbioru danych, więc działa z dowolną tablicą liczb.
- **`datasets.py`** wczytuje Iris (ze standaryzacją cech) i próbkę MNIST (piksele 0–1, PCA do 30 wymiarów).
- **`main.py`** uruchamia algorytm na danych

## Wymagania

- Python 3.10
- numpy
- scikit-learn
- pandas
- matplotlib

Instalacja:

```bash
pip install numpy scikit-learn pandas matplotlib
```

Uruchomienie:
```bash
python main.py
```

## Parametry

### `DBSCAN(eps, min_samples)`

- **`eps`** to maksymalna odległość euklidesowa, przy której dwa punkty są sąsiadami. Wartość musi pasować do skali danych.
- **`min_samples`** to minimalna liczba punktów w promieniu `eps` (łącznie z samym punktem), żeby punkt był rdzeniowy.

### `load_mnist_sample(n, pca_dims, seed)`

- **`n`** to liczba losowo wybranych obrazów (domyślnie 2000). Złożoność algorytmu to O(n²), więc duże `n` mocno wydłuża obliczenia.
- **`pca_dims`** to liczba składowych PCA (domyślnie 30).
- **`seed`** to ziarno losowania (domyślnie 42).


