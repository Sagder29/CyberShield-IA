"""Taller del núcleo: completa estas funciones con tus propias fórmulas.
No uses fit() de librerías aquí. Consulta docs/TALLER.md y ejecuta las pruebas.
"""
import numpy as np


def sigmoid(z):
    z = np.clip(z, -500, 500)
    return 1 / (1 + np.exp(-z))


def predict_proba(X, w, b):
    z = X @ w + b
    return sigmoid(z)


def loss(X, y, w, b):
    p = predict_proba(X, w, b)
    p = np.clip(p, 1e-15, 1 - 1e-15)

    return -np.mean(
        y * np.log(p) + (1 - y) * np.log(1 - p)
    )


def gradients(X, y, w, b):
    m = len(y)
    p = predict_proba(X, w, b)
    error = p - y

    dw = (X.T @ error) / m
    db = np.mean(error)

    return dw, db


def train(X, y, lr=0.1, epochs=200):
    w = np.zeros(X.shape[1])
    b = 0.0
    history = []

    for epoch in range(epochs):
        dw, db = gradients(X, y, w, b)

        w = w - lr * dw
        b = b - lr * db

        history.append(loss(X, y, w, b))

    return w, b, history


def predict(X, w, b, threshold=0.5):
    p = predict_proba(X, w, b)
    return (p >= threshold).astype(int)


def f1_score_own(y, pred):
    vp = np.sum((y == 1) & (pred == 1))
    fp = np.sum((y == 0) & (pred == 1))
    fn = np.sum((y == 1) & (pred == 0))

    denominator = 2 * vp + fp + fn

    if denominator == 0:
        return 0.0

    return 2 * vp / denominator