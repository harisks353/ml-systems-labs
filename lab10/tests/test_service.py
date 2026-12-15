import os
import sys
import numpy as np
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient
from torchvision import datasets, transforms

sys.path.insert(0, os.path.abspath("lab10/app"))
from main import app, preprocess_and_validate

LAB8_ACCURACY = 0.9232
REGRESSION_THRESHOLD = 0.99  # deliberate CI failure test


def test_preprocess_valid_shape():
    img = np.zeros((28, 28), dtype=np.float32).tolist()
    tensor = preprocess_and_validate(img)
    assert tensor.shape == (1, 1, 28, 28)
    assert tensor.dtype == np.float32


def test_preprocess_invalid_shape():
    bad_img = np.zeros((14, 14), dtype=np.float32).tolist()
    with pytest.raises(HTTPException) as exc:
        preprocess_and_validate(bad_img)
    assert exc.value.status_code == 400


def test_preprocess_out_of_range():
    bad_img = np.full((28, 28), 255.0, dtype=np.float32).tolist()
    with pytest.raises(HTTPException) as exc:
        preprocess_and_validate(bad_img)
    assert exc.value.status_code == 400


def test_api_health_and_predict():
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["model_loaded"] is True

        sample = np.zeros((28, 28), dtype=np.float32).tolist()
        resp = client.post("/predict", json={"image": sample})
        assert resp.status_code == 200
        body = resp.json()
        assert 0 <= body["predicted_class"] <= 9
        assert len(body["probabilities"]) == 10
        assert abs(sum(body["probabilities"]) - 1.0) < 1e-4

        bad_resp = client.post("/predict", json={"image": [[1.0, 2.0]]})
        assert bad_resp.status_code == 400


def test_regression_accuracy_1000_images():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,)),
    ])
    test_ds = datasets.FashionMNIST(root="lab07/data", train=False, download=True, transform=transform)

    rng = np.random.default_rng(42)
    indices = rng.choice(len(test_ds), size=1000, replace=False)

    correct = 0
    with TestClient(app) as client:
        for idx in indices:
            img_tensor, label = test_ds[int(idx)]
            payload = {"image": img_tensor.squeeze(0).tolist()}
            resp = client.post("/predict", json=payload)
            assert resp.status_code == 200
            if resp.json()["predicted_class"] == int(label):
                correct += 1

    acc = correct / 1000.0
    print(f"1000-sample regression accuracy: {acc:.4f} (threshold: {REGRESSION_THRESHOLD:.4f})")
    assert acc >= REGRESSION_THRESHOLD, f"Accuracy {acc:.4f} dropped below threshold {REGRESSION_THRESHOLD:.4f}"
