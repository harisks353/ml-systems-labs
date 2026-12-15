import numpy as np
from locust import HttpUser, task

SAMPLE_IMAGE = np.random.default_rng(42).normal(0.0, 0.25, size=(28, 28)).clip(-2.5, 2.5).astype(np.float32).tolist()


class InferenceUser(HttpUser):
    @task
    def predict(self):
        self.client.post("/predict", json={"image": SAMPLE_IMAGE})