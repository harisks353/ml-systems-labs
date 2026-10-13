import sys
import importlib.metadata

packages = [
    "numpy", "pandas", "scikit-learn", "scipy", "matplotlib",
    "seaborn", "torch", "torchvision", "torchinfo", "thop",
    "onnx", "onnxruntime", "mlflow", "memory-profiler", "psutil",
    "codecarbon", "fastapi", "uvicorn", "pytest", "httpx",
    "locust", "requests", "pyarrow", "joblib", "tqdm"
]

output_lines = [f"Python version: {sys.version}\n", "Installed Package Versions:\n"]

for pkg in packages:
    try:
        ver = importlib.metadata.version(pkg)
        output_lines.append(f"{pkg} == {ver}")
    except importlib.metadata.PackageNotFoundError:
        output_lines.append(f"{pkg} is NOT installed")

output_str = "\n".join(output_lines)
print(output_str)

with open("lab01/results/versions.txt", "w") as f:
    f.write(output_str + "\n")
