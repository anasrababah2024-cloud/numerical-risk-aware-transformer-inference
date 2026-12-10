
import torch
import time
import sys

print("=== PROJECT 14: GPU TEST ===", flush=True)
print("Python:", sys.version.split()[0], flush=True)
print("PyTorch:", torch.__version__, flush=True)
print("PyTorch CUDA build:", torch.version.cuda, flush=True)

# Verify that a GPU is accessible
if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available in this job!")

device = torch.device("cuda:0")

print("GPU:", torch.cuda.get_device_name(0), flush=True)
print(
    "GPU capability:",
    torch.cuda.get_device_capability(0),
    flush=True
)

# Create two matrices directly on the GPU
N = 1000

A = torch.rand(N, N, device=device, dtype=torch.float32)
B = torch.rand(N, N, device=device, dtype=torch.float32)

print("Matrix A:", A.shape, flush=True)
print("Matrix B:", B.shape, flush=True)

# Warm up the GPU
for _ in range(5):
    C = torch.matmul(A, B)

torch.cuda.synchronize()

# Measure execution time
start = time.perf_counter()

for _ in range(20):
    C = torch.matmul(A, B)

torch.cuda.synchronize()
end = time.perf_counter()

average_ms = (end - start) / 20 * 1000

print("Result shape:", C.shape, flush=True)
print("Average execution time (ms):", round(average_ms, 4), flush=True)

print("GPU MATRIX MULTIPLICATION SUCCESSFUL", flush=True)
