import torch
import csv
import statistics

# STEP 1: Set up the experiment
device = "cuda"
N = 2048
repeats = 100
trials = 5

torch.manual_seed(42)
torch.backends.cuda.matmul.allow_tf32 = False

print("GPU:", torch.cuda.get_device_name(0))

# STEP 2: Create the input matrices
A = torch.randn(N, N, device=device, dtype=torch.float32)
B = torch.randn(N, N, device=device, dtype=torch.float32)

# STEP 3: Calculate the FP32 reference
with torch.no_grad():
    C_ref = A @ B

results = []

# STEP 4: Test both numerical formats
for dtype in [torch.float32, torch.float16]:

    print("\nTesting:", dtype)

    a = A.to(dtype)
    b = B.to(dtype)
    c = torch.empty((N, N), device=device, dtype=dtype)

    # STEP 5: Warm up the GPU
    with torch.no_grad():
        for _ in range(10):
            torch.mm(a, b, out=c)

    torch.cuda.synchronize()

    # STEP 6: Measure GPU execution using CUDA events
    times = []

    for trial in range(trials):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)

        start.record()

        with torch.no_grad():
            for _ in range(repeats):
                torch.mm(a, b, out=c)

        end.record()
        end.synchronize()

        total_ms = start.elapsed_time(end)
        times.append(total_ms / repeats)

    avg_ms = statistics.median(times)

    # STEP 7: Calculate numerical error
    error = (c.float() - C_ref).abs().mean().item()

    # STEP 8: Calculate tensor storage
    memory_mb = (
        a.numel() * a.element_size()
        + b.numel() * b.element_size()
        + c.numel() * c.element_size()
    ) / (1024 ** 2)

    print("Median time (ms):", round(avg_ms, 4))
    print("Mean absolute error:", round(error, 6))
    print("Input/output storage (MiB):", round(memory_mb, 2))

    results.append([str(dtype), avg_ms, error, memory_mb])

# STEP 9: Save the results
with open("precision_results.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "precision",
        "median_time_ms",
        "mean_absolute_error",
        "tensor_storage_MiB"
    ])
    writer.writerows(results)

print("\nExperiment completed!")
print("Results saved to precision_results.csv")
