import torch
import csv

device = "cuda"

print("GPU:", torch.cuda.get_device_name(0))

# Test 1: Normal values
normal = torch.tensor(
    [1.234567, 10.123456, 100.123456],
    device=device,
    dtype=torch.float32
)

# Test 2: Large values
large = torch.tensor(
    [1000.0, 60000.0, 100000.0],
    device=device,
    dtype=torch.float32
)

# Test 3: Very small values
small = torch.tensor(
    [1e-4, 1e-6, 1e-8, 1e-9],
    device=device,
    dtype=torch.float32
)

tests = {
    "Normal": normal,
    "Large": large,
    "Small": small
}

results = []

for name, values in tests.items():

    fp16 = values.to(torch.float16)
    recovered = fp16.to(torch.float32)

    error = (recovered - values).abs()

    print("\nTest:", name)

    for original, converted, err in zip(
        values.cpu().tolist(),
        recovered.cpu().tolist(),
        error.cpu().tolist()
    ):
        print(
            f"FP32: {original:.10g}, "
            f"FP16: {converted:.10g}, "
            f"Error: {err:.10g}"
        )

        results.append([
            name, original, converted, err
        ])

with open("numerical_results.csv", "w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow([
        "test", "fp32", "fp16", "absolute_error"
    ])
    writer.writerows(results)

print("\nNumerical experiment completed!")
