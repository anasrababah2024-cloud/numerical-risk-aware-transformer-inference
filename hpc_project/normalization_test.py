import torch
import torch.nn.functional as F
import csv

device = "cuda"
eps = 1e-5

print("=== PROJECT 14: NUMERICAL STABILITY ===")
print("GPU:", torch.cuda.get_device_name(0))

# -----------------------------------------
# STEP 1: Define layer normalization
# -----------------------------------------

def naive_layer_norm(x):
    mean = x.mean()
    variance = ((x - mean) ** 2).mean()

    return (x - mean) / torch.sqrt(variance + eps)


def pytorch_layer_norm(x):
    return F.layer_norm(x, (x.numel(),), eps=eps)


def promoted_layer_norm(x):
    # Perform calculation in FP32
    x32 = x.float()
    return F.layer_norm(x32, (x32.numel(),), eps=eps)


# -----------------------------------------
# STEP 2: Define test inputs
# -----------------------------------------

tests = {
    "Normal": [1.0, 2.0, 3.0, 4.0],

    "Nearly equal": [
        1.0, 1.0002, 1.0004, 1.0006
    ],

    "Large magnitude": [
        300.0, -300.0, 300.0, -300.0
    ]
}

results = []

# -----------------------------------------
# STEP 3: Test layer normalization
# -----------------------------------------

with torch.no_grad():

    for name, numbers in tests.items():

        x32 = torch.tensor(
            numbers, device=device, dtype=torch.float32
        )

        x16 = x32.half()

        reference = pytorch_layer_norm(x32)

        methods = {
            "FP32 reference": reference,
            "Naive FP16": naive_layer_norm(x16),
            "PyTorch FP16": pytorch_layer_norm(x16),
            "Promoted FP32": promoted_layer_norm(x16)
        }

        print("\nTest:", name)

        for method_name, output in methods.items():

            output32 = output.float()

            finite = torch.isfinite(output32).all().item()

            error = (
                (output32 - reference).abs().max().item()
            )

            print("Method:", method_name)
            print("Output:", output32.cpu().tolist())
            print("Finite:", finite)
            print("Max error:", error)

            results.append([
                "LayerNorm", name, method_name,
                finite, error
            ])


# -----------------------------------------
# STEP 4: Test residual addition
# -----------------------------------------

residual_tests = {
    "Small values": (1.0, 0.1),
    "Different magnitudes": (1000.0, 0.1),
    "Large values": (60000.0, 100.0)
}

with torch.no_grad():

    for name, (x, residual) in residual_tests.items():

        a32 = torch.tensor(x, device=device)
        b32 = torch.tensor(residual, device=device)

        reference = a32 + b32

        a16 = a32.half()
        b16 = b32.half()

        fp16_result = a16 + b16

        # FP16 inputs, but FP32 addition and output
        promoted_result = a16.float() + b16.float()

        print("\nResidual test:", name)
        print("FP32:", reference.item())
        print("FP16:", fp16_result.item())
        print("Promoted FP32:", promoted_result.item())

        for method, output in [
            ("FP32 reference", reference),
            ("FP16", fp16_result),
            ("Promoted FP32", promoted_result)
        ]:
            error = abs(
                output.float().item() - reference.item()
            )

            results.append([
                "Residual", name, method,
                bool(torch.isfinite(output).item()),
                error
            ])


# -----------------------------------------
# STEP 5: Save results
# -----------------------------------------

with open("normalization_results.csv", "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "operation", "test", "method",
        "all_finite", "max_absolute_error"
    ])

    writer.writerows(results)

print("\nEXPERIMENT 4 COMPLETED")
print("Results saved to normalization_results.csv")
