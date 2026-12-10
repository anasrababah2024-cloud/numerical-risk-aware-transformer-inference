import torch
import csv

device = "cuda"

print("=== PROJECT 14: SOFTMAX STABILITY ===")
print("GPU:", torch.cuda.get_device_name(0))

# -------------------------------------------------
# STEP 1: Create five test cases
# -------------------------------------------------

tests = {
    "Normal": [1.0, 2.0, 3.0],
    "Moderately large": [12.0, 13.0, 14.0],
    "Very large": [100.0, 101.0, 102.0],
    "Separated": [0.0, -10.0, -20.0],
    "Extreme separation": [0.0, -20.0, -40.0]
}

# -------------------------------------------------
# STEP 2: Define three softmax implementations
# -------------------------------------------------

def naive_softmax(x):
    exps = torch.exp(x)
    return exps / exps.sum()


def stable_softmax(x):
    shifted = x - torch.max(x)
    exps = torch.exp(shifted)
    return exps / exps.sum()


def promoted_softmax(x):
    # Compute softmax in FP32
    result = torch.softmax(x.float(), dim=0)

    # Return probabilities in original input dtype
    return result.to(x.dtype)


# -------------------------------------------------
# STEP 3: Run the experiment
# -------------------------------------------------

results = []

with torch.no_grad():

    for test_name, numbers in tests.items():

        print("\n=================================")
        print("Test:", test_name)
        print("Input:", numbers)

        x32 = torch.tensor(
            numbers, device=device, dtype=torch.float32
        )

        x16 = x32.half()

        # FP32 reference
        reference = torch.softmax(x32, dim=0)

        methods = {
            "FP32 reference": reference,
            "Naive FP16": naive_softmax(x16),
            "Stable FP16": stable_softmax(x16),
            "Promoted FP32": promoted_softmax(x16)
        }

        for method_name, output in methods.items():

            # Convert to FP32 for comparison
            output32 = output.float()

            # Check for NaN or infinity
            is_finite = torch.isfinite(output32).all().item()

            # Compute numerical error
            error = torch.abs(
                output32 - reference
            ).max().item()

            # Check probability sum
            probability_sum = output32.sum().item()

            print("\nMethod:", method_name)
            print("Output:", output32.cpu().tolist())
            print("All finite:", is_finite)
            print("Sum:", probability_sum)
            print("Maximum absolute error:", error)

            results.append([
                test_name,
                method_name,
                is_finite,
                probability_sum,
                error
            ])

# -------------------------------------------------
# STEP 4: Save results
# -------------------------------------------------

with open("softmax_results.csv", "w", newline="") as f:

    writer = csv.writer(f)

    writer.writerow([
        "test",
        "method",
        "all_finite",
        "probability_sum",
        "max_absolute_error"
    ])

    writer.writerows(results)

print("\nSOFTMAX EXPERIMENT COMPLETED")
print("Results saved to softmax_results.csv")
