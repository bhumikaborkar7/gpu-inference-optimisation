import torch
import time
import csv
import os

from src.inference import generate_responses
from optimizations.batching import create_batches


def benchmark(
    model,
    tokenizer,
    prompts,
    experiment_name,
    batch_size=1,
    max_new_tokens=100,
    repetitions=3
):

    batches = create_batches(prompts, batch_size)

    # Warm-up
    generate_responses(
        model,
        tokenizer,
        batches[0],
        max_new_tokens
    )

    torch.cuda.synchronize()

    model_memory = torch.cuda.memory_allocated()

    torch.cuda.reset_peak_memory_stats()

    latencies = []
    total_tokens = 0

    for _ in range(repetitions):

        torch.cuda.synchronize()

        start = time.perf_counter()

        for batch in batches:

            _, generated_tokens = generate_responses(
                model,
                tokenizer,
                batch,
                max_new_tokens
            )

            total_tokens += generated_tokens

        torch.cuda.synchronize()

        end = time.perf_counter()

        latencies.append(end - start)

    average_latency = sum(latencies) / repetitions

    average_tokens = total_tokens / repetitions

    throughput = average_tokens / average_latency

    peak_memory = torch.cuda.max_memory_allocated()

    results = {
        "experiment": experiment_name,
        "batch_size": batch_size,
        "average_latency_seconds": round(average_latency, 4),
        "throughput_tokens_per_second": round(throughput, 2),
        "model_memory_GB": round(model_memory / (1024 ** 3), 3),
        "peak_memory_GB": round(peak_memory / (1024 ** 3), 3)
    }

    print("\n========== BENCHMARK RESULTS ==========")

    for key, value in results.items():
        print(f"{key}: {value}")

    os.makedirs("results", exist_ok=True)

    file_path = "results/benchmark_results.csv"

    file_exists = (
        os.path.isfile(file_path) and
        os.path.getsize(file_path) > 0
    )

    with open(file_path, "a", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results.keys()
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(results)

    return results