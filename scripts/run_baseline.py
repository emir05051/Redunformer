import argparse
import json
import time
from pathlib import Path

from redundancy.data import get_wikitext_dataset
from redundancy.eval import evaluate_lm_harness, evaluate_perplexity
from redundancy.models import RedundancyModel

HARNESS_TASKS = [
    "hellaswag",
    "lambada",
    "piqa",
    "winogrande",
    "arc_easy",
    "arc_challenge",
]


def parse_args():
    parser = argparse.ArgumentParser(description="Run Baseline Evaluation")
    parser.add_argument("--model", type=str, default="gpt2", help="Model name")
    parser.add_argument("--dataset", type=str, default="wikitext-103-raw-v1", help="Dataset name")
    parser.add_argument("--quantization", choices=["auto", "4bit", "none"], default="auto")
    parser.add_argument(
        "--disable-lm-harness", action="store_true", help="Disable LM Harness evaluation"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"Initializing baseline evaluation for: {args.model}")
    redundancy_model = RedundancyModel(args.model, quantization=args.quantization)
    redundancy_model.model.eval()

    dataset = get_wikitext_dataset(subset=args.dataset)

    avg_nll, perplexity, n_tokens = evaluate_perplexity(
        model=redundancy_model.model,
        tokenizer=redundancy_model.tokenizer,
        dataset=dataset,
        device=redundancy_model.device,
    )

    harness_res = {}
    if args.disable_lm_harness:
        print("LM Harness evaluation is disabled.")
    else:
        harness_res = evaluate_lm_harness(
            model=redundancy_model.model,
            tokenizer=redundancy_model.tokenizer,
            device=redundancy_model.device,
            tasks=HARNESS_TASKS,
        )

    print(f"LM Harness evaluation results: {harness_res}")
    results = {
        "model": args.model,
        "dataset": args.dataset,
        "baseline_loss": round(avg_nll, 4),
        "baseline_perplexity": round(perplexity, 4),
        "total_tokens_evaluated": n_tokens,
        "hardware_device": str(redundancy_model.device),
        "lm_harness_metrics": harness_res,
        "timestamp": time.strftime("%Y%m%d-%H%M%S"),
    }

    model_slug = args.model.replace("/", "--")
    output_directory = Path("configs/experiments") / model_slug
    output_directory.mkdir(parents=True, exist_ok=True)
    output_file = output_directory / f"baseline_results_{args.dataset}.json"

    with output_file.open("w", encoding="utf-8") as f:
        json.dump(results, f)

    print(f"Baseline evaluation completed. Results saved to {output_file}")


if __name__ == "__main__":
    main()
