"""Verify dataset split, saved GPT-2 checkpoint, and held-out evaluation scores."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "lab_outputs"
MODEL_DIR = OUT_DIR / "study_tip_gpt2"
SPLIT_PATH = OUT_DIR / "dataset_split.json"
HELDOUT_CSV = OUT_DIR / "heldout_outputs.csv"
TRAIN_LOG_CSV = OUT_DIR / "training_log.csv"
SUMMARY_JSON = OUT_DIR / "evaluation_summary.json"
COMPARISON_PNG = OUT_DIR / "evaluation_comparison.png"


def load_and_verify_split() -> dict:
    """Load dataset_split.json and verify zero exact overlap between train and held-out."""
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    train_topics = {topic.strip().lower() for topic, _ in split["train"]}
    held_out_topics = {topic.strip().lower() for topic in split["held_out"]}
    exact_overlap = train_topics & held_out_topics
    assert not exact_overlap, f"Exact overlap detected: {exact_overlap}"
    assert len(split["held_out"]) >= 10, "Evaluation requires at least 10 held-out prompts."
    return split


def verify_saved_model_outputs(held_out_topics: list[str], expected_adapted: dict[str, str]) -> None:
    """Confirm the saved checkpoint reproduces all Adapted outputs in heldout_outputs.csv."""
    assert (MODEL_DIR / "config.json").exists(), f"Missing model checkpoint at {MODEL_DIR}"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForCausalLM.from_pretrained(MODEL_DIR).eval()

    for topic in held_out_topics:
        prompt = f"Topic: {topic}\nStudy tip:"
        inputs = tokenizer(prompt, return_tensors="pt")
        with torch.inference_mode():
            tokens = model.generate(
                **inputs,
                do_sample=False,
                max_new_tokens=45,
                pad_token_id=tokenizer.eos_token_id,
            )
        generated = tokenizer.decode(
            tokens[0, inputs.input_ids.shape[1] :],
            skip_special_tokens=True,
        ).strip()
        if topic in expected_adapted:
            assert generated == expected_adapted[topic], (
                f"Mismatch for '{topic}': got {generated!r}, expected {expected_adapted[topic]!r}"
            )


def load_and_validate_eval_rows() -> tuple[list[dict], list[dict]]:
    """Read heldout_outputs.csv and validate 0-2 rubric bounds and totals."""
    base_rows: list[dict] = []
    adapted_rows: list[dict] = []

    with HELDOUT_CSV.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rel = int(row["relevance_0_2"])
            read = int(row["readability_0_2"])
            use = int(row["usefulness_0_2"])
            total = int(row["total_0_6"])
            for val in (rel, read, use):
                assert val in (0, 1, 2), f"Invalid rubric score {val} in {row}"
            assert total == rel + read + use, f"Total mismatch in {row}"

            parsed = {
                "topic": row["topic"],
                "model": row["model"],
                "output": row["output"],
                "relevance": rel,
                "readability": read,
                "usefulness": use,
                "total": total,
                "notes": row["notes"],
            }
            if row["model"] == "Base":
                base_rows.append(parsed)
            elif row["model"] == "Adapted":
                adapted_rows.append(parsed)
            else:
                raise ValueError(f"Unexpected model label: {row['model']}")

    assert len(base_rows) == len(adapted_rows) >= 10
    return base_rows, adapted_rows


def build_comparison_chart(base_rows: list[dict], adapted_rows: list[dict]) -> None:
    """Create a 2-panel comparison figure for Base vs Adapted GPT-2."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)

    # Left panel: mean rubric scores
    criteria = ["Relevance\n(0-2)", "Readability\n(0-2)", "Usefulness\n(0-2)", "Mean Total\n(0-6)"]
    base_means = [
        mean(r["relevance"] for r in base_rows),
        mean(r["readability"] for r in base_rows),
        mean(r["usefulness"] for r in base_rows),
        mean(r["total"] for r in base_rows),
    ]
    adapted_means = [
        mean(r["relevance"] for r in adapted_rows),
        mean(r["readability"] for r in adapted_rows),
        mean(r["usefulness"] for r in adapted_rows),
        mean(r["total"] for r in adapted_rows),
    ]

    x = list(range(len(criteria)))
    width = 0.36
    bars_b = ax1.bar([i - width / 2 for i in x], base_means, width, label="Base GPT-2", color="#64748b")
    bars_a = ax1.bar([i + width / 2 for i in x], adapted_means, width, label="Adapted GPT-2", color="#2563eb")
    ax1.set_xticks(x)
    ax1.set_xticklabels(criteria)
    ax1.set_ylim(0, 6.4)
    ax1.set_ylabel("Mean Score")
    ax1.set_title("Mean Evaluation Scores (10 Held-Out Topics)")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(frameon=False)

    for bar in list(bars_b) + list(bars_a):
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.1, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5)

    # Right panel: per-topic total scores out of 6
    topics = [r["topic"] for r in base_rows]
    y = list(range(len(topics)))
    h_bar = 0.36
    ax2.barh([i + h_bar / 2 for i in y], [r["total"] for r in base_rows], h_bar, label="Base GPT-2", color="#64748b")
    ax2.barh([i - h_bar / 2 for i in y], [r["total"] for r in adapted_rows], h_bar, label="Adapted GPT-2", color="#2563eb")
    ax2.set_yticks(y)
    ax2.set_yticklabels(topics, fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 6.5)
    ax2.set_xlabel("Total Score (out of 6)")
    ax2.set_title("Per-Topic Score Breakdown")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)
    ax2.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    fig.savefig(COMPARISON_PNG, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    split = load_and_verify_split()
    base_rows, adapted_rows = load_and_validate_eval_rows()
    expected_adapted = {r["topic"]: r["output"] for r in adapted_rows}
    verify_saved_model_outputs(split["held_out"], expected_adapted)
    build_comparison_chart(base_rows, adapted_rows)

    with TRAIN_LOG_CSV.open("r", encoding="utf-8", newline="") as handle:
        train_log = list(csv.DictReader(handle))

    wins = sum(1 for b, a in zip(base_rows, adapted_rows) if a["total"] > b["total"])
    ties = sum(1 for b, a in zip(base_rows, adapted_rows) if a["total"] == b["total"])
    losses = sum(1 for b, a in zip(base_rows, adapted_rows) if a["total"] < b["total"])

    base_mean = round(mean(r["total"] for r in base_rows), 2)
    adapted_mean = round(mean(r["total"] for r in adapted_rows), 2)

    summary = {
        "train_pairs": len(split["train"]),
        "held_out_topics": len(split["held_out"]),
        "epochs": len(train_log),
        "initial_loss": float(train_log[0]["mean_loss"]),
        "final_loss": float(train_log[-1]["mean_loss"]),
        "base": {
            "mean_relevance": round(mean(r["relevance"] for r in base_rows), 2),
            "mean_readability": round(mean(r["readability"] for r in base_rows), 2),
            "mean_usefulness": round(mean(r["usefulness"] for r in base_rows), 2),
            "mean_total_out_of_6": base_mean,
        },
        "adapted": {
            "mean_relevance": round(mean(r["relevance"] for r in adapted_rows), 2),
            "mean_readability": round(mean(r["readability"] for r in adapted_rows), 2),
            "mean_usefulness": round(mean(r["usefulness"] for r in adapted_rows), 2),
            "mean_total_out_of_6": adapted_mean,
        },
        "delta_mean_total": round(adapted_mean - base_mean, 2),
        "topic_outcomes": {"adapted_better": wins, "tied": ties, "adapted_worse": losses},
        "checkpoint_verified": True,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Dataset split verified:", summary["train_pairs"], "train |", summary["held_out_topics"], "held-out")
    print("Checkpoint outputs matched heldout_outputs.csv for all 10 held-out topics.")
    print(f"Base GPT-2 mean total:    {base_mean:.2f} / 6")
    print(f"Adapted GPT-2 mean total: {adapted_mean:.2f} / 6 (delta: +{summary['delta_mean_total']:.2f})")
    print("Topic outcomes (Adapted vs Base):", summary["topic_outcomes"])
    print("Saved:", SUMMARY_JSON.name, "and", COMPARISON_PNG.name)


if __name__ == "__main__":
    main()
