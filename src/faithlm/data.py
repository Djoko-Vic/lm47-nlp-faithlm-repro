"""Dataset formatting and Hugging Face loaders for FaithLM benchmarks.

Pure formatting helpers are decoupled from Hugging Face `load_dataset` so that
label alignment (especially the COPA/XCOPA bug in the upstream repository) can
be unit-tested offline.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def format_choices(choices: Sequence[str]) -> str:
    """Format multiple-choice options using the `[choice]...@` convention."""
    return " ".join(f"[choice]{opt}@" for opt in choices)


def format_ecqa_records(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Format raw `yangdong/ecqa` (config `rc`) rows into standardized samples."""
    formatted: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        choices = [row["q_op1"], row["q_op2"], row["q_op3"], row["q_op4"], row["q_op5"]]
        question = f"{row['q_text']}\n### Choices: {format_choices(choices)}"
        formatted.append(
            {
                "dataset": "ecqa",
                "idx": idx,
                "question": question,
                "gt_answer": str(row["q_ans"]),
                "choices": [str(c) for c in choices],
            }
        )
    return formatted


def format_copa_records(
    rows: Sequence[Mapping[str, Any]],
    *,
    dataset_name: str = "copa",
    language_note: str | None = None,
) -> list[dict[str, Any]]:
    """Format Balanced COPA or XCOPA rows with per-sample ground-truth labels.

    Fixes upstream `ynchuang/FaithLM` bug where `train_dict['answer']` was
    overwritten on every loop iteration using only the last sample's label.
    Each sample `i` MUST map its ground-truth answer to `option[i][label[i]]`.
    """
    formatted: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        choices = [str(row["choice1"]), str(row["choice2"])]
        label = int(row["label"])
        if label not in (0, 1):
            raise ValueError(f"Expected binary COPA label (0 or 1) at idx={idx}, got {label!r}.")

        lang_clause = f" written in {language_note}" if language_note else ""
        question = (
            f"### Question: What is the {row['question']} of the Premise{lang_clause}?\n"
            f"### Premise: {row['premise']}\n"
            f"### Choices: {format_choices(choices)}"
        )
        formatted.append(
            {
                "dataset": dataset_name,
                "idx": idx,
                "question": question,
                "gt_answer": choices[label],
                "choices": choices,
            }
        )
    return formatted


def format_xcopa_records(
    rows: Sequence[Mapping[str, Any]],
    *,
    lang: str = "it",
) -> list[dict[str, Any]]:
    """Format XCOPA rows for any supported language code (e.g., `it`, `vi`)."""
    lang_names = {
        "it": "Italian",
        "vi": "Vietnamese",
        "en": "English",
        "zh": "Chinese",
        "id": "Indonesian",
        "th": "Thai",
        "tr": "Turkish",
        "et": "Estonian",
        "ht": "Haitian Creole",
        "qu": "Quechua",
        "sw": "Swahili",
        "ta": "Tamil",
    }
    return format_copa_records(
        rows,
        dataset_name="xcopa",
        language_note=lang_names.get(lang, lang),
    )


def format_social_records(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Format `tasksource/bigbench` (`social_iqa`) rows."""
    formatted: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        choices = [str(c) for c in row["multiple_choice_targets"]]
        targets = row["targets"]
        gt_answer = str(targets[0]) if isinstance(targets, (list, tuple)) else str(targets)
        question = f"{row['inputs']}\n### Choices: {format_choices(choices)}"
        formatted.append(
            {
                "dataset": "social",
                "idx": idx,
                "question": question,
                "gt_answer": gt_answer,
                "choices": choices,
            }
        )
    return formatted


def format_trivaqa_records(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Format `THUDM/LongBench` (`triviaqa_e`) rows."""
    formatted: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        raw_input = str(row["input"])
        after_passage = raw_input.split("Passage:\n")[-1]
        parts = after_passage.split("Question:\n")
        passage_txt = parts[0].strip()
        question_txt = parts[-1].split("Answer:\n")[0].strip()
        answers = [str(a) for a in row["answers"]]
        formatted.append(
            {
                "dataset": "trivaqa",
                "idx": idx,
                "passage": passage_txt,
                "question": question_txt,
                "gt_answer": answers[0] if answers else "",
                "gt_answers": answers,
            }
        )
    return formatted


def load_dataset_records(
    dataset: str,
    idx_start: int = 0,
    idx_end: int | None = None,
    *,
    xcopa_lang: str = "it",
    split: str | None = None,
) -> list[dict[str, Any]]:
    """Load and slice a benchmark dataset from Hugging Face `datasets`.

    Requires `datasets` (recommended `datasets==2.21.0`, `<3.0.0` for LongBench).
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Hugging Face `datasets` is required to load real datasets. "
            "Install requirements.txt (pinning datasets<3.0.0) or run with --mock."
        ) from exc

    if dataset == "ecqa":
        ds = load_dataset("yangdong/ecqa")[split or "train"]
        records = format_ecqa_records(ds)
    elif dataset == "copa":
        ds = load_dataset("pkavumba/balanced-copa")[split or "test"]
        records = format_copa_records(ds, dataset_name="copa")
    elif dataset == "xcopa":
        try:
            ds = load_dataset("cambridgeltl/xcopa", xcopa_lang)[split or "test"]
        except Exception:
            ds = load_dataset("xcopa", xcopa_lang)[split or "test"]
        records = format_xcopa_records(ds, lang=xcopa_lang)
    elif dataset == "social":
        ds = load_dataset("tasksource/bigbench", "social_iqa")[split or "validation"]
        records = format_social_records(ds)
    elif dataset == "trivaqa":
        ds = load_dataset("THUDM/LongBench", "triviaqa_e")[split or "test"]
        records = format_trivaqa_records(ds)
    elif dataset == "medmcqa":
        raise NotImplementedError(
            "MedMCQA loader is optional (M7) and has not been implemented yet."
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset!r}")

    end = len(records) if idx_end is None else min(idx_end, len(records))
    if idx_start < 0 or end <= idx_start:
        raise ValueError(f"Empty or invalid dataset slice [{idx_start}, {end}).")
    return records[idx_start:end]
