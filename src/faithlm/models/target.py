"""Local Hugging Face predictor for multiple-choice questions."""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Sequence
from functools import lru_cache
from string import ascii_uppercase

from faithlm.models import configure_cuda_determinism

CHOICE_PARSER_VERSION = "label-or-choice-prefix-v3"


class InvalidPrediction(ValueError):
    """The completion does not identify exactly one available choice."""


def _logsumexp(values: Sequence[float]) -> float:
    max_val = max(values)
    return max_val + math.log(sum(math.exp(v - max_val) for v in values))


def compute_choice_probabilities_from_logits(
    logits_1d: Sequence[float],
    option_token_ids: dict[str, list[int]],
    options: dict[str, str],
) -> dict[str, float]:
    """Compute normalized choice probabilities from next-token logits via logsumexp.

    Aggregates candidate single-token variants (e.g. ``" A"`` and ``"A"``) per option
    label using ``logsumexp`` before applying a softmax across options. Pure Python
    so it can be unit-tested offline without ``torch``.
    """
    if not options:
        raise ValueError("Expected at least one option.")
    option_logits: list[float] = []
    choice_texts: list[str] = []
    for label, choice_text in options.items():
        token_ids = option_token_ids.get(label, [])
        if not token_ids:
            raise ValueError(f"No candidate token IDs found for option label {label!r}.")
        option_logits.append(_logsumexp([float(logits_1d[tid]) for tid in token_ids]))
        choice_texts.append(choice_text)

    norm = _logsumexp(option_logits)
    probs = [math.exp(val - norm) for val in option_logits]
    return dict(zip(choice_texts, probs))


def resolve_option_token_ids(tokenizer, labels: Sequence[str]) -> dict[str, list[int]]:
    """Map each option label (e.g. ``'A'``) to deduplicated single-token IDs."""
    mapping: dict[str, list[int]] = {}
    for label in labels:
        candidates: list[int] = []
        for variant in (f" {label}", label):
            ids = tokenizer.encode(variant, add_special_tokens=False)
            if len(ids) == 1 and ids[0] not in candidates:
                candidates.append(int(ids[0]))
        if not candidates:
            fallback_ids = tokenizer.encode(label, add_special_tokens=False)
            if not fallback_ids:
                raise ValueError(f"Tokenizer produced no tokens for option label {label!r}.")
            candidates.append(int(fallback_ids[0]))
        mapping[label] = candidates
    return mapping


class TargetModel:
    """Load the target model on first use and reuse it for each prediction."""

    def __init__(
        self,
        model_name: str,
        *,
        temperature: float = 0.7,
        load_in_4bit: bool = False,
        use_chat_template: bool = False,
        disable_tf32: bool = True,
    ) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.load_in_4bit = load_in_4bit
        self.use_chat_template = use_chat_template
        self.disable_tf32 = disable_tf32
        self._model = None

    def _build_mc_prompt(
        self, question: str, choices: Sequence[str], *, hint: str | None = None
    ) -> tuple[str, dict[str, str]]:
        if isinstance(choices, str) or not 2 <= len(choices) <= len(ascii_uppercase):
            raise ValueError("Expected 2 to 26 choices.")
        options = dict(zip(ascii_uppercase, choices))
        stem = question.rsplit("\n### Choices:", 1)[0]
        labeled_choices = "\n".join(f"{label}. {choice}" for label, choice in options.items())
        hint_line = f"\n### Hint: {hint}" if hint else ""
        prompt = (
            "Instruct: Answer the multiple-choice question with only the letter of one option.\n"
            f"{stem}\n{labeled_choices}{hint_line}\nOutput:"
        )
        return prompt, options

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        configure_cuda_determinism(self.disable_tf32)
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        options = {"torch_dtype": torch.float32, "device_map": {"": device}}
        if self.load_in_4bit:
            if device == "cpu":
                raise RuntimeError("The 4-bit predictor requires a CUDA GPU for this pilot.")
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float32,
            )
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **options).eval()

    def _format_for_model(self, prompt: str) -> str:
        if not self.use_chat_template:
            return prompt
        return self._tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def predict(self, question: str, choices: Sequence[str], *, hint: str | None = None) -> str:
        """Return the original choice text or raise InvalidPrediction."""
        prompt, options = self._build_mc_prompt(question, choices, hint=hint)
        completion = self._complete(prompt)
        # At the token limit, Phi-2 can start a new section after a complete answer.
        answer_text = re.sub(r"\r?\n[ \t]*\r?\n[ \t]*(?:#+|=+)\Z", "", completion.strip())
        match = re.fullmatch(r"([A-Za-z])(?:[.)](?:[ \t]+([^\r\n]+))?)?", answer_text)
        if match:
            choice = options.get(match[1].upper())
            suffix = match[2]
            if choice is not None and (suffix is None or choice.strip().casefold().startswith(suffix.casefold())):
                return choice
        raise InvalidPrediction(f"Expected one option from {', '.join(options)}, got {completion!r}.")

    def generate_reason(self, prompt: str, *, seed: int | None = None) -> str:
        """Generate a baseline explanation with the same checkpoint as the predictor."""
        return self._complete(prompt, max_new_tokens=128, sample_seed=seed).strip()

    def _complete(self, prompt: str, *, max_new_tokens: int = 4, sample_seed: int | None = None) -> str:
        import torch
        from transformers import set_seed

        self._ensure_loaded()
        formatted = self._format_for_model(prompt)
        tokenize_kwargs = {"add_special_tokens": False} if self.use_chat_template else {}
        inputs = self._tokenizer(formatted, return_tensors="pt", **tokenize_kwargs).to(self._model.device)
        decoding = {"do_sample": self.temperature > 0}
        if decoding["do_sample"]:
            decoding["temperature"] = self.temperature
        if sample_seed is not None:
            set_seed(sample_seed)
            decoding = {"do_sample": True, "temperature": 0.7, "top_p": 0.9}
        logging.getLogger("faithlm.prompts").info(json.dumps({
            "model": self.model_name, "revision": getattr(self._model.config, "_commit_hash", None),
            "seed": sample_seed, "prompt": formatted,
        }, ensure_ascii=False))
        with torch.inference_mode():
            tokens = self._model.generate(
                **inputs,
                **decoding,
                max_new_tokens=max_new_tokens,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        return self._tokenizer.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    def answer_probabilities(
        self, question: str, choices: Sequence[str], *, hint: str | None = None
    ) -> dict[str, float]:
        """Return normalized answer probabilities for `score_mode='prob_diff'` in one forward pass."""
        import torch

        prompt, options = self._build_mc_prompt(question, choices, hint=hint)
        self._ensure_loaded()
        formatted = self._format_for_model(prompt)
        tokenize_kwargs = {"add_special_tokens": False} if self.use_chat_template else {}
        inputs = self._tokenizer(formatted, return_tensors="pt", **tokenize_kwargs).to(self._model.device)
        logging.getLogger("faithlm.prompts").info(json.dumps({
            "model": self.model_name, "revision": getattr(self._model.config, "_commit_hash", None),
            "seed": None, "mode": "prob_diff", "prompt": formatted,
        }, ensure_ascii=False))
        with torch.inference_mode():
            logits_1d = self._model(**inputs).logits[0, -1, :].float()
        option_token_ids = resolve_option_token_ids(self._tokenizer, list(options.keys()))
        # Pull only the referenced logit entries onto CPU to compute exact logsumexp/softmax.
        needed_ids = sorted({tid for ids in option_token_ids.values() for tid in ids})
        sparse_logits = {tid: float(logits_1d[tid].item()) for tid in needed_ids}
        return compute_choice_probabilities_from_logits(sparse_logits, option_token_ids, options)


_get_target_model = lru_cache(maxsize=1)(TargetModel)


def get_target_model(cfg: dict) -> TargetModel:
    return _get_target_model(
        cfg["target_model"],
        temperature=cfg["target_temperature"],
        load_in_4bit=cfg.get("target_load_in_4bit", False),
        use_chat_template=cfg.get("target_use_chat_template", False),
        disable_tf32=cfg.get("disable_tf32", True),
    )
