"""Local Hugging Face predictor for multiple-choice questions."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from functools import lru_cache
from string import ascii_uppercase

CHOICE_PARSER_VERSION = "label-or-choice-prefix-v3"


class InvalidPrediction(ValueError):
    """The completion does not identify exactly one available choice."""


class TargetModel:
    """Load the target model on first use and reuse it for each prediction."""

    def __init__(self, model_name: str, *, temperature: float = 0.7, load_in_4bit: bool = False) -> None:
        self.model_name = model_name
        self.temperature = temperature
        self.load_in_4bit = load_in_4bit
        self._model = None

    def predict(self, question: str, choices: Sequence[str], *, hint: str | None = None) -> str:
        """Return the original choice text or raise InvalidPrediction."""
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
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

        if self._model is None:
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

        inputs = self._tokenizer(prompt, return_tensors="pt").to(self._model.device)
        decoding = {"do_sample": self.temperature > 0}
        if decoding["do_sample"]:
            decoding["temperature"] = self.temperature
        if sample_seed is not None:
            set_seed(sample_seed)
            decoding = {"do_sample": True, "temperature": 0.7, "top_p": 0.9}
        logging.getLogger("faithlm.prompts").info(json.dumps({
            "model": self.model_name, "revision": getattr(self._model.config, "_commit_hash", None),
            "seed": sample_seed, "prompt": prompt,
        }, ensure_ascii=False))
        with torch.inference_mode():
            tokens = self._model.generate(
                **inputs,
                **decoding,
                max_new_tokens=max_new_tokens,
                pad_token_id=self._tokenizer.eos_token_id,
            )
        return self._tokenizer.decode(tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)

    def answer_probabilities(self, question: str, choices: list[str], *, hint: str | None = None) -> dict[str, float]:
        """Return normalized answer probabilities for `score_mode='prob_diff'`."""
        raise NotImplementedError("TargetModel.answer_probabilities() will be implemented at M3.")


_get_target_model = lru_cache(maxsize=1)(TargetModel)


def get_target_model(cfg: dict) -> TargetModel:
    return _get_target_model(
        cfg["target_model"],
        temperature=cfg["target_temperature"],
        load_in_4bit=cfg.get("target_load_in_4bit", False),
    )
