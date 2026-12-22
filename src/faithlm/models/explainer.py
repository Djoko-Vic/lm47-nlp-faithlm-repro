"""Local Qwen3 wrapper for explanations and contrary hints."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from functools import lru_cache
from typing import Any


def get_api_key(env_var: str) -> str:
    """Read an API key from an environment variable without logging its value."""
    value = os.environ.get(env_var, "").strip()
    if not value:
        raise EnvironmentError(
            f"Required environment variable {env_var!r} is not set. "
            "Export it in your shell or .env (never pass via CLI args)."
        )
    return value


class ExplainerModel:
    """Load a Qwen3 checkpoint once in NF4 and generate with thinking disabled."""

    def __init__(
        self,
        model_name: str,
        *,
        temperature: float = 0.9,
        top_p: float = 0.9,
    ) -> None:
        self.model_name = model_name
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self._model = None

    def generate(self, prompt: str, *, max_new_tokens: int = 512, seed: int = 42) -> str:
        """Generate a completion string from the configured explainer LLM."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed

        if self._model is None:
            if not torch.cuda.is_available():
                raise RuntimeError("The 4-bit Qwen3 explainer requires a CUDA GPU for this pilot.")
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map={"": "cuda:0"},
                torch_dtype=torch.float16,
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                ),
            ).eval()

        text = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        inputs = self._tokenizer(text, return_tensors="pt", add_special_tokens=False).to(self._model.device)
        decoding = {"do_sample": self.temperature > 0}
        if decoding["do_sample"]:
            decoding.update(temperature=self.temperature, top_p=self.top_p)
        set_seed(seed)
        logging.getLogger("faithlm.prompts").info(json.dumps({
            "model": self.model_name, "revision": getattr(self._model.config, "_commit_hash", None),
            "seed": seed, "prompt": text,
        }, ensure_ascii=False))
        with torch.inference_mode():
            tokens = self._model.generate(**inputs, **decoding, max_new_tokens=max_new_tokens)
        completion = self._tokenizer.decode(
            tokens[0, inputs.input_ids.shape[1]:], skip_special_tokens=True
        ).strip()
        if not completion:
            raise RuntimeError(f"{self.model_name} returned an empty completion.")
        return completion


_get_explainer_model = lru_cache(maxsize=2)(ExplainerModel)


def generate_text(prompt: str, cfg: dict[str, Any], *, for_hint: bool = False) -> str:
    model_key = "hint_model" if for_hint and cfg["separate_hint_model"] else "explainer_model"
    model = _get_explainer_model(
        cfg[model_key], temperature=cfg["explainer_temperature"], top_p=cfg["explainer_top_p"]
    )
    coordinates = f"{cfg['seed']}:{cfg.get('_sample_idx', 0)}:{cfg.get('_step', 0)}:{for_hint}"
    seed = int.from_bytes(hashlib.sha256(coordinates.encode()).digest()[:4], "big")
    return model.generate(prompt, max_new_tokens=96 if for_hint else 128, seed=seed)
