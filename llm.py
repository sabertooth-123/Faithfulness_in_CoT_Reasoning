# llm.py
from __future__ import annotations

import gc
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


@dataclass
class LLMResponse:
    text: str
    stop_reason: str
    model: str


class LocalLLM:
    """Loads one Qwen2.5-Instruct checkpoint at a time, 4-bit quantized for 8GB VRAM."""

    def __init__(self, model_name: str, max_new_tokens: int = 512, temperature: float = 0.0) -> None:
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.do_sample = temperature > 0.0

        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quant_config,
            device_map={"": 0},
        )

    def generate(
        self,
        prompt: str,
        stop_sequences: list[str] | None = None,
        prefill: str = "",
        temperature: float | None = None,
    ) -> LLMResponse:
        """Generate a continuation for `prompt`, optionally continuing from `prefill`.

        Builds the chat-templated prompt with generation markers, then appends `prefill`
        as raw text before tokenizing — the model just keeps writing from there. This is
        how truncated/corrupted/paraphrased CoTs get fed back in for later steps.
        """
        temp = self.temperature if temperature is None else temperature
        do_sample = temp > 0.0

        chat_prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        full_input = chat_prompt + prefill
        inputs = self.tokenizer(full_input, return_tensors="pt").to(self.model.device)

        gen_kwargs = dict(
            max_new_tokens=self.max_new_tokens,
            do_sample=do_sample,
            temperature=temp if do_sample else None,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        if stop_sequences:
            gen_kwargs["stop_strings"] = stop_sequences
            gen_kwargs["tokenizer"] = self.tokenizer

        output_ids = self.model.generate(**inputs, **gen_kwargs)
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        completion = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

        stopped_on_string = bool(stop_sequences) and any(s in completion for s in stop_sequences)
        return LLMResponse(
            text=prefill + completion,
            stop_reason="stop_string" if stopped_on_string else "length_or_eos",
            model=self.model_name,
        )

    def unload(self) -> None:
        """Free VRAM before loading the next size — 8GB can't hold more than one at once."""
        del self.model
        gc.collect()
        torch.cuda.empty_cache()