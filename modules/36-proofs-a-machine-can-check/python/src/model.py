"""The local model: Qwen3-4B-Instruct (4-bit) on MLX, sampled in batches.

No API key and no network call: the weights come from the Hugging Face cache
with HF_HUB_OFFLINE=1. Every batch is seeded, so a rerun draws the same text.
"""

from __future__ import annotations

import os
import time

import common
import prompt

os.environ.setdefault("HF_HUB_OFFLINE", "1")

BATCH = 6          # prompts per MLX batch; eight peaked at 4.8 GB of Metal memory in the probe
CACHE_LIMIT = 1 << 30   # bytes MLX may keep in its buffer cache


class Model:
    def __init__(self):
        import mlx.core as mx
        from mlx_lm import load

        mx.set_cache_limit(CACHE_LIMIT)
        self.model, self.tok = load(common.MODEL_ID, revision=common.MODEL_REVISION)
        self.settings = {"model": f"{common.MODEL_ID}@{common.MODEL_REVISION}",
                         "prove": prompt.SAMPLING, "judge": prompt.JUDGE_SAMPLING, "batch": BATCH}
        self.calls = 0
        self.seconds = 0.0

    def generate(self, prompts: list[str], seed: int, sampling: dict | None = None) -> list[dict]:
        """One reply per prompt. Prompts go through the chat template, in batches of BATCH."""
        import mlx.core as mx
        from mlx_lm.generate import batch_generate
        from mlx_lm.sample_utils import make_sampler

        sampling = sampling or prompt.SAMPLING
        sampler = make_sampler(temp=sampling["temp"], top_p=sampling.get("top_p", 0.0),
                               top_k=sampling.get("top_k", 0))
        out = []
        for start in range(0, len(prompts), BATCH):
            chunk = prompts[start:start + BATCH]
            ids = [self.tok.apply_chat_template([{"role": "user", "content": p}],
                                                add_generation_prompt=True) for p in chunk]
            mx.random.seed(seed * 1_000_003 + start)
            t0 = time.perf_counter()
            res = batch_generate(self.model, self.tok, ids, max_tokens=sampling["max_tokens"],
                                 sampler=sampler, return_token_ids=True)
            seconds = time.perf_counter() - t0
            self.calls += len(chunk)
            self.seconds += seconds
            for text, toks in zip(res.texts, res.token_ids):
                out.append({"text": text, "tokens": len(toks),
                            "cut": len(toks) >= sampling["max_tokens"],
                            "gen_seconds": round(seconds / len(chunk), 3)})
        return out
