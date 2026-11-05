"""
Backends expose one coroutine: complete(prompt, max_tokens, slot) -> CompletionResult.
`llama` talks to llama-server. `fake` simulates latency so the harness runs without a model.
"""
import asyncio
import re
import time
from dataclasses import dataclass

import aiohttp
import numpy as np
import os
CACHE_PROMPT = os.environ.get("AGENTSERVE_CACHE_PROMPT", "1") != "0"


@dataclass
class CompletionResult:
    text: str
    prompt_tokens: int
    gen_tokens: int
    prompt_ms: float
    gen_ms: float
    slot: int
    cached_tokens: int
    truncated: bool
    error: str | None = None


class LlamaBackend:
    def __init__(self, base_url: str = "http://localhost:18080", timeout_s: float = 600):
        self.base = base_url.rstrip("/")
        self._session: aiohttp.ClientSession | None = None
        self._timeout = aiohttp.ClientTimeout(total=timeout_s)

    async def start(self):
        self._session = aiohttp.ClientSession(timeout=self._timeout)

    async def close(self):
        if self._session:
            await self._session.close()

    async def tokenize(self, text: str) -> int:
        async with self._session.post(f"{self.base}/tokenize", json={"content": text}) as r:
            return len((await r.json())["tokens"])

    async def complete(self, prompt: str, max_tokens: int, slot: int) -> CompletionResult:
        body = {
            "prompt": prompt,
            "n_predict": max_tokens,
            "id_slot": slot,
            "cache_prompt": CACHE_PROMPT,  # AGENTSERVE_CACHE_PROMPT=0 disables prefix reuse
            "stream": False,
            "temperature": 0.7,
        }
        try:
            async with self._session.post(f"{self.base}/completion", json=body) as r:
                if r.status != 200:
                    return CompletionResult("", 0, 0, 0, 0, slot, 0, False, f"http {r.status}")
                j = await r.json()
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            return CompletionResult("", 0, 0, 0, 0, slot, 0, False, f"{type(e).__name__}: {e}")
        t = j.get("timings", {})
        # llama-server reports processed and cached prompt tokens separately
        processed = int(t.get("prompt_n", j.get("tokens_evaluated", 0)))
        cached = int(t.get("cache_n", j.get("tokens_cached", 0)))
        return CompletionResult(
            text=j.get("content", ""),
            prompt_tokens=processed + cached,
            gen_tokens=int(t.get("predicted_n", j.get("tokens_predicted", 0))),
            prompt_ms=float(t.get("prompt_ms", 0)),
            gen_ms=float(t.get("predicted_ms", 0)),
            slot=int(j.get("id_slot", slot)),
            cached_tokens=cached,
            truncated=bool(j.get("truncated", False)),
        )

    async def metrics(self) -> dict:
        async with self._session.get(f"{self.base}/metrics") as r:
            text = await r.text()
        out = {}
        for m in re.finditer(r"^(llamacpp:\w+)\s+([\d.e+-]+)", text, re.M):
            out[m.group(1)] = float(m.group(2))
        return out

    async def slots(self) -> list[dict]:
        """Per-slot KV occupancy from /slots: [{id, tokens, processing}]."""
        async with self._session.get(f"{self.base}/slots") as r:
            js = await r.json()
        return [dict(id=int(x["id"]), tokens=int(x.get("n_prompt_tokens", 0)),
                     processing=bool(x.get("is_processing", False))) for x in js]


class FakeBackend:
    """
    Simulates CPU inference: prefill cost per prompt token, decode cost per output token,
    shared across concurrent requests. Prefix cache hit if the same slot saw this prefix.
    """

    def __init__(self, prefill_ms=1.2, decode_ms=25.0, seed=0):
        self.prefill_ms = prefill_ms
        self.decode_ms = decode_ms
        self.rng = np.random.default_rng(seed)
        self.active = 0
        self.slot_prefix: dict[int, str] = {}
        self.kv_tokens: dict[int, int] = {}
        self.processing: set[int] = set()
        self.n_slots = 8

    async def start(self): ...
    async def close(self): ...

    async def tokenize(self, text: str) -> int:
        return max(1, len(text.split()))

    async def complete(self, prompt: str, max_tokens: int, slot: int) -> CompletionResult:
        self.active += 1
        self.processing.add(slot)
        try:
            p = await self.tokenize(prompt)
            cached = 0
            prev = self.slot_prefix.get(slot, "")
            if prev and prompt.startswith(prev):
                cached = await self.tokenize(prev)
            gen = int(min(max_tokens, max(1, self.rng.lognormal(np.log(max_tokens * 0.55), 0.35))))
            slow = 1 + 0.6 * (self.active - 1)
            dur = ((p - cached) * self.prefill_ms + gen * self.decode_ms) * slow / 1000
            await asyncio.sleep(dur)
            self.slot_prefix[slot] = prompt
            self.kv_tokens[slot] = p + gen
            return CompletionResult("x " * gen, p, gen, (p - cached) * self.prefill_ms,
                                    gen * self.decode_ms, slot, cached, gen >= max_tokens)
        finally:
            self.active -= 1
            self.processing.discard(slot)

    async def metrics(self) -> dict:
        return {"llamacpp:requests_processing": float(self.active)}

    async def slots(self) -> list[dict]:
        return [dict(id=i, tokens=self.kv_tokens.get(i, 0), processing=i in self.processing)
                for i in range(self.n_slots)]
