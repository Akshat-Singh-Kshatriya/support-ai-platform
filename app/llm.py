"""LLM backends behind one small interface.

A backend keeps its own conversation. `start` opens it, `step` sends tool results
and returns the model's next move. Set LLM_BACKEND to `local` (default) or `claude`.
"""
import json
import os
import re
import threading
from dataclasses import dataclass, field
from functools import lru_cache

LOCAL_MODEL = os.getenv("LOCAL_MODEL", "Qwen/Qwen3-1.7B")
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-6")

_GPU = threading.Lock()  # one local generation at a time


@dataclass
class Call:
    id: str
    name: str
    args: dict


@dataclass
class Step:
    text: str
    calls: list[Call]
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    raw: str = ""


@lru_cache
def _load_local():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(LOCAL_MODEL)
    model = AutoModelForCausalLM.from_pretrained(LOCAL_MODEL, dtype=dtype).to(device).eval()
    return tok, model


def parse_tool_calls(text: str) -> list[Call]:
    """Read <tool_call>{json}</tool_call> blocks. Malformed calls become `invalid`."""
    calls = []
    for i, m in enumerate(re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", text, re.S)):
        try:
            d = json.loads(m)
            args = d.get("arguments", {})
            args = json.loads(args) if isinstance(args, str) else args
            calls.append(Call(f"call_{i}", str(d["name"]), args if isinstance(args, dict) else {}))
        except (ValueError, KeyError, TypeError):
            calls.append(Call(f"call_{i}", "invalid", {"raw": m.strip()[:300]}))
    return calls


@dataclass
class LocalLLM:
    """A small open model on your own machine. Free, private and repeatable."""
    model: str = LOCAL_MODEL
    messages: list = field(default_factory=list)
    tools: list = field(default_factory=list)

    def start(self, system: str, user: str, tools: list[dict]) -> Step:
        self.tools = [{"type": "function", "function": {
            "name": t["name"], "description": t["description"], "parameters": t["input_schema"]}}
            for t in tools]
        self.messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self._generate()

    def step(self, results: list[tuple[Call, str]]) -> Step:
        self.messages += [{"role": "tool", "content": out} for _, out in results]
        return self._generate()

    def say(self, text: str) -> Step:
        self.messages.append({"role": "user", "content": text})
        return self._generate()

    def _generate(self, max_new_tokens: int = 400) -> Step:
        import torch
        tok, model = _load_local()
        prompt = tok.apply_chat_template(self.messages, tools=self.tools or None, tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
        inputs = tok(prompt, return_tensors="pt").to(model.device)
        with _GPU, torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                 temperature=None, top_p=None, top_k=None,
                                 pad_token_id=tok.eos_token_id)
        new = out[0][inputs["input_ids"].shape[1]:]
        text = tok.decode(new, skip_special_tokens=True).strip()
        self.messages.append({"role": "assistant", "content": text})
        visible = re.sub(r"<tool_call>.*?(</tool_call>|$)", "", text, flags=re.S).strip()
        return Step(visible, parse_tool_calls(text), inputs["input_ids"].shape[1], len(new), raw=text)


@dataclass
class ClaudeLLM:
    """Claude through the official SDK. Needs an API key and is billed per token."""
    model: str = CLAUDE_MODEL
    messages: list = field(default_factory=list)
    system: str = ""
    tools: list = field(default_factory=list)
    price: tuple[float, float] = (4.0, 20.0)  # USD per million input / output tokens, Opus 5.6

    def start(self, system: str, user: str, tools: list[dict]) -> Step:
        self.system, self.tools = system, [{**t, "strict": True} for t in tools]
        self.messages = [{"role": "user", "content": user}]
        return self._send()

    def step(self, results: list[tuple[Call, str]]) -> Step:
        self.messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": c.id, "content": out} for c, out in results]})
        return self._send()

    def say(self, text: str) -> Step:
        self.messages.append({"role": "user", "content": text})
        return self._send()

    def _send(self) -> Step:
        import anthropic
        client = anthropic.Anthropic()
        extra = {"tools": self.tools} if self.tools else {}
        r = client.beta.messages.create(
            model=self.model, max_tokens=16000, system=self.system, messages=self.messages,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"], fallbacks="default", **extra)
        if r.stop_reason not in ("end_turn", "tool_use"):
            raise RuntimeError(f"Claude stopped early: {r.stop_reason}")
        self.messages.append({"role": "assistant", "content": r.content})
        text = "".join(b.text for b in r.content if b.type == "text")
        calls = [Call(b.id, b.name, b.input) for b in r.content if b.type == "tool_use"]
        cost = (r.usage.input_tokens * self.price[0] + r.usage.output_tokens * self.price[1]) / 1e6
        return Step(text, calls, r.usage.input_tokens, r.usage.output_tokens, cost, raw=text)


def get_llm(backend: str | None = None):
    backend = backend or os.getenv("LLM_BACKEND", "local")
    if backend not in ("local", "claude"):
        raise ValueError(f"Unknown LLM_BACKEND: {backend}")
    return LocalLLM() if backend == "local" else ClaudeLLM()
