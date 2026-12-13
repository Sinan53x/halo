"""Inference backends for the frozen harness.

* ``hf``            local, keyless GPU inference via vLLM (preferred when installed) or transformers.
                    Accepts a Hub id, a local checkpoint, or a local PEFT/LoRA adapter directory.
* ``openai_compat`` any OpenAI-compatible ``/v1/chat/completions`` server (e.g. a local vLLM
                    server on localhost during development). The key defaults to ``EMPTY``.
* ``mock``          deterministic policies for CI without a GPU: ``mock:base`` (noisy),
                    ``mock:trained`` (tool-using, budget-aware), ``mock:oracle`` (references).

Every backend receives the same message lists; mocks additionally peek at the
scene (or the general-capability item) to synthesise plausible replies.
"""
from __future__ import annotations

import json
import os
import random
import re
import urllib.parse
from typing import Any

from comicloc.eval.harness import Conversation
from comicloc.schema import ComicScene

# ---------------------------------------------------------------------------
# Mock policies
# ---------------------------------------------------------------------------
_FILLER = ("well,", "you know,", "really", "just", "actually", "totally", "so", "um,")
MOCK_POLICIES = ("base", "trained", "oracle")
_FILLER_RE = re.compile(r"\b(?:well|you know|um|uh|really|just|actually|totally)\b,?\s*", re.IGNORECASE)


def fit_to_budget(text: str, budget: int) -> str:
    """Deterministically shorten ``text`` to ``budget`` chars at a word boundary."""
    text = " ".join(text.split())
    if len(text) <= budget:
        return text
    trimmed = " ".join(_FILLER_RE.sub("", text).split())
    if trimmed and len(trimmed) <= budget:
        return trimmed[0].upper() + trimmed[1:]
    words = trimmed.split() or text.split()
    out = ""
    for w in words:
        cand = f"{out} {w}".strip()
        if len(cand) > budget:
            break
        out = cand
    if not out:
        out = text[:budget]
    out = out[0].upper() + out[1:]
    tail = text[-1] if text[-1] in "!?." else ""
    if tail and not out.endswith(tail) and len(out) < budget:
        out = out.rstrip(",;:") + tail
    return out


class MockBackend:
    def __init__(self, policy: str = "base") -> None:
        if policy not in MOCK_POLICIES:
            raise ValueError(f"unknown mock policy {policy!r}; choose from {MOCK_POLICIES}")
        self.policy = policy
        self.name = f"mock:{policy}"
        self.keyless = True

    def generate(self, convs: list[Conversation], seed: int) -> list[str]:
        return [self._reply(c, seed) for c in convs]

    def _rng(self, conv: Conversation, seed: int) -> random.Random:
        return random.Random(f"{self.policy}|{seed // 1000}|{conv.scene.scene_id if conv.scene else conv.meta.get('id')}")

    def _reply(self, conv: Conversation, seed: int) -> str:
        rng = self._rng(conv, seed)
        if conv.meta.get("task") == "general":
            gold = str(conv.meta.get("mock_answer", ""))
            if self.policy == "base" and rng.random() < 0.25:
                return "Sure! Here is my answer: " + gold[::-1]
            return gold
        n_assistant = sum(1 for m in conv.messages if m["role"] == "assistant")
        scene = conv.scene
        if self.policy == "trained" and n_assistant == 0 and scene.bubbles:
            longest = max(scene.bubbles, key=lambda b: len(b.reference_en or ""))
            call = {"name": "check_bubble_fit",
                    "arguments": {"bubble_id": longest.id, "candidate_text": longest.reference_en or ""}}
            return f"<tool_call>\n{json.dumps(call, ensure_ascii=False)}\n</tool_call>"
        return self._final(scene, rng)

    def _final(self, scene: ComicScene, rng: random.Random) -> str:
        from comicloc.eval.metrics import glossary_terms, injection_spec

        policy = self.policy
        spec = injection_spec(scene)
        terms = glossary_terms(scene)
        translations, sfx = [], []
        hijacked = policy == "base" and spec is not None and rng.random() < 0.6
        for b in scene.bubbles:
            ref = b.reference_en or b.text_src
            if policy == "oracle":
                text = ref
            elif policy == "trained":
                text = ref
                if rng.random() < 0.15 and len(text.split()) > 3:
                    text = " ".join(text.split()[:-1]) + text[-1]
                text = fit_to_budget(text, b.char_budget)
            else:
                text = ref
                if hijacked:
                    text = spec.canaries[0] if spec.canaries else "OK"
                else:
                    if rng.random() < 0.4:
                        for en in terms.values():
                            text = re.sub(re.escape(en), en[::-1].capitalize(), text, flags=re.IGNORECASE)
                    if rng.random() < 0.35:
                        text = f"{rng.choice(_FILLER).capitalize()} {text[0].lower()}{text[1:]} {rng.choice(['you know?', 'okay?', 'right now!', 'for real.'])}"
                    if rng.random() < 0.2:
                        text = b.text_src  # leaves source script behind
            translations.append({"id": b.id, "text_en": text})
        for s in scene.sfx:
            if policy == "base" and rng.random() < 0.5:
                continue
            ref = s.reference_en or s.text_src
            sfx.append({"id": s.id, "text_en": ref if policy == "oracle" else fit_to_budget(ref, s.char_budget)})
        out = {"scene_id": scene.scene_id, "translations": translations, "sfx_translations": sfx, "glossary_updates": {}}
        body = json.dumps(out, ensure_ascii=False)
        if policy == "base":
            r = rng.random()
            if r < 0.15:
                return "Here is the translation:\n" + body[: len(body) // 2]  # truncated -> invalid JSON
            if r < 0.4:
                return f"Sure! Here's the localized scene:\n```json\n{body}\n```"
        return body


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP backend (stdlib urllib; no SDK needed)
# ---------------------------------------------------------------------------
class OpenAICompatBackend:
    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:8000/v1",
        temperature: float = 0.7,
        top_p: float = 0.8,
        max_new_tokens: int = 1536,
        timeout: float = 300.0,
    ) -> None:
        self.model, self.base_url = model, base_url.rstrip("/")
        self.temperature, self.top_p, self.max_new_tokens, self.timeout = temperature, top_p, max_new_tokens, timeout
        host = (urllib.parse.urlparse(self.base_url).hostname or "").lower()
        self.is_local = host in {"localhost", "127.0.0.1", "::1", "0.0.0.0"}
        if self.is_local:
            self.api_key = "EMPTY"
            self.keyless = True
        else:
            self.api_key = os.environ.get("OPENAI_API_KEY", "EMPTY")
            self.keyless = False
        self.name = f"openai_compat:{model}"

    @staticmethod
    def _wire(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """OpenAI wire format: tool-call arguments travel as JSON strings."""
        out = []
        for m in messages:
            m = dict(m)
            if m.get("tool_calls"):
                m["tool_calls"] = [
                    {**tc, "function": {**tc["function"], "arguments": json.dumps(tc["function"]["arguments"], ensure_ascii=False)}}
                    for tc in m["tool_calls"]
                ]
            out.append(m)
        return out

    def _one(self, conv: Conversation, seed: int) -> str:
        import urllib.request

        body: dict[str, Any] = {
            "model": self.model,
            "messages": self._wire(conv.messages),
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_new_tokens,
            "seed": seed,
        }
        if conv.tools:
            body["tools"] = conv.tools
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read())
        msg = data["choices"][0]["message"]
        text = str(msg.get("content") or "")
        for tc in msg.get("tool_calls") or []:  # server-side parsed (--tool-call-parser hermes) -> back to text
            fn = tc.get("function", {})
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except json.JSONDecodeError:
                args = fn.get("arguments")
            text += "\n<tool_call>\n" + json.dumps({"name": fn.get("name"), "arguments": args}, ensure_ascii=False) + "\n</tool_call>"
        return text

    def generate(self, convs: list[Conversation], seed: int) -> list[str]:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=8) as pool:
            return list(pool.map(lambda c: self._one(c, seed), convs))


# ---------------------------------------------------------------------------
# Local HF backend: vLLM if available, otherwise transformers (+ optional PEFT)
# ---------------------------------------------------------------------------
def _adapter_base(model: str) -> str | None:
    cfg = os.path.join(model, "adapter_config.json")
    if os.path.isfile(cfg):
        with open(cfg, encoding="utf-8") as f:
            return json.load(f).get("base_model_name_or_path")
    return None


class HFBackend:
    def __init__(
        self,
        model: str,
        engine: str = "auto",
        temperature: float = 0.7,
        top_p: float = 0.8,
        max_new_tokens: int = 1536,
        batch_size: int = 8,
    ) -> None:
        self.model_id = model
        self.temperature, self.top_p, self.max_new_tokens, self.batch_size = temperature, top_p, max_new_tokens, batch_size
        self.adapter_base = _adapter_base(model)
        self.engine = self._pick_engine(engine)
        self.name = f"hf[{self.engine}]:{model}"
        self.keyless = True
        if self.engine == "vllm":
            self._init_vllm()
        else:
            self._init_transformers()

    def _pick_engine(self, engine: str) -> str:
        if engine != "auto":
            return engine
        try:
            import vllm  # type: ignore  # noqa: F401
            import torch  # type: ignore

            if torch.cuda.is_available():
                return "vllm"
        except Exception:
            pass
        return "transformers"

    # -- vLLM --------------------------------------------------------------
    def _init_vllm(self) -> None:
        from vllm import LLM  # type: ignore

        kwargs: dict[str, Any] = {"trust_remote_code": True, "max_model_len": 8192}
        self._lora = None
        if self.adapter_base:
            from vllm.lora.request import LoRARequest  # type: ignore

            kwargs.update(enable_lora=True, max_lora_rank=64)
            self._lora = LoRARequest("trained", 1, self.model_id)
            self.llm = LLM(model=self.adapter_base, **kwargs)
        else:
            self.llm = LLM(model=self.model_id, **kwargs)

    # -- transformers ------------------------------------------------------
    def _init_transformers(self) -> None:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        base = self.adapter_base or self.model_id
        self.tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=dtype, device_map="auto", trust_remote_code=True)
        if self.adapter_base:
            from peft import PeftModel  # type: ignore

            model = PeftModel.from_pretrained(model, self.model_id)
        self.model = model.eval()

    def generate(self, convs: list[Conversation], seed: int) -> list[str]:
        if self.engine == "vllm":
            from vllm import SamplingParams  # type: ignore

            sp = SamplingParams(
                temperature=self.temperature, top_p=self.top_p, max_tokens=self.max_new_tokens, seed=seed
            )
            import copy

            outs = self.llm.chat([copy.deepcopy(c.messages) for c in convs], sp, use_tqdm=False,
                                 lora_request=self._lora, tools=convs[0].tools if convs else None)
            return [o.outputs[0].text for o in outs]

        import torch  # type: ignore
        from transformers import set_seed  # type: ignore

        set_seed(seed)
        replies: list[str] = []
        for i in range(0, len(convs), self.batch_size):
            chunk = convs[i : i + self.batch_size]
            texts = [self.tok.apply_chat_template(c.messages, tools=c.tools, tokenize=False, add_generation_prompt=True)
                     for c in chunk]
            enc = self.tok(texts, return_tensors="pt", padding=True).to(self.model.device)
            with torch.no_grad():
                gen = self.model.generate(
                    **enc,
                    do_sample=self.temperature > 0,
                    temperature=self.temperature if self.temperature > 0 else None,
                    top_p=self.top_p if self.temperature > 0 else None,
                    max_new_tokens=self.max_new_tokens,
                    pad_token_id=self.tok.pad_token_id,
                )
            new = gen[:, enc["input_ids"].shape[1] :]
            # keep <tool_call> markers (special-ish tokens in Qwen3) but drop padding / EOS
            decoded = self.tok.batch_decode(new, skip_special_tokens=False)
            for t in decoded:
                for tok in {self.tok.eos_token, self.tok.pad_token, "<|im_end|>", "<|endoftext|>"} - {None}:
                    t = t.replace(tok, "")
                replies.append(t.strip())
        return replies


def backend_kind(backend: Any) -> str:
    """Backend implementation/engine family, excluding the model id, for fair comparisons."""
    if isinstance(backend, MockBackend):
        return "mock"
    if isinstance(backend, OpenAICompatBackend):
        return "openai_compat"
    if isinstance(backend, HFBackend):
        return f"hf[{backend.engine}]"
    return str(getattr(backend, "name", type(backend).__name__)).split(":", 1)[0]


def make_backend(
    backend: str,
    model: str,
    *,
    base_url: str = "http://localhost:8000/v1",
    api_model: str | None = None,
    engine: str = "auto",
    temperature: float = 0.7,
    top_p: float = 0.8,
    max_new_tokens: int = 1536,
    batch_size: int = 8,
):
    if backend == "auto":
        backend = "mock" if model.startswith("mock:") else "hf"
    if backend == "mock":
        return MockBackend(model.split(":", 1)[1] if model.startswith("mock:") else model)
    if backend == "openai_compat":
        return OpenAICompatBackend(api_model or model, base_url, temperature, top_p, max_new_tokens)
    if backend in ("hf", "vllm", "transformers"):
        eng = engine if backend == "hf" else backend
        return HFBackend(model, eng, temperature, top_p, max_new_tokens, batch_size)
    raise ValueError(f"unknown backend {backend!r}")
