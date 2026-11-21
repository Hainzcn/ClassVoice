"""LLM provider 统一接口：mock 与真实模型走同一个入口。

契约只有一个方法：

    complete_json(system, user, schema, payload, tag) -> dict

- ``user``   真实模型要读的自然语言提示词；
- ``payload`` 同一份输入的结构化形式，mock provider 直接消费它，
  保证"有 API / 无 API"两条路径的输入契约完全一致；
- ``schema`` 期望的 JSON 结构（由调用方校验，provider 不负责）。

任何网络/解析失败都必须抛 :class:`ProviderError`，让 agent 走降级路径，
**不允许**返回"看起来像结果"的空对象——那会让降级变成静默的假成功。
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from typing import Any, Protocol, runtime_checkable

from .types import ISSUE_TYPES


class ProviderError(RuntimeError):
    """provider 调用失败（网络、鉴权、非 JSON、被截断等）。"""


@runtime_checkable
class LLMProvider(Protocol):
    name: str
    simulated: bool

    def complete_json(
        self,
        *,
        system: str,
        user: str,
        schema: dict,
        payload: dict,
        tag: str = "",
    ) -> dict: ...


# --------------------------------------------------------------------------- #
# mock：纯规则，用于无 API 环境验证代码路径
# --------------------------------------------------------------------------- #
FILLER_PREFIXES = ("嗯", "啊", "呃", "额", "那个", "那么那个")
NARRATION_HINTS = ("旁白", "朗读", "课文", "书中", "作者写道", "下面请听")
DUP_PUNCT = re.compile(r"([，。！？；、])\1+")


class MockProvider:
    """确定性的规则替身。

    **不得把它的输出当作实验结果**：它只实现"能覆盖五个动作"的最小逻辑，
    用来跑通第一轮解析、本地筛选、第二轮应用与回滚的代码路径。
    """

    name = "mock"
    simulated = True

    def __init__(self, min_confidence: float = 0.6, *, split_min_part_s: float = 0.4,
                 split_min_part_chars: int = 2):
        self.min_confidence = float(min_confidence)
        self.split_min_part_s = float(split_min_part_s)
        self.split_min_part_chars = int(split_min_part_chars)
        self.calls: list[str] = []

    # -- 入口 ------------------------------------------------------------- #
    def complete_json(self, *, system, user, schema, payload, tag="") -> dict:
        self.calls.append(tag)
        if payload.get("task") == "second_pass":
            if not any(region.get("primary") for region in payload.get("regions") or []):
                return {"operations": []}
            return {"segments": self._second_pass(payload)}
        return {"segments": self._first_pass(payload), "summary": "mock 规则审查"}

    def complete_json_messages(self, *, messages, schema, payload, tag="") -> dict:
        """兼容顺序修复会话；mock 只按当前 payload 产生确定性结果。"""
        return self.complete_json(system=messages[0]["content"],
                                  user=messages[-1]["content"], schema=schema,
                                  payload=payload, tag=tag)

    # -- 第一轮 ----------------------------------------------------------- #
    def _first_pass(self, payload: dict) -> list[dict]:
        segs = payload.get("segments") or []
        reviewable = set(payload.get("reviewable_segment_ids") or [])
        speakers = [s for s in {seg.get("speaker") for seg in segs} if s]
        out: list[dict] = []
        for seg in segs:
            sid = seg.get("segment_id", "")
            if reviewable and sid not in reviewable:
                continue
            text = str(seg.get("text") or "")
            spk_conf = float(seg.get("speaker_confidence") or 0.0)
            others = [s for s in speakers if s != seg.get("speaker")]

            if seg.get("is_question") and spk_conf < 0.75 and others:
                # 教师提问被判到学生名下：问句 + 声纹不稳 + 存在其他说话人
                out.append(self._issue(sid, ["qa_mismatch"], "high", "relabel",
                                       others[:2], "疑问句但声纹归属偏低，疑为学生作答被并入提问者"))
                continue
            if spk_conf < self.min_confidence and len(text) >= 12:
                out.append(self._issue(sid, ["speaker_conflict"], "medium", "keep",
                                       others[:1], f"声纹归属置信度仅 {spk_conf:.2f}"))
                continue
            if any(h in text for h in NARRATION_HINTS):
                out.append(self._issue(sid, ["narration_or_reading"], "low", "keep",
                                       [], "出现朗读/旁白用词"))
                continue
            if float(seg.get("end", 0)) - float(seg.get("start", 0)) >= 12.0 and "。" in text[:-1]:
                out.append(self._issue(sid, ["segmentation"], "medium", "split",
                                       [], "长句内含句号，疑为两句粘连"))
                continue
            if text.startswith(FILLER_PREFIXES) or DUP_PUNCT.search(text):
                out.append(self._issue(sid, ["low_confidence"], "low", "clean",
                                       [], "开头有语气词或标点重复"))
        return out

    @staticmethod
    def _issue(sid, types, priority, action, candidates, evidence) -> dict:
        return {
            "segment_id": sid,
            "issue_types": [t for t in types if t in ISSUE_TYPES],
            "priority": priority,
            "suggested_action": action,
            "candidate_speakers": list(candidates),
            "evidence": evidence,
        }

    # -- 第二轮 ----------------------------------------------------------- #
    def _second_pass(self, payload: dict) -> list[dict]:
        allowed = set(payload.get("allowed_speakers") or [])
        out: list[dict] = []
        for region in payload.get("regions") or []:
            sid = region.get("primary")
            seg = next((s for s in region.get("segments", []) if s.get("segment_id") == sid), None)
            if seg is None:
                continue
            text = str(seg.get("text") or "")
            types = {t for issue in region.get("issues", []) for t in issue.get("issue_types", [])}
            candidates = [c for issue in region.get("issues", []) for c in issue.get("candidate_speakers", [])]
            candidates = [c for c in dict.fromkeys(candidates) if c in allowed and c != seg.get("speaker")]

            if "segmentation" in types:
                k = self._split_point(seg)
                if k is not None:
                    out.append({"segment_id": sid, "action": "split", "split_word_index": k,
                                "confidence": 0.88, "reason": "长句内句号处存在词级边界"})
                    continue
                out.append({"segment_id": sid, "action": "uncertain", "confidence": 0.40,
                            "reason": "无可用词级边界，保留原始切分"})
                continue
            if candidates and (types & {"speaker_conflict", "qa_mismatch", "cross_role_sentence"}):
                out.append({"segment_id": sid, "action": "relabel", "speaker": candidates[0],
                            "confidence": 0.90, "reason": "语义与候选说话人更一致"})
                continue
            cleaned = self._clean_text(text)
            if cleaned and cleaned != text:
                out.append({"segment_id": sid, "action": "clean", "confidence": 0.92,
                            "original": text, "cleaned": cleaned, "reason": "删除语气词/重复标点"})
                continue
            out.append({"segment_id": sid, "action": "keep", "confidence": 0.70,
                        "reason": "上下文不足以支持修改，保留声学结果"})
        return out

    def _split_point(self, seg: dict) -> int | None:
        words = seg.get("words") or []
        if len(words) < 4:
            return None
        best: tuple[float, int] | None = None
        for k in range(1, len(words)):
            left = float(words[k - 1]["end"]) - float(words[0]["start"])
            right = float(words[-1]["end"]) - float(words[k]["start"])
            if min(left, right) < self.split_min_part_s:
                continue
            if k < self.split_min_part_chars or len(words) - k < self.split_min_part_chars:
                continue
            score = abs(left - right)
            if best is None or score < best[0]:
                best = (score, k)
        return best[1] if best else None

    @staticmethod
    def _clean_text(text: str) -> str:
        out = text
        changed = True
        while changed:
            changed = False
            for p in FILLER_PREFIXES:
                if out.startswith(p) and len(out) > len(p) + 2:
                    out = out[len(p):]
                    changed = True
        out = DUP_PUNCT.sub(r"\1", out)
        return out.strip()


# --------------------------------------------------------------------------- #
# 真实模型：OpenAI 兼容的 chat/completions
# --------------------------------------------------------------------------- #
#: 思考强度档位。``off`` = 一个推理相关字段都不发，行为与接入前完全一致。
REASONING_EFFORTS = ("off", "low", "medium", "high")
#: 各厂商表达"开不开思考、想多久"的字段并不统一，用 style 显式选择映射方式。
#: ``auto`` 按 base_url / model 猜，猜不中按 openai 处理（最常见的网关形态）。
REASONING_STYLES = ("auto", "openai", "deepseek", "qwen", "vllm", "none")
#: qwen 的 thinking_budget 默认档位（tokens）
_BUDGET_PRESETS = {"low": 1024, "medium": 4096, "high": 8192}


def resolve_reasoning_style(style: str, base_url: str, model: str) -> str:
    """把 ``auto`` 解析成具体厂商风格。只做字符串判断，不联网。"""
    style = (style or "auto").strip().lower()
    if style != "auto":
        return style
    haystack = f"{base_url} {model}".lower()
    if "deepseek" in haystack:
        return "deepseek"
    if "dashscope" in haystack or "aliyuncs" in haystack or "qwen" in haystack:
        return "qwen"
    if "vllm" in haystack:
        return "vllm"
    if "api.openai.com" in haystack or re.search(r"\bo[1-9]\b|gpt-5", haystack):
        return "openai"
    return "openai"


class OpenAICompatProvider:
    """OpenAI 兼容接口（OpenAI / DeepSeek / 通义 / vLLM / 各类网关都可用）。

    只依赖标准库 urllib，避免为一次可选的校正引入 SDK。鉴权从环境变量读取，
    密钥不写进配置文件（配置里只写变量名），也不出现在日志与任何产物里。
    """

    simulated = False

    def __init__(self, *, model: str, base_url: str = "https://api.openai.com/v1",
                 api_key_env: str = "OPENAI_API_KEY", temperature: float = 0.0,
                 timeout_s: float = 180.0, name: str = "openai_compatible",
                 reasoning_effort: str = "off", reasoning_style: str = "auto",
                 reasoning_budget_tokens: int = 0, json_mode: bool = True):
        self.name = name
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self.temperature = float(temperature)
        self.timeout_s = float(timeout_s)
        self.reasoning_effort = (reasoning_effort or "off").strip().lower()
        self.reasoning_style = resolve_reasoning_style(
            reasoning_style, self.base_url, model
        )
        self.reasoning_budget_tokens = int(reasoning_budget_tokens or 0)
        self.json_mode = bool(json_mode)

    # -- 请求体 ------------------------------------------------------------- #
    def reasoning_fields(self) -> tuple[dict, bool]:
        """返回 (要并入请求体的推理字段, 是否必须省略 temperature)。

        推理模型（OpenAI o 系 / gpt-5）只接受默认 temperature，传 0 会 400，
        所以一旦开了思考强度就干脆不发该字段——校正任务本来也不需要采样温度。
        """
        effort = self.reasoning_effort
        if effort == "off" or self.reasoning_style == "none":
            return {}, False
        budget = self.reasoning_budget_tokens or _BUDGET_PRESETS.get(effort, 0)

        if self.reasoning_style == "openai":
            return {"reasoning_effort": "high" if effort == "high" else effort}, True
        if self.reasoning_style == "deepseek":
            # DeepSeek 只有开/关，没有档位；强度差异由 prompt 与预算决定
            return {"thinking": {"type": "enabled"}}, False
        if self.reasoning_style == "qwen":
            fields: dict[str, Any] = {"enable_thinking": True}
            if budget > 0:
                fields["thinking_budget"] = int(budget)
            return fields, False
        if self.reasoning_style == "vllm":
            return {"chat_template_kwargs": {"enable_thinking": True}}, False
        return {}, False

    def build_body(self, system: str, user: str, *, messages: list[dict] | None = None) -> dict:
        """组装 /chat/completions 请求体。**不含密钥**，可直接写日志排查。"""
        extra, drop_temperature = self.reasoning_fields()
        body: dict[str, Any] = {"model": self.model}
        if not drop_temperature:
            body["temperature"] = self.temperature
        body["messages"] = messages or [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        if self.json_mode:
            # 部分网关（如 deepseek-reasoner）不接受 response_format，
            # 此时置 semantic.response_format=none，退回"提示词约束 + 文本解析"
            body["response_format"] = {"type": "json_object"}
        body.update(extra)
        return body

    def describe(self) -> dict:
        """可写进产物/日志的自我描述：只有变量名，没有密钥本身。"""
        return {
            "name": self.name,
            "model": self.model,
            "base_url": self.base_url,
            "api_key_env": self.api_key_env,
            "key_present": bool(os.environ.get(self.api_key_env, "").strip()),
            "temperature": None if self.reasoning_fields()[1] else self.temperature,
            "reasoning_style": self.reasoning_style,
            "reasoning_effort": self.reasoning_effort,
            "reasoning_budget_tokens": self.reasoning_budget_tokens,
            "json_mode": self.json_mode,
        }

    def complete_json(self, *, system, user, schema, payload, tag="") -> dict:
        return self._complete_messages(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            payload=payload,
        )

    def complete_json_messages(self, *, messages, schema, payload, tag="") -> dict:
        return self._complete_messages(messages, payload=payload)

    def _complete_messages(self, messages: list[dict], *, payload: dict) -> dict:
        key = os.environ.get(self.api_key_env, "").strip()
        if not key:
            raise ProviderError(f"缺少环境变量 {self.api_key_env}，无法调用 {self.name}")
        body = self.build_body(messages[0]["content"], messages[-1]["content"], messages=messages)
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise ProviderError(f"{self.name} 调用失败: {exc}") from exc

        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ProviderError(f"{self.name} 返回非 JSON: {raw[:200]}") from exc
        content = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
        return _parse_json_content(content, self.name)


def _parse_json_content(content: str, name: str) -> dict:
    """容忍 ```json 围栏与前后废话，但不容忍结构错误（交给 schema 校验）。"""
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                payload = json.loads(text[start:end + 1])
            except json.JSONDecodeError as exc:
                raise ProviderError(f"{name} 输出无法解析为 JSON: {text[:200]}") from exc
        else:
            raise ProviderError(f"{name} 输出无法解析为 JSON: {text[:200]}")
    if not isinstance(payload, dict):
        raise ProviderError(f"{name} 输出顶层必须是对象，实际为 {type(payload).__name__}")
    return payload


CUSTOM_PROVIDERS: dict[str, Any] = {}


def register_provider(name: str, factory) -> None:
    """允许外部（脚本、测试）注册自定义 provider，无需改本文件。"""
    CUSTOM_PROVIDERS[name] = factory


def get_provider(cfg, *, min_confidence: float = 0.6) -> LLMProvider:
    """按配置构造 provider。未知/未配置名字直接抛错，不静默降级。"""
    name = str(cfg.get_path("semantic.provider", "mock") or "mock")
    if name in CUSTOM_PROVIDERS:
        return CUSTOM_PROVIDERS[name](cfg)
    if name == "mock":
        return MockProvider(
            min_confidence,
            split_min_part_s=float(cfg.get_path("semantic.split_min_part_s", 0.4)),
            split_min_part_chars=int(cfg.get_path("semantic.split_min_part_chars", 2)),
        )
    if name in ("openai", "openai_compatible"):
        return OpenAICompatProvider(
            model=str(cfg.get_path("semantic.model", "gpt-4o-mini")),
            base_url=str(cfg.get_path("semantic.base_url", "https://api.openai.com/v1")),
            api_key_env=str(cfg.get_path("semantic.api_key_env", "OPENAI_API_KEY")),
            temperature=float(cfg.get_path("semantic.temperature", 0.0)),
            timeout_s=max(
                float(cfg.get_path("semantic.timeout_s", 180.0)),
                300.0 if str(cfg.get_path("semantic.reasoning_effort", "off")) != "off" else 0.0,
                420.0 if str(cfg.get_path("semantic.correction_strength", "balanced")) == "maximal" else 0.0,
            ),
            name=name,
            reasoning_effort=str(cfg.get_path("semantic.reasoning_effort", "off")),
            reasoning_style=str(cfg.get_path("semantic.reasoning_style", "auto")),
            reasoning_budget_tokens=int(cfg.get_path("semantic.reasoning_budget_tokens", 0)),
            json_mode=str(cfg.get_path("semantic.response_format", "json_object")) != "none",
        )
    raise ProviderError(f"未知的 semantic.provider={name!r}")
