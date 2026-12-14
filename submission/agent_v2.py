"""V2 VLM agent using a local vLLM server with prefix caching and structured JSON.

Requires a vLLM OpenAI-compatible server listening on http://127.0.0.1:8000/v1
(or GGA_VLLM_URL) serving the configured model (default: qwen3-vl).
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import time
import urllib.request
from typing import Any

from PIL import Image

from gga.protocol import Action, Observation, ToolSpec, validate

DEFAULT_VLLM_URL = "http://127.0.0.1:8000/v1"
DEFAULT_VLLM_MODEL = "qwen3-vl"
MAX_IMAGE_SIDE = 448
MAX_HISTORY_TURNS = 4
MIN_PROGRAM_LEFT_FOR_SKIP_S = 0.15

SYSTEM_PROMPT = """You are playing a real-time browser game from raw screenshots.
Read the game description, controls, and screenshot, then output ONE JSON action.

Tools and required params:
- click: {"x":int,"y":int,"button":"left|middle|right"(opt)}
- move: {"x":int,"y":int}
- drag: {"x":int,"y":int,"x2":int,"y2":int,"hold_ms":int(opt),"button":"left"(opt)}
- scroll: {"x":int,"y":int,"dy":int,"dx":int(opt)} (dy=100 down, -100 up)
- press_key: {"key":str,"hold_ms":int(opt)}
- hold_keys: {"keys":[str],"duration_ms":int}
- key_down: {"key":str}
- key_up: {"key":str}
- wait: {"duration_ms":int,"release_inputs":bool(opt)}
- sequence: {"steps":[{"keys":[str](opt),"buttons":[str](opt),"x":int(opt),"y":int(opt),"duration_ms":int}]}
  Each step is the COMPLETE set of held keys/buttons (omitted keys/buttons are released). End with {"duration_ms":0} to release.
- skip: {}

Rules:
- First set "screen" to "menu", "playing", or "gameover" based ONLY on the screenshot.
- If "screen" is "playing", NEVER press Space/Enter to start—use the gameplay controls (e.g. Arrow keys, WASD, mouse move/click).
- If "screen" is "menu" or "gameover", press Space/Enter/R or click Play/Start/OK as described in Controls (add a 250ms wait step after starting).
- ALL x, y, x2, y2 MUST be normalized integers 0..1000 ((0,0)=top-left, (500,500)=center, (1000,1000)=bottom-right).
- Keys: lowercase letters ("w","a","s","d","r") or named keys ("ArrowLeft","ArrowRight","ArrowUp","ArrowDown","Space","Enter","Escape","Shift").
- For real-time movement, prefer `sequence` (400-800ms) or `hold_keys`.
- Output compact single-line JSON with no extra spaces or newlines."""

ACTION_JSON_SCHEMA: dict[str, Any] = {
    "name": "gga_action",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "screen": {
                "type": "string",
                "enum": ["menu", "playing", "gameover"],
            },
            "tool": {
                "type": "string",
                "enum": [
                    "click",
                    "move",
                    "drag",
                    "scroll",
                    "press_key",
                    "hold_keys",
                    "key_down",
                    "key_up",
                    "wait",
                    "sequence",
                    "skip",
                ],
            },
            "params": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer"},
                    "y": {"type": "integer"},
                    "x2": {"type": "integer"},
                    "y2": {"type": "integer"},
                    "button": {"type": "string", "enum": ["left", "middle", "right"]},
                    "dx": {"type": "integer"},
                    "dy": {"type": "integer"},
                    "key": {"type": "string"},
                    "keys": {"type": "array", "items": {"type": "string"}},
                    "hold_ms": {"type": "integer"},
                    "duration_ms": {"type": "integer"},
                    "release_inputs": {"type": "boolean"},
                    "steps": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "keys": {"type": "array", "items": {"type": "string"}},
                                "buttons": {
                                    "type": "array",
                                    "items": {"type": "string", "enum": ["left", "middle", "right"]},
                                },
                                "x": {"type": "integer"},
                                "y": {"type": "integer"},
                                "duration_ms": {"type": "integer"},
                            },
                            "required": ["duration_ms"],
                            "additionalProperties": False,
                        },
                    },
                },
                "additionalProperties": False,
            },
        },
        "required": ["screen", "tool", "params"],
        "additionalProperties": False,
    },
}


def _encode_resized_jpeg_b64(jpeg_bytes: bytes, max_side: int = MAX_IMAGE_SIDE) -> str:
    im = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    w, h = im.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        raw = buf.getvalue()
    else:
        raw = jpeg_bytes
    return base64.b64encode(raw).decode("ascii")


def _scale_coord(value: Any, limit: int) -> int:
    v = float(value)
    px = round(v * (limit - 1) / 1000.0) if v <= 1000 else round(v)
    return max(0, min(limit - 1, int(px)))


def _scale_params(tool: str, params: dict[str, Any], width: int, height: int) -> dict[str, Any]:
    out = dict(params)
    if tool == "sequence" and isinstance(out.get("steps"), list):
        scaled_steps = []
        for step in out["steps"]:
            if not isinstance(step, dict):
                continue
            s = dict(step)
            if "x" in s and "y" in s and s["x"] is not None and s["y"] is not None:
                s["x"] = _scale_coord(s["x"], width)
                s["y"] = _scale_coord(s["y"], height)
            else:
                s.pop("x", None)
                s.pop("y", None)
            if "duration_ms" not in s and "duration_frames" not in s:
                s["duration_ms"] = 200
            scaled_steps.append(s)
        out["steps"] = scaled_steps
        return out

    for k, limit in (("x", width), ("y", height), ("x2", width), ("y2", height)):
        if k in out and out[k] is not None:
            out[k] = _scale_coord(out[k], limit)
    return out


def _wait_for_vllm(base_url: str, timeout_s: float = 120.0) -> None:
    health_url = base_url.rstrip("/").removesuffix("/v1") + "/health"
    deadline = time.monotonic() + timeout_s
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(health_url, timeout=2.0) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:
            last_err = exc
        time.sleep(1.0)
    raise RuntimeError(f"vLLM server not ready at {health_url} after {timeout_s}s: {last_err}")


class Agent:
    def __init__(self) -> None:
        from openai import OpenAI

        self.base_url = os.environ.get("GGA_VLLM_URL", DEFAULT_VLLM_URL)
        self.model_name = os.environ.get("GGA_VLLM_MODEL", DEFAULT_VLLM_MODEL)
        print(f"[Agent] Connecting to vLLM at {self.base_url} (model={self.model_name})...", flush=True)
        _wait_for_vllm(self.base_url, timeout_s=120.0)
        self.client = OpenAI(base_url=self.base_url, api_key="EMPTY", timeout=30.0)
        print("[Agent] Connected to vLLM.", flush=True)

        self.last_elapsed = float("inf")
        self._reset_game_state()

    def _reset_game_state(self) -> None:
        self.turn = 0
        self.recent_actions: list[str] = []
        self.last_img_hash: str | None = None
        self.unchanged_count = 0

    def _detect_new_or_restarted_game(self, obs: Observation) -> str | None:
        if obs.elapsed_s < self.last_elapsed or (
            obs.elapsed_s == self.last_elapsed and not obs.last_action
        ):
            self._reset_game_state()
            return "new_game"
        dropped = (obs.last_action or {}).get("dropped", [])
        if any(d.get("code") in ("reload", "relaunch") for d in dropped):
            self.unchanged_count = 0
            self.recent_actions.append("GAME_RELOADED_TO_START")
            return "reloaded"
        return None

    def _build_static_brief(self, obs: Observation) -> str:
        info = obs.info
        return (
            f"Game description: {info.get('description', '')}\n"
            f"Controls: {info.get('controls', '')}\n"
            f"Viewport: {info.get('width')}x{info.get('height')}"
        )

    def _build_dynamic_state(self, obs: Observation, event: str | None) -> str:
        parts = [
            f"Time remaining: {obs.info.get('remaining_s', 0):.1f}s",
            f"Currently held: keys={obs.held.get('keys', [])}, buttons={obs.held.get('buttons', [])}, pointer={obs.held.get('pointer')}",
        ]
        if event == "reloaded":
            parts.append("Notice: The game reloaded back to its start screen.")
        if obs.last_action:
            la = obs.last_action
            status = "ok" if la.get("ok", True) else f"REFUSED ({la.get('error')})"
            parts.append(f"Last action ({la.get('tool')}): {status}")
        if self.recent_actions:
            parts.append("Recent moves: " + " -> ".join(self.recent_actions[-MAX_HISTORY_TURNS:]))
        if self.unchanged_count >= 2:
            parts.append(
                f"Warning: Screen identical for {self.unchanged_count} turns. "
                "Try Start/Play/OK/Space/Enter/R if on a menu/game-over, or pick a different direction."
            )
        return "\n".join(parts)

    def _infer(self, obs: Observation, event: str | None) -> tuple[str, str, dict[str, Any], str]:
        b64_img = _encode_resized_jpeg_b64(obs.image)
        # Static brief placed BEFORE the changing image so vLLM prefix-caches system + brief.
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self._build_static_brief(obs)},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                    {"type": "text", "text": self._build_dynamic_state(obs, event)},
                ],
            },
        ]
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            response_format={"type": "json_schema", "json_schema": ACTION_JSON_SCHEMA},
            temperature=0.0,
            max_tokens=85,
        )
        raw_text = resp.choices[0].message.content or ""
        parsed = json.loads(raw_text)
        screen = str(parsed.get("screen", "playing"))
        tool = str(parsed["tool"])
        params = parsed.get("params") or {}
        if not isinstance(params, dict):
            raise ValueError(f"params must be a dict, got {type(params).__name__}")
        return screen, tool, params, raw_text

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        event = self._detect_new_or_restarted_game(obs)
        self.last_elapsed = obs.elapsed_s
        self.turn += 1

        if obs.program_left_s > MIN_PROGRAM_LEFT_FOR_SKIP_S:
            return Action("skip", {}, {"reason": "program_running", "left_s": round(obs.program_left_s, 3)})

        img_hash = hashlib.md5(obs.image).hexdigest()
        if img_hash == self.last_img_hash:
            self.unchanged_count += 1
        else:
            self.unchanged_count = 0
        self.last_img_hash = img_hash

        width = int(obs.info["width"])
        height = int(obs.info["height"])

        t0 = time.monotonic()
        try:
            screen, tool, raw_params, raw_text = self._infer(obs, event)
            scaled_params = _scale_params(tool, raw_params, width, height)
            checked_params = validate(tool, scaled_params, width, height)
            latency_s = round(time.monotonic() - t0, 3)
            self.recent_actions.append(f"[{screen}] {tool}({json.dumps(checked_params)})")
            return Action(tool, checked_params, {"latency_s": latency_s, "screen": screen, "raw": raw_text[:300]})
        except Exception as exc:
            latency_s = round(time.monotonic() - t0, 3)
            self.recent_actions.append(f"ERROR:{type(exc).__name__}")
            print(f"[Agent] turn={self.turn} fallback skip: {exc}", flush=True)
            return Action("skip", {}, {"latency_s": latency_s, "error": str(exc)[:300]})
