"""Baseline VLM agent for the Generalist Gaming Agent competition.

Loads Qwen3-VL-8B-Instruct locally via transformers (compatible with both 2x T4
draft sessions and the RTX Pro 6000 submission environment) and uses compact
JSON actions with normalized 0..1000 coordinates.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
from typing import Any

from PIL import Image

from gga.protocol import Action, Observation, ToolSpec, validate

DEFAULT_MODEL_PATH = (
    "/kaggle/input/models/dangkhoa2016/qwen-qwen3-vl-8b-instruct/transformers/default/1"
)
MAX_IMAGE_SIDE = 448
MAX_HISTORY_TURNS = 4
MIN_PROGRAM_LEFT_FOR_SKIP_S = 0.15

SYSTEM_PROMPT = """You are playing a browser game in real time from raw screenshots.
Read the game description, controls, and screenshot carefully, then output ONE JSON object.

Output format (keep "thought" under 12 words):
{"thought":"what you see on screen and next move","tool":"...","params":{...}}

Available tools:
1. click: {"tool":"click","params":{"x":int,"y":int,"button":"left"}} (button optional: left|middle|right)
2. move: {"tool":"move","params":{"x":int,"y":int}}
3. drag: {"tool":"drag","params":{"x":int,"y":int,"x2":int,"y2":int,"hold_ms":int}}
4. scroll: {"tool":"scroll","params":{"x":int,"y":int,"dy":int}} (dy=100 is 1 notch down, -100 is up)
5. press_key: {"tool":"press_key","params":{"key":str,"hold_ms":int}} (hold_ms 50..10000)
6. hold_keys: {"tool":"hold_keys","params":{"keys":[str],"duration_ms":int}}
7. key_down: {"tool":"key_down","params":{"key":str}}
8. key_up: {"tool":"key_up","params":{"key":str}}
9. wait: {"tool":"wait","params":{"duration_ms":int}}
10. sequence: {"tool":"sequence","params":{"steps":[{"keys":[str],"buttons":[str],"x":int,"y":int,"duration_ms":int}]}}
    - Each step lists the COMPLETE set of keys/buttons held in that step (omitted keys/buttons are released).
    - x and y must appear together or not at all. End with {"duration_ms":0} if you want everything released.
11. skip: {"tool":"skip","params":{}}

Rules:
- ALL x, y, x2, y2 coordinates MUST be normalized integers from 0 to 1000 ((0,0)=top-left, (500,500)=center, (1000,1000)=bottom-right).
- Key names: lowercase letters like "w", "a", "s", "d", "r", or named keys like "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown", "Space", "Enter", "Escape", "Shift".
- ONLY press Space/Enter/Play when the screenshot actually shows a title, menu, or game-over screen!
- Once gameplay is active, NEVER repeat start keys—use the movement/aim/action keys from Controls (e.g. Arrow keys, WASD, mouse move/click).
- When starting a game with Space/Enter/click, use a sequence with a 250ms wait step afterward so the next observation sees the game started.
- For real-time movement/action games, prefer `sequence` (around 400-800 ms) or `hold_keys` over tiny 100 ms taps.
- Reply with ONLY valid JSON. No markdown, no extra text."""


def _pick_dtype():
    import torch

    if not torch.cuda.is_available():
        return torch.float32
    major, _ = torch.cuda.get_device_capability(0)
    return torch.bfloat16 if major >= 8 else torch.float16


def _resize_jpeg_to_pil(jpeg_bytes: bytes, max_side: int = MAX_IMAGE_SIDE) -> Image.Image:
    im = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    w, h = im.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)
    return im


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in model output: {text[:160]!r}")
    return json.loads(cleaned[start : end + 1])


def _scale_coord(value: Any, limit: int) -> int:
    v = float(value)
    if v <= 1000:
        px = round(v * (limit - 1) / 1000.0)
    else:
        px = round(v)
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

    if "x" in out and out["x"] is not None:
        out["x"] = _scale_coord(out["x"], width)
    if "y" in out and out["y"] is not None:
        out["y"] = _scale_coord(out["y"], height)
    if "x2" in out and out["x2"] is not None:
        out["x2"] = _scale_coord(out["x2"], width)
    if "y2" in out and out["y2"] is not None:
        out["y2"] = _scale_coord(out["y2"], height)
    return out


class Agent:
    def __init__(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        model_path = os.environ.get("GGA_MODEL_PATH", DEFAULT_MODEL_PATH)
        dtype = _pick_dtype()
        print(f"[Agent] Loading {model_path} with dtype={dtype}...", flush=True)
        t0 = time.monotonic()
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_path,
            dtype=dtype,
            device_map="auto",
        )
        self.model.eval()
        self._torch = torch
        print(f"[Agent] Model loaded in {time.monotonic() - t0:.1f}s on {self.model.device}", flush=True)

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

    def _build_user_text(self, obs: Observation, event: str | None) -> str:
        info = obs.info
        parts = [
            f"Game description: {info.get('description', '')}",
            f"Controls: {info.get('controls', '')}",
            f"Time remaining: {info.get('remaining_s', 0):.1f}s | Viewport: {info.get('width')}x{info.get('height')}",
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
        if self.unchanged_count >= 3:
            parts.append(
                f"Warning: Screen looked identical for {self.unchanged_count} decisions. "
                "Try clicking Start/Play/OK or pressing Space/Enter/R if on a menu or game-over screen, or change direction."
            )
        parts.append("Return ONLY one JSON action.")
        return "\n".join(parts)

    def _infer(self, obs: Observation, event: str | None) -> tuple[str, dict[str, Any], str, str]:
        pil_img = _resize_jpeg_to_pil(obs.image)
        user_text = self._build_user_text(obs, event)
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_img},
                    {"type": "text", "text": user_text},
                ],
            },
        ]
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        with self._torch.inference_mode():
            out_ids = self.model.generate(
                **inputs,
                max_new_tokens=180,
                do_sample=False,
            )
        trimmed = out_ids[0, inputs["input_ids"].shape[1] :]
        raw_text = self.processor.decode(trimmed, skip_special_tokens=True)
        parsed = _extract_json(raw_text)
        thought = str(parsed.get("thought", ""))
        tool = str(parsed["tool"])
        params = parsed.get("params") or {}
        if not isinstance(params, dict):
            raise ValueError(f"params must be a dict, got {type(params).__name__}")
        return tool, params, thought, raw_text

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
            tool, raw_params, thought, raw_text = self._infer(obs, event)
            scaled_params = _scale_params(tool, raw_params, width, height)
            checked_params = validate(tool, scaled_params, width, height)
            latency_s = round(time.monotonic() - t0, 3)
            self.recent_actions.append(f"{tool}({json.dumps(checked_params)})")
            return Action(tool, checked_params, {"latency_s": latency_s, "thought": thought[:120], "raw": raw_text[:300]})
        except Exception as exc:
            latency_s = round(time.monotonic() - t0, 3)
            self.recent_actions.append(f"ERROR:{type(exc).__name__}")
            print(f"[Agent] turn={self.turn} fallback skip: {exc}", flush=True)
            return Action("skip", {}, {"latency_s": latency_s, "error": str(exc)[:300]})
