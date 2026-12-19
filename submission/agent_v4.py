"""V4 VLM agent: builds on V3 with per-tool strict JSON schema (anyOf),
post-generation parameter sanitization, and higher max_tokens (256) with
truncation detection so valid multi-step sequences are not silently skipped.
"""
from __future__ import annotations

import base64
import io
import json
import os
import time
import urllib.request
from typing import Any

from PIL import Image, ImageDraw

from gga.protocol import Action, Observation, ToolSpec, validate

DEFAULT_VLLM_URL = "http://127.0.0.1:8000/v1"
DEFAULT_VLLM_MODEL = "qwen3-vl"
MAX_IMAGE_SIDE_REALTIME = 480
MAX_IMAGE_SIDE_DETAIL = 768
MAX_HISTORY_TURNS = 4
MIN_PROGRAM_LEFT_FOR_SKIP_S = 0.15
MOTION_MAX_EMA_S = 0.50
MOTION_CELL_DELTA = 6
MOTION_CELLS_MIN = 2
MOTION_CELLS_MAX = 2500
STUCK_CELL_DELTA = 8
STUCK_MIN_CHANGED = 2
BAN_CLEAR_MIN_CHANGED = 12
MAX_OUTPUT_TOKENS = 256
MAX_SEQ_STEPS = 8

SYSTEM_PROMPT = """You are playing a browser game from raw screenshots with a 0..1000 coordinate grid overlay (red crosshair = your last pointer action).
Read Description, Controls, and the screenshot carefully, then output ONE compact single-line JSON action.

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
- If asked for "pacing", pick "realtime" for action/racing/shooting/dodging/platformer games or "turn_based" for turn-based/puzzle/board/slow strategy games.
- If "screen" is "menu" or "gameover": follow Controls strictly (press Space/Enter/R if it says key; click the exact Play/OK button using the 0..1000 grid if it says click).
- If "screen" is "playing": NEVER press start/restart keys unless Controls uses them in gameplay.
  - For shooters/action games with movement + aiming/firing: use `sequence` combining `keys` (`w`/`a`/`s`/`d` to dodge) + `buttons:["left"]` + updated `x,y` aimed directly at the nearest target (400-600ms) instead of single `click`s.
  - For turn-based grid games: plan 1-3 safe steps toward items/goals and avoid walls.
  - NEVER repeat any action listed in BANNED.
- ALL x, y, x2, y2 MUST be normalized integers 0..1000 matching the grid lines drawn on the image.
- Keys: lowercase letters ("w","a","s","d","r") or named keys ("ArrowLeft","ArrowRight","ArrowUp","ArrowDown","Space","Enter","Escape","Shift").
- Output compact single-line JSON with no extra spaces or newlines."""

_INT = {"type": "integer"}
_STR = {"type": "string"}
_BTN = {"type": "string", "enum": ["left", "middle", "right"]}

_SEQ_STEP_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "keys": {"type": "array", "items": _STR, "maxItems": 8},
        "buttons": {"type": "array", "items": _BTN, "maxItems": 3},
        "x": _INT,
        "y": _INT,
        "duration_ms": _INT,
    },
    "required": ["duration_ms"],
    "additionalProperties": False,
}

_ALLOWED_PARAMS: dict[str, set[str]] = {
    "click": {"x", "y", "button"},
    "move": {"x", "y"},
    "drag": {"x", "y", "x2", "y2", "hold_ms", "button"},
    "scroll": {"x", "y", "dx", "dy"},
    "press_key": {"key", "hold_ms"},
    "hold_keys": {"keys", "duration_ms"},
    "key_down": {"key"},
    "key_up": {"key"},
    "wait": {"duration_ms", "release_inputs"},
    "sequence": {"steps"},
    "skip": set(),
}

_ALLOWED_SEQ_STEP_KEYS = {"keys", "buttons", "x", "y", "duration_ms", "duration_frames"}


def _tool_variant(
    tool_name: str,
    props: dict[str, Any],
    required: list[str],
    turn1: bool,
) -> dict[str, Any]:
    obj_props: dict[str, Any] = {}
    obj_req: list[str] = []
    if turn1:
        obj_props["pacing"] = {"type": "string", "enum": ["realtime", "turn_based"]}
        obj_req.append("pacing")
    obj_props["screen"] = {"type": "string", "enum": ["menu", "playing", "gameover"]}
    obj_props["tool"] = {"type": "string", "enum": [tool_name]}
    obj_props["params"] = {
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": False,
    }
    obj_req.extend(["screen", "tool", "params"])
    return {
        "type": "object",
        "properties": obj_props,
        "required": obj_req,
        "additionalProperties": False,
    }


def _build_action_schema(name: str, turn1: bool) -> dict[str, Any]:
    variants = [
        _tool_variant("click", {"x": _INT, "y": _INT, "button": _BTN}, ["x", "y"], turn1),
        _tool_variant("move", {"x": _INT, "y": _INT}, ["x", "y"], turn1),
        _tool_variant(
            "drag",
            {"x": _INT, "y": _INT, "x2": _INT, "y2": _INT, "hold_ms": _INT, "button": _BTN},
            ["x", "y", "x2", "y2"],
            turn1,
        ),
        _tool_variant("scroll", {"x": _INT, "y": _INT, "dy": _INT, "dx": _INT}, ["x", "y", "dy"], turn1),
        _tool_variant("press_key", {"key": _STR, "hold_ms": _INT}, ["key"], turn1),
        _tool_variant(
            "hold_keys",
            {"keys": {"type": "array", "items": _STR, "minItems": 1}, "duration_ms": _INT},
            ["keys", "duration_ms"],
            turn1,
        ),
        _tool_variant("key_down", {"key": _STR}, ["key"], turn1),
        _tool_variant("key_up", {"key": _STR}, ["key"], turn1),
        _tool_variant("wait", {"duration_ms": _INT, "release_inputs": {"type": "boolean"}}, ["duration_ms"], turn1),
        _tool_variant(
            "sequence",
            {"steps": {"type": "array", "items": _SEQ_STEP_SCHEMA, "minItems": 1, "maxItems": MAX_SEQ_STEPS}},
            ["steps"],
            turn1,
        ),
        _tool_variant("skip", {}, [], turn1),
    ]
    return {
        "name": name,
        "strict": True,
        "schema": {"anyOf": variants},
    }


ACTION_JSON_SCHEMA: dict[str, Any] = _build_action_schema("gga_action", turn1=False)
ACTION_JSON_SCHEMA_TURN1: dict[str, Any] = _build_action_schema("gga_action_turn1", turn1=True)


def _clamp_int(value: Any, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(round(float(value)))))


def _sanitize_params(tool: str, raw_params: dict[str, Any]) -> dict[str, Any]:
    """Filter stray/null keys and clamp out-of-range numeric values before validation."""
    allowed = _ALLOWED_PARAMS.get(tool, set())
    out = {k: v for k, v in raw_params.items() if k in allowed and v is not None}

    if "hold_ms" in out:
        out["hold_ms"] = _clamp_int(out["hold_ms"], 1, 10000)
    if "duration_ms" in out:
        out["duration_ms"] = _clamp_int(out["duration_ms"], 1, 10000)
    if "dx" in out:
        out["dx"] = _clamp_int(out["dx"], -3000, 3000)
    if "dy" in out:
        out["dy"] = _clamp_int(out["dy"], -3000, 3000)
    if tool == "scroll" and out.get("dx", 0) == 0 and out.get("dy", 0) == 0:
        out["dy"] = 100
    if tool == "sequence" and isinstance(out.get("steps"), list):
        clean_steps: list[dict[str, Any]] = []
        for step in out["steps"][:MAX_SEQ_STEPS]:
            if not isinstance(step, dict):
                continue
            s = {k: v for k, v in step.items() if k in _ALLOWED_SEQ_STEP_KEYS and v is not None}
            if not ("x" in s and "y" in s):
                s.pop("x", None)
                s.pop("y", None)
            if "duration_ms" in s and "duration_frames" in s:
                s.pop("duration_frames", None)
            if "duration_ms" in s:
                s["duration_ms"] = _clamp_int(s["duration_ms"], 0, 10000)
            elif "duration_frames" in s:
                s["duration_frames"] = _clamp_int(s["duration_frames"], 0, 200)
            else:
                s["duration_ms"] = 200
            clean_steps.append(s)
        out["steps"] = clean_steps
    return out


def _thumb64(jpeg_bytes: bytes) -> bytes:
    return Image.open(io.BytesIO(jpeg_bytes)).convert("L").resize((64, 64), Image.Resampling.BILINEAR).tobytes()


def _mad(a: bytes, b: bytes) -> float:
    return sum(abs(x - y) for x, y in zip(a, b)) / len(a)


def _changed_cells(a: bytes, b: bytes, delta: int = STUCK_CELL_DELTA) -> int:
    return sum(1 for x, y in zip(a, b) if abs(x - y) >= delta)


def _pick_motion_jpeg(
    obs: Observation,
    game_pacing: str | None,
    ema_latency_s: float | None,
    curr_thumb: bytes | None = None,
) -> bytes | None:
    if game_pacing != "realtime":
        return None
    if ema_latency_s is None or ema_latency_s > MOTION_MAX_EMA_S:
        return None
    prev_jpeg = (
        obs.history[-1][1]
        if obs.history
        else (obs.frames[0][1] if len(obs.frames) >= 2 else None)
    )
    if prev_jpeg is None or prev_jpeg == obs.image:
        return None
    c_thumb = curr_thumb if curr_thumb is not None else _thumb64(obs.image)
    changed = _changed_cells(_thumb64(prev_jpeg), c_thumb, delta=MOTION_CELL_DELTA)
    if not (MOTION_CELLS_MIN <= changed <= MOTION_CELLS_MAX):
        return None
    return prev_jpeg


def _draw_grid_and_marker(im: Image.Image, last_xy: tuple[int, int] | None) -> Image.Image:
    """Draw a faint 0..1000 coordinate grid and optional red crosshair on a copy."""
    out = im.copy()
    w, h = out.size
    draw = ImageDraw.Draw(out)

    for tick in (200, 400, 600, 800):
        gx = round(tick * (w - 1) / 1000.0)
        gy = round(tick * (h - 1) / 1000.0)
        draw.line([(gx, 0), (gx, h - 1)], fill=(180, 180, 180), width=1)
        draw.line([(0, gy), (w - 1, gy)], fill=(180, 180, 180), width=1)
        draw.text((gx + 3, 2), str(tick), fill=(255, 255, 0))
        draw.text((2, gy + 2), str(tick), fill=(255, 255, 0))

    if last_xy is not None:
        lx = round(last_xy[0] * (w - 1) / 1000.0)
        ly = round(last_xy[1] * (h - 1) / 1000.0)
        r = max(6, min(w, h) // 60)
        draw.ellipse([(lx - r, ly - r), (lx + r, ly + r)], outline=(255, 40, 40), width=2)
        draw.line([(lx - r - 3, ly), (lx + r + 3, ly)], fill=(255, 40, 40), width=2)
        draw.line([(lx, ly - r - 3), (lx, ly + r + 3)], fill=(255, 40, 40), width=2)
    return out


def _encode_resized_jpeg_b64(
    jpeg_bytes: bytes,
    max_side: int,
    draw_overlay: bool = False,
    last_xy: tuple[int, int] | None = None,
) -> str:
    im = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    w, h = im.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        im = im.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)
    if draw_overlay:
        im = _draw_grid_and_marker(im, last_xy)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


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


def _extract_last_xy(tool: str, raw_params: dict[str, Any]) -> tuple[int, int] | None:
    if tool == "sequence" and isinstance(raw_params.get("steps"), list):
        for step in reversed(raw_params["steps"]):
            if isinstance(step, dict) and step.get("x") is not None and step.get("y") is not None:
                return (int(step["x"]), int(step["y"]))
        return None
    if raw_params.get("x") is not None and raw_params.get("y") is not None:
        return (int(raw_params["x"]), int(raw_params["y"]))
    return None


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

        self.ema_latency_s: float | None = None
        self.last_elapsed = float("inf")
        self._reset_game_state()

    def _reset_game_state(self) -> None:
        self.turn = 0
        self.game_pacing: str | None = None
        self.last_screen: str | None = None
        self.active_program_total_s: float | None = 0.0
        self.recent_actions: list[str] = []
        self.banned_actions: list[str] = []
        self.last_decision_thumb: bytes | None = None
        self.last_sent_tool: str | None = None
        self.last_sent_summary: str | None = None
        self.last_pointer_norm: tuple[int, int] | None = None
        self.unchanged_count = 0

    def _detect_new_or_restarted_game(self, obs: Observation) -> str | None:
        if obs.elapsed_s < self.last_elapsed or (
            obs.elapsed_s == self.last_elapsed and not obs.last_action
        ):
            self._reset_game_state()
            return "new_game"
        dropped = (obs.last_action or {}).get("dropped", [])
        if any(d.get("code") in ("reload", "relaunch") for d in dropped):
            self.last_decision_thumb = None
            self.last_pointer_norm = None
            self.banned_actions.clear()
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

    def _should_show_crosshair(self) -> bool:
        return (
            self.last_pointer_norm is not None
            and (self.unchanged_count >= 1 or self.last_screen != "playing")
        )

    def _build_dynamic_state(self, obs: Observation, event: str | None) -> str:
        parts = [
            f"Time remaining: {obs.info.get('remaining_s', 0):.1f}s | Pacing: {self.game_pacing or 'unknown'}",
            f"Currently held: keys={obs.held.get('keys', [])}, buttons={obs.held.get('buttons', [])}, pointer={obs.held.get('pointer')}",
        ]
        if self._should_show_crosshair():
            parts.append(
                f"Red crosshair = last pointer at ({self.last_pointer_norm[0]}, {self.last_pointer_norm[1]})."
            )
        if event == "reloaded":
            parts.append("Notice: The game reloaded back to its start screen.")
        if obs.last_action:
            la = obs.last_action
            status = "ok" if la.get("ok", True) else f"REFUSED ({la.get('error')})"
            parts.append(f"Last action ({la.get('tool')}): {status}")
        if self.recent_actions:
            parts.append("Recent moves: " + " -> ".join(self.recent_actions[-MAX_HISTORY_TURNS:]))
        if self.banned_actions:
            parts.append(
                "BANNED (produced no change — do NOT repeat): " + "; ".join(self.banned_actions[-4:])
            )
        if self.unchanged_count >= 2:
            parts.append(
                f"Warning: Screen unchanged across {self.unchanged_count} moves. "
                "Pick a different coordinate (use the yellow 0..1000 grid), different key, or press Space/Enter/R if on menu/gameover."
            )
        return "\n".join(parts)

    def _infer(
        self, obs: Observation, event: str | None, curr_thumb: bytes | None = None
    ) -> tuple[str | None, str, str, dict[str, Any], bool, str]:
        use_detail = self.game_pacing != "realtime" or self.last_screen != "playing"
        max_side = MAX_IMAGE_SIDE_DETAIL if use_detail else MAX_IMAGE_SIDE_REALTIME

        content: list[dict[str, Any]] = [
            {"type": "text", "text": self._build_static_brief(obs)},
        ]
        prev_jpeg = _pick_motion_jpeg(obs, self.game_pacing, self.ema_latency_s, curr_thumb)
        used_motion = prev_jpeg is not None
        if prev_jpeg is not None:
            prev_b64 = _encode_resized_jpeg_b64(prev_jpeg, max_side=MAX_IMAGE_SIDE_REALTIME, draw_overlay=False)
            content.append({"type": "text", "text": "Previous frame (~200ms ago, for motion direction):"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{prev_b64}"}})
            content.append({"type": "text", "text": "Current frame (NOW - aim/act on this frame):"})
        curr_b64 = _encode_resized_jpeg_b64(
            obs.image,
            max_side=max_side,
            draw_overlay=True,
            last_xy=self.last_pointer_norm if self._should_show_crosshair() else None,
        )
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{curr_b64}"}})
        content.append({"type": "text", "text": self._build_dynamic_state(obs, event)})

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": content},
        ]
        schema = ACTION_JSON_SCHEMA_TURN1 if self.game_pacing is None else ACTION_JSON_SCHEMA
        resp = self.client.chat.completions.create(
            model=self.model_name,
            messages=messages,
            response_format={"type": "json_schema", "json_schema": schema},
            temperature=0.0,
            max_tokens=MAX_OUTPUT_TOKENS,
        )
        choice = resp.choices[0]
        raw_text = choice.message.content or ""
        if choice.finish_reason == "length":
            raise ValueError(f"truncated JSON at max_tokens={MAX_OUTPUT_TOKENS}: {raw_text[:120]}")
        parsed = json.loads(raw_text)
        pacing = parsed.get("pacing")
        screen = str(parsed.get("screen", "playing"))
        tool = str(parsed["tool"])
        params = parsed.get("params") or {}
        if not isinstance(params, dict):
            raise ValueError(f"params must be a dict, got {type(params).__name__}")
        return (str(pacing) if pacing in ("realtime", "turn_based") else None), screen, tool, params, used_motion, raw_text

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        event = self._detect_new_or_restarted_game(obs)
        self.last_elapsed = obs.elapsed_s
        self.turn += 1

        if self.active_program_total_s is None:
            self.active_program_total_s = obs.program_left_s

        curr_thumb = _thumb64(obs.image)

        if (
            self.game_pacing == "turn_based"
            and obs.program_left_s == 0.0
            and not obs.held.get("keys")
            and not obs.held.get("buttons")
            and len(obs.frames) >= 2
            and _mad(_thumb64(obs.frames[0][1]), curr_thumb) > 3.0
        ):
            self.game_pacing = "realtime"

        if obs.program_left_s > 0.0:
            if self.game_pacing == "turn_based" or self.ema_latency_s is None:
                lead_s = MIN_PROGRAM_LEFT_FOR_SKIP_S
            else:
                lead_s = min(0.85, max(MIN_PROGRAM_LEFT_FOR_SKIP_S, self.ema_latency_s * 0.85))
                if self.active_program_total_s > 0.0:
                    lead_s = min(lead_s, self.active_program_total_s * 0.55)
            if obs.program_left_s > lead_s:
                return Action(
                    "skip",
                    {},
                    {
                        "reason": "program_running",
                        "left_s": round(obs.program_left_s, 3),
                        "lead_s": round(lead_s, 3),
                    },
                )

        last_ok = (obs.last_action or {}).get("ok", True)
        last_dropped = bool((obs.last_action or {}).get("dropped"))
        changed_cells = (
            _changed_cells(self.last_decision_thumb, curr_thumb)
            if self.last_decision_thumb is not None
            else STUCK_MIN_CHANGED
        )
        if (
            self.last_decision_thumb is not None
            and last_ok
            and not last_dropped
            and self.last_sent_tool not in (None, "wait", "skip", "move")
            and changed_cells < STUCK_MIN_CHANGED
        ):
            self.unchanged_count += 1
            if self.last_sent_summary and self.last_sent_summary not in self.banned_actions:
                self.banned_actions.append(self.last_sent_summary)
        else:
            self.unchanged_count = 0
            # Only clear bans on a real visual change from a non-banned action (ignores fading error toasts).
            if (
                changed_cells >= BAN_CLEAR_MIN_CHANGED
                and self.last_sent_summary not in self.banned_actions
            ):
                self.banned_actions.clear()
        self.last_decision_thumb = curr_thumb

        width = int(obs.info["width"])
        height = int(obs.info["height"])

        t0 = time.monotonic()
        try:
            pacing, screen, tool, raw_params, used_motion, raw_text = self._infer(obs, event, curr_thumb)
            if pacing is not None:
                self.game_pacing = pacing
            clean_params = _sanitize_params(tool, raw_params)
            scaled_params = _scale_params(tool, clean_params, width, height)
            checked_params = validate(tool, scaled_params, width, height)
            latency_s = round(time.monotonic() - t0, 3)

            total_call_s = latency_s + 0.04
            if self.turn > 1:
                sample = min(total_call_s, 3.0)
                if self.ema_latency_s is None:
                    self.ema_latency_s = sample
                else:
                    self.ema_latency_s = 0.7 * self.ema_latency_s + 0.3 * sample
            if tool != "skip":
                self.active_program_total_s = None

            is_playing = screen == "playing"
            was_playing = self.last_screen == "playing"
            if self.last_screen is not None and is_playing != was_playing:
                self.recent_actions.clear()
                self.banned_actions.clear()
            self.last_screen = screen

            xy = _extract_last_xy(tool, clean_params)
            if xy is not None:
                self.last_pointer_norm = xy

            raw_summary = f"{tool}({json.dumps(clean_params)})"
            self.last_sent_tool = tool
            self.last_sent_summary = raw_summary
            self.recent_actions.append(f"[{screen}] {raw_summary}")
            return Action(
                tool,
                checked_params,
                {
                    "latency_s": latency_s,
                    "ema_s": round(self.ema_latency_s, 3) if self.ema_latency_s else None,
                    "pacing": self.game_pacing,
                    "screen": screen,
                    "motion_frame": used_motion,
                    "unchanged": self.unchanged_count,
                    "raw": raw_text[:300],
                },
            )
        except Exception as exc:
            latency_s = round(time.monotonic() - t0, 3)
            self.recent_actions.append(f"ERROR:{type(exc).__name__}")
            print(f"[Agent] turn={self.turn} fallback skip: {exc}", flush=True)
            return Action("skip", {}, {"latency_s": latency_s, "error": str(exc)[:300]})
