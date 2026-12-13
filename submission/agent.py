"""Your competition submission. Implement Agent.step and nothing else is needed.

Contract
--------
Each call receives the current game frame and the universal tool list, and
must return one Action. The game keeps running while you decide: the faster
you decide, the more actions you get. Your agent plays every game with this
one file.

    class Agent:
        def step(self, obs: Observation, tools: list[ToolSpec]) -> Action: ...

Timing: the game runs at obs.info["fps"] (20) frames per second on a fixed
grid of points every obs.info["grid_frames"] (4) frames, 200 ms. Your reply
counts as received at the frame the game has reached when it arrives, or, if
the game renders slower than real time, at the frame a full-speed game would
have reached since your observation was handed out (whichever is later); it
takes effect at the first grid point after that frame (at full speed the next
one only if it reaches the game within about 130 ms of the handout; transport
both ways comes out of that), and your next observation is that grid point.
The `skip` and `sequence` descriptions in `tools` state the full rules.

obs.image          the grid point's frame (JPEG bytes, the full viewport:
                   obs.info width x height), drawn before the inputs applied
                   there (page HTML or CSS that reacts to input may already
                   show them)
obs.frame          its episode frame
obs.frames         the last obs.info["grid_frames"] (4) frames, oldest first,
                   as (elapsed_s, jpeg), the last one obs.image
obs.history        the frames between your previous observation and obs.frames,
                   full size, oldest first, as (elapsed_s, jpeg): all of them up
                   to 8, otherwise 8 evenly spread from the first after your
                   previous observation to the last before obs.frames (frame =
                   round(elapsed_s * fps)); [] after a reply within one grid
                   point. Do not keep whole observations
obs.elapsed_s      game seconds since this game started
obs.held           {"keys", "buttons", "pointer"} down now, after your reply
obs.program        the running program from the step held now: {"keys",
                   "buttons", "x", "y", "start_frame", "end_frame"} in episode
                   frames; its last entry stays until the watchdog releases it
                   (10 s after the program ends), even with nothing held; []
                   before the first program and after that
obs.program_left_s seconds of the running program still to come
obs.last_action    how your previous reply went: {"tool", "ok", "error"}, plus
                   "received_frame" (the frame it counted as received at),
                   "run_frame" (the frames run then), "wall_latency_s",
                   "frame" (where it took effect), and "replaced" or
                   "dropped" when they apply; in local runs also "notice",
                   why the harness played skip in your reply's place
obs.info           {"description", "controls", "remaining_s", "width", "height",
                   "fps", "grid_frames", "watchdog_frames", "max_keys",
                   "max_steps"}, plus "game_id", "title" and "genre" for the
                   published sample games only; remaining_s counts game time
                   (on a machine that renders the game much slower than real
                   time, the game can end sooner: Limits, below)

One Agent plays every game. The evaluation service constructs Agent() once,
before the first game's clock starts (load your model in __init__), then
hands it game after game: obs.elapsed_s starting again near 0 means a new
game (so does an elapsed_s equal to the last one with obs.last_action {}: the
game before ended at its first observation), so reset per-game state then.
obs.last_action["dropped"] reports lost inputs, among them a reload or
relaunch, which restarts the same game from its start while obs.elapsed_s runs
on: each entry's "code" is "reload" or "relaunch" when the game restarted,
"input_failed" or "release_failed" otherwise (gga.protocol.DROPPED). A local
run of all games (below) does the same.

Actions: the nine single tools (click, move, drag, scroll, press_key,
hold_keys, key_down, key_up, wait) run short programs that keep whatever else
is held; `sequence` runs a timed program of up to 200 steps of desired input
states (exactly one of duration_ms or duration_frames each; x and y together or
not at all); `skip` changes nothing. Every reply but `skip` replaces what is
left of the running program, and keys or buttons the replaced program would
have released are released. A program's last state stays held until 10 s after
it ends unless a reply other than `skip` comes. At most 8 keys are held at once. Params are
checked against each tool's schema in `tools` (None counts as leaving an
optional one out); click and drag take an optional "button". Key names: a
printable character such as "a" or "1", or a name such as ArrowLeft, Space,
Enter, Shift, Escape, F5 (gga.protocol.NAMED_KEYS), typed as on a US keyboard
(hold Shift for a capital; "!" or ">" is typed with Shift). Action.meta is
optional: anything you put there (your model's text, token usage) is logged,
never sent to the game; params and meta must hold only JSON values with string
keys.

Limits: one decision may take at most 90 s (the evaluation service ends the
game there; locally skip is played in its place and obs.last_action["notice"]
says so, as it does after an exception in step: the late reply is never
played, so do not record it as played); the game also ends where it stands
30 s (a quarter of the allowance, if that is less) before its wall-clock
allowance runs out, on a machine too slow to render it in time; a refused
reply (bad tool, key or coordinates, too many keys) changes nothing and costs
no game time beyond its wait for the grid point; a raised exception plays
`skip`. Your prints go to agent.log in the run directory.

Run it locally, one game or all of them (gga.runner needs fastapi and uvicorn;
off Kaggle also playwright with its Chromium, and pillow):
    python -m gga.runner --game off_line --agent submission/agent.py --minutes 1
    python -m gga.runner --games all --agent submission/agent.py
Local runs from the dataset use the original game builds, without the
evaluation's game fixes and fixed engine seeds, so behaviour and randomness can
differ, and they are unscored (the dataset ships no score readers).

This template starts a game with Space, Enter and a centre click, then holds
the right arrow key: replace it with your policy (scripted logic and/or your
own model calls are both allowed).
"""
from __future__ import annotations

from gga.protocol import Action, Observation, ToolSpec

OPENING = ("Space", "Enter", "click")     # what most start screens accept
RESTARTS = ("reload", "relaunch")         # dropped codes: the game restarted from its start


class Agent:
    def __init__(self) -> None:
        self.last_elapsed = float("inf")
        self.turn = self.restarts = 0

    def step(self, obs: Observation, tools: list[ToolSpec]) -> Action:
        # the first turn of a new game
        # (or a clock equal to the last game's when no reply has been played yet: a game that
        # ended at its first observation is followed by one that starts at the same time)
        if obs.elapsed_s < self.last_elapsed or (
                obs.elapsed_s == self.last_elapsed and not obs.last_action):
            self.turn = self.restarts = 0
        elif self.restarts < 2 and any(d.get("code") in RESTARTS
                                       for d in (obs.last_action or {}).get("dropped", [])):
            # the game was reloaded or relaunched (it restarts from its start): open again
            # (twice at most, so an opener that leaves the game cannot loop)
            self.turn, self.restarts = 0, self.restarts + 1
        self.last_elapsed = obs.elapsed_s
        self.turn += 1
        if self.turn <= len(OPENING):
            opener = OPENING[self.turn - 1]
            if opener == "click":            # the click tool's schema carries the viewport bounds
                xy = next(t for t in tools if t.name == "click").parameters["properties"]
                return Action("click", {"x": xy["x"]["maximum"] // 2, "y": xy["y"]["maximum"] // 2})
            return Action("press_key", {"key": opener})
        # hold the key: a press_key every turn would re-press it (it comes up for a frame)
        return Action("sequence", {"steps": [{"keys": ["ArrowRight"], "duration_ms": 0}]})
