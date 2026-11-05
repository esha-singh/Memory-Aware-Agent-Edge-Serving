"""
Pre-registered stage 1 reward. One number per epoch, computed from the event log alone.

Per epoch of EPOCH_S seconds the scheduler reports
    steps      agent request completions (steps of agent tasks), by completion time
    chat_ok    chat tasks whose queue + service time (task time minus think time between
               turns) was within CHAT_TARGET_S
    chat_done  chat tasks finished at all
    timeouts   tasks that hit the task timeout
    overflows  tasks whose context exceeded the slot (http 400)
    slowdown   worst type's median slowdown: (task time - tool waits) / pure service time
               1.0 means no queueing and no re-prefill overhead
and the reward is
    r = W.step * steps + W.chat * chat_ok - W.timeout * timeouts
        - W.slowdown * max(0, slowdown - W.slowdown_free)
The penalties are sized so that letting a type time out or starve is never reward-positive:
a timed-out long agent forfeits its remaining steps and costs W.timeout on top.
"""
from collections import defaultdict

EPOCH_S = 30.0
CHAT_TARGET_S = 15.0
W = dict(step=1.0, chat=1.0, timeout=5.0, slowdown=2.0, slowdown_free=3.0)


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n == 0:
        return float("nan")
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def scalarize(f: dict, w: dict = W) -> float:
    pen = max(0.0, f.get("slowdown", 0.0) - w["slowdown_free"]) if f.get("slowdown") == f.get("slowdown") else 0.0
    return (w["step"] * f["steps"] + w["chat"] * f["chat_ok"]
            - w["timeout"] * f["timeouts"] - w["slowdown"] * pen)


def epoch_outcomes(events: list[dict], epoch_s: float = EPOCH_S, t0: float | None = None,
                   chat_target_s: float = CHAT_TARGET_S, w: dict = W) -> list[dict]:
    """events: the rows of events.jsonl as dicts, in file order."""
    if t0 is None:
        t0 = next((e["t"] for e in events if e.get("ev") == "schedule"), events[0]["t"])
    kind = {}
    service = defaultdict(float)
    for e in events:
        if e.get("ev") == "task_submit":
            kind[e["task"]] = e.get("kind") or ("agent" if e.get("steps", 1) > 1 else "chat")
    epochs: dict[int, dict] = defaultdict(lambda: dict(steps=0, chat_ok=0, chat_done=0, timeouts=0,
                                                       overflows=0, errors=0, _slow=defaultdict(list)))
    for e in events:
        ev = e.get("ev")
        if ev == "done":
            if not e.get("error"):
                service[e["task"]] += e["dur_s"]
                if not e.get("orphan") and kind.get(e["task"]) == "agent":
                    epochs[int((e["t"] - t0) // epoch_s)]["steps"] += 1
        elif ev == "task_done":
            k = int((e["t"] - t0) // epoch_s)
            ep = epochs[k]
            out = e["outcome"]
            if out == "timeout":
                ep["timeouts"] += 1
            elif out == "overflow":
                ep["overflows"] += 1
            elif out == "error":
                ep["errors"] += 1
            elif out == "done":
                if kind.get(e["task"]) == "chat":
                    ep["chat_done"] += 1
                    # time the user saw: queue + service, excluding their own think time between turns
                    if e["dur_s"] - e.get("tool_wait_s", 0.0) <= chat_target_s:
                        ep["chat_ok"] += 1
                svc = service.get(e["task"], 0.0)
                if svc > 0:
                    ep["_slow"][e["arch"]].append(max(0.0, e["dur_s"] - e.get("tool_wait_s", 0.0)) / svc)
    out = []
    for k in range(max(epochs) + 1 if epochs else 0):
        ep = epochs[k]
        slow = {a: _median(v) for a, v in ep.pop("_slow").items()}
        ep["slowdown"] = max(slow.values()) if slow else float("nan")
        ep["slowdown_by_type"] = slow
        ep["epoch"] = k
        ep["reward"] = scalarize(ep, w)
        out.append(ep)
    return out


def run_reward(events: list[dict], **kw) -> dict:
    eps = epoch_outcomes(events, **kw)
    tot = dict(epochs=len(eps), reward=sum(e["reward"] for e in eps))
    for key in ("steps", "chat_ok", "chat_done", "timeouts", "overflows", "errors"):
        tot[key] = sum(e[key] for e in eps)
    slows = [e["slowdown"] for e in eps if e["slowdown"] == e["slowdown"]]
    tot["slowdown_max"] = max(slows) if slows else float("nan")
    tot["slowdown_median"] = _median(slows) if slows else float("nan")
    return tot
