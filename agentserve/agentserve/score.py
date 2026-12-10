"""
The evaluation score of the report (Appendix H), computed online, one 30 s epoch at a time.

Same formula, weights and slowdown definition as analysis/rescore.py:
    r = steps + chat_ok - 5*timeouts - 2*max(0, slowdown - 3)      per epoch
with slowdown = the worst task type's median of (task time - tool waits) / ideal service time,
over the tasks that finish or time out in the epoch, and ideal service time = each step's new
prompt tokens at the layout's prefill speed plus its generated tokens at the layout's decode speed.

The scorer is fed every event row as it is written (JsonlWriter.listeners). When a task times
out with a request still in flight, that request's `done` row arrives later, and rescore.py uses
its tokens in the task's ideal service time. So such a task's slowdown is held back until its
last request returns; until then epoch() counts it provisionally, with the step's max_tokens.
An epoch is final once the clock has passed its end and none of its tasks is still pending; replayed
over a whole run the scorer then gives rescore.py's score exactly (scripts/check_online_score.py).
"""
import math
from collections import defaultdict

# State features of the backlog potential (Phase 2 reward shaping), in this order.
BACKLOG_FEATURES = ["wait_agent", "wait_chat", "run_agent", "run_chat", "wait_age"]

EPOCH_S, CHAT_TARGET_S = 30.0, 15.0
W = dict(step=1.0, chat=1.0, timeout=5.0, slowdown=2.0, slowdown_free=3.0)


def _median(xs):
    xs = sorted(xs)
    n = len(xs)
    if not n:
        return float("nan")
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


class OnlineScorer:
    def __init__(self, prefill_tps: float, decode_tps: float, epoch_s: float = EPOCH_S):
        self.prefill_tps = float(prefill_tps)
        self.decode_tps = float(decode_tps)
        self.epoch_s = float(epoch_s)
        self.t0 = None
        self._kind = {}
        self._enq = defaultdict(dict)
        self._done = defaultdict(dict)
        self._inflight = defaultdict(set)      # task -> dispatched steps with no done row yet
        self._pending = {}                     # task -> (epoch, arch, busy_s) awaiting in-flight rows
        self._ep = defaultdict(lambda: dict(steps=0, chat_ok=0, timeouts=0, slow=defaultdict(list)))
        self._submit_t = {}                    # open task -> submit time
        self._running = set()                  # open tasks whose step 0 was dispatched

    def epoch_of(self, t: float) -> int:
        return int((t - self.t0) // self.epoch_s)

    def _ideal(self, task):
        s, prev_end = 0.0, None
        for k in sorted(self._enq[task]):
            d = self._done[task].get(k)
            p = (d or self._enq[task][k])["prompt_tokens"]
            g = d["gen_tokens"] if d else self._enq[task][k]["max_tokens"]
            new = p if prev_end is None else max(1, p - prev_end)
            s += new / self.prefill_tps + g / self.decode_tps
            prev_end = p + g
        return s

    def feed(self, e: dict):
        x = e.get("ev")
        if x == "schedule":
            self.t0 = e["t"]
            return
        if self.t0 is None:
            return
        if x == "task_submit":
            self._kind[e["task"]] = e.get("kind")
            self._submit_t[e["task"]] = e["t"]
        elif x == "enqueue":
            self._enq[e["task"]][e["step"]] = e
        elif x == "dispatch":
            self._inflight[e["task"]].add(e["step"])
            if e["task"] in self._submit_t:
                self._running.add(e["task"])
        elif x == "done":
            task = e["task"]
            self._inflight[task].discard(e["step"])
            if not e.get("error"):
                self._done[task][e["step"]] = e
                if not e.get("orphan") and self._kind.get(task) == "agent":
                    self._ep[self.epoch_of(e["t"])]["steps"] += 1
            if task in self._pending and not self._inflight[task]:
                self._settle(task, *self._pending.pop(task))
        elif x == "task_done":
            self._submit_t.pop(e["task"], None)
            self._running.discard(e["task"])
            ep = self._ep[self.epoch_of(e["t"])]
            out = e["outcome"]
            if out == "timeout":
                ep["timeouts"] += 1
            elif out == "done" and self._kind.get(e["task"]) == "chat" \
                    and e["dur_s"] - e.get("tool_wait_s", 0) <= CHAT_TARGET_S:
                ep["chat_ok"] += 1
            if out in ("done", "timeout"):
                item = (self.epoch_of(e["t"]), e["arch"], max(0.0, e["dur_s"] - e.get("tool_wait_s", 0.0)))
                if self._inflight[e["task"]]:
                    self._pending[e["task"]] = item
                else:
                    self._settle(e["task"], *item)

    def _settle(self, task, k, arch, busy_s):
        svc = self._ideal(task)
        if svc > 0:
            self._ep[k]["slow"][arch].append(busy_s / svc)

    def pending(self, k: int) -> int:
        """Tasks ended in epoch k whose slowdown still waits on an in-flight request."""
        return sum(1 for (kk, _, _) in self._pending.values() if kk == k)

    def epoch(self, k: int) -> dict:
        """Score of epoch k from the rows fed so far, counting pending tasks provisionally."""
        ep = self._ep.get(k) or dict(steps=0, chat_ok=0, timeouts=0, slow={})
        slow = defaultdict(list, {a: list(v) for a, v in ep["slow"].items()})
        for task, (kk, arch, busy_s) in self._pending.items():
            svc = self._ideal(task) if kk == k else 0.0
            if svc > 0:
                slow[arch].append(busy_s / svc)
        meds = {a: _median(v) for a, v in slow.items()}
        sl = max(meds.values(), default=float("nan"))
        pen = W["slowdown"] * max(0.0, sl - W["slowdown_free"]) if not math.isnan(sl) else 0.0
        r = W["step"] * ep["steps"] + W["chat"] * ep["chat_ok"] - W["timeout"] * ep["timeouts"] - pen
        return dict(reward=r, steps=ep["steps"], chat_ok=ep["chat_ok"], timeouts=ep["timeouts"],
                    slowdown=sl, slowdown_by_type=meds, pending=self.pending(k))

    def backlog(self, now: float, timeout_s: float = 900.0) -> list[float]:
        """The backlog features (BACKLOG_FEATURES) at time now: open tasks waiting for their first
        dispatch and running, by kind, and the waiting tasks' summed age in units of the timeout."""
        wa = wc = ra = rc = 0
        age = 0.0
        for task, ts in self._submit_t.items():
            ag = self._kind.get(task) == "agent"
            if task in self._running:
                ra += ag; rc += not ag
            else:
                wa += ag; wc += not ag
                age += max(0.0, now - ts) / timeout_s
        return [float(wa), float(wc), float(ra), float(rc), age]

    def last_epoch(self) -> int:
        return max(self._ep, default=-1)
