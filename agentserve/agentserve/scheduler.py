"""
One queue, K in-flight, N server slots. A policy decides which queued request runs next
and whether a sleeping task keeps its slot.

Policies:
  FIFOFixed(hold)      Baseline 1. Global hold or global release, FIFO order.
  ThresholdPolicy      Baseline 2. A fixed-configuration policy with three knobs:
                       release threshold multiplier, ready-step lane share,
                       admission limit. Global hold and release are its two extremes
                       (threshold inf / 0, lane 0, no limit).
"""
import asyncio
import math
import time
from collections import Counter
from dataclasses import dataclass, field

from agentserve.backend import CompletionResult
from agentserve.log import JsonlWriter


@dataclass(order=True)
class Request:
    enqueue_t: float
    seq: int
    task_id: str = field(compare=False)
    step: int = field(compare=False)
    prompt: str = field(compare=False)
    prompt_tokens: int = field(compare=False)
    max_tokens: int = field(compare=False)
    preferred_slot: int | None = field(compare=False, default=None)
    fut: asyncio.Future = field(compare=False, default=None)
    arch: str = field(compare=False, default="")
    agent: bool = field(compare=False, default=False)


@dataclass
class SchedState:
    K: int
    N: int
    inflight: int = 0
    free_slots: list[int] = field(default_factory=list)
    held_slots: dict[str, int] = field(default_factory=dict)   # task_id -> slot
    committed_tokens: int = 0
    # Per-task bookkeeping, maintained by the scheduler for the policy
    task_arch: dict[str, str] = field(default_factory=dict)    # task_id -> archetype
    task_agent: dict[str, bool] = field(default_factory=dict)  # task_id -> is agent
    task_ctx: dict[str, int] = field(default_factory=dict)     # task_id -> resident context tokens
    started: set = field(default_factory=set)                  # tasks whose step 0 was dispatched
    active_by_arch: Counter = field(default_factory=Counter)   # started and not finished
    active_agents: int = 0


class Policy:
    name = "base"

    def select(self, queue: list[Request], state: SchedState) -> Request | None:
        raise NotImplementedError

    def on_tool_start(self, task_id: str, expected_delay: float, state: SchedState) -> bool:
        """Return True to hold the task's slot through the tool wait."""
        raise NotImplementedError

    def describe(self) -> dict:
        return {"policy": self.name}


class FIFOFixed(Policy):
    def __init__(self, hold: bool):
        self.hold = hold
        self.name = f"fifo_fixed_{'hold' if hold else 'release'}"

    def select(self, queue, state):
        return queue[0] if queue else None

    def on_tool_start(self, task_id, expected_delay, state):
        return self.hold


def _per_type(v, default):
    """A knob given as one number, or as {archetype: number}. Returns a lookup function."""
    if v is None:
        return lambda arch: default
    if isinstance(v, dict):
        return lambda arch: v.get(arch, v.get("*", default))
    return lambda arch: v


class ThresholdPolicy(Policy):
    """
    Release a task during a tool wait when the expected wait exceeds
        threshold(type) x re-prefill cost,   re-prefill cost = resident tokens / prefill tok/s.
    threshold = inf holds always, 0 releases always; Phase 1 brackets the useful range at 3 to 10.

    lane_share in [0, 1]: when both a ready step (step > 0) and a new task (step 0) are runnable,
    the ready step is taken with this share of dispatches; 0 is plain FIFO, 1 is strict
    ready-step priority. Uncontested dispatches do not consume the share.

    admit_limit: cap on concurrently active (started, unfinished) tasks, as one number for all
    agent types together, or {archetype: n} per type. None is no limit. Chat is never limited
    unless named explicitly.
    """

    def __init__(self, threshold=math.inf, lane_share: float = 0.0, admit_limit=None,
                 prefill_tps: float = 500.0):
        self.threshold = threshold
        self.lane_share = float(lane_share)
        self.admit_limit = admit_limit
        self.prefill_tps = float(prefill_tps)
        self._thr = _per_type(threshold, math.inf)
        self._credit = 0.0
        self.name = f"threshold_t{self._fmt(threshold)}_l{self.lane_share:g}_a{self._fmt(admit_limit)}"

    @staticmethod
    def _fmt(v):
        if v is None:
            return "none"
        if isinstance(v, dict):
            return "+".join(f"{k}={x:g}" for k, x in sorted(v.items()))
        return f"{v:g}"

    def describe(self):
        return dict(policy=self.name, threshold=self.threshold if not isinstance(self.threshold, dict)
                    else dict(self.threshold), lane_share=self.lane_share,
                    admit_limit=self.admit_limit, prefill_tps=self.prefill_tps)

    # -- decisions --------------------------------------------------------------------
    def reprefill_cost_s(self, task_id: str, state: SchedState) -> float:
        return state.task_ctx.get(task_id, 0) / self.prefill_tps

    def on_tool_start(self, task_id, expected_delay, state):
        thr = self._thr(state.task_arch.get(task_id, ""))
        if math.isinf(thr):
            return True
        if thr <= 0:
            return False
        return expected_delay <= thr * self.reprefill_cost_s(task_id, state)

    def _admissible(self, r: Request, state: SchedState) -> bool:
        if r.step > 0 or r.task_id in state.started:
            return True
        lim = self.admit_limit
        if lim is None:
            return True
        if isinstance(lim, dict):
            n = lim.get(r.arch, lim.get("*"))
            return n is None or state.active_by_arch[r.arch] < n
        return (not r.agent) or state.active_agents < lim

    def select(self, queue, state):
        ready = [r for r in queue if r.step > 0]
        new = [r for r in queue if r.step == 0 and self._admissible(r, state)]
        if not ready and not new:
            return None
        if not new:
            return ready[0]
        if not ready:
            return new[0]
        if self.lane_share > 0:
            self._credit += self.lane_share
            if self._credit >= 1.0:
                self._credit -= 1.0
                return ready[0]
        return min(ready[0], new[0])          # FIFO between the two heads


class Scheduler:
    def __init__(self, backend, policy: Policy, K: int, N: int, log: JsonlWriter):
        self.backend = backend
        self.policy = policy
        if K > N:
            raise ValueError(f"K={K} exceeds server slots N={N}")
        self.state = SchedState(K=K, N=N, free_slots=list(range(N)))
        self.queue: list[Request] = []
        self._busy: dict[int, str] = {}        # slot -> task with a request in flight there
        self._orphan: set[int] = set()         # busy slots whose task has already finished
        self.log = log
        self._seq = 0
        self._wake = asyncio.Event()
        self._stop = False

    async def submit(self, task_id, step, prompt, prompt_tokens, max_tokens,
                     arch: str = "", agent: bool = False) -> CompletionResult:
        loop = asyncio.get_running_loop()
        self._seq += 1
        st = self.state
        st.task_arch[task_id] = arch
        st.task_agent[task_id] = agent
        st.task_ctx[task_id] = prompt_tokens
        req = Request(time.time(), self._seq, task_id, step, prompt, prompt_tokens, max_tokens,
                      preferred_slot=st.held_slots.get(task_id), fut=loop.create_future(),
                      arch=arch, agent=agent)
        self.queue.append(req)
        self.log.write(ev="enqueue", task=task_id, step=step, prompt_tokens=prompt_tokens,
                       max_tokens=max_tokens, qlen=len(self.queue))
        self._wake.set()
        return await req.fut

    def tool_start(self, task_id: str, expected_delay: float, slot: int):
        hold = self.policy.on_tool_start(task_id, expected_delay, self.state)
        if hold:
            self.state.held_slots[task_id] = slot
        else:
            self.state.free_slots.append(slot)
            self._wake.set()
        self.log.write(ev="tool_start", task=task_id, hold=hold, slot=slot, delay=expected_delay,
                       ctx=self.state.task_ctx.get(task_id, 0))

    def task_done(self, task_id: str, slot: int | None):
        """Called when a task ends for any reason, including timeout."""
        stale = [r for r in self.queue if r.task_id == task_id]
        for r in stale:
            self.queue.remove(r)
            if not r.fut.done():
                r.fut.cancel()
        if stale:
            self.log.write(ev="dropped_queued", task=task_id, n=len(stale))
        st = self.state
        s = st.held_slots.pop(task_id, None)
        if s is None:
            s = next((sl for sl, t in self._busy.items() if t == task_id), slot)
        if s is not None:
            if s in self._busy:
                self._orphan.add(s)            # free it when the in-flight request returns
            elif s not in st.free_slots:
                st.free_slots.append(s)
        if task_id in st.started:
            st.started.discard(task_id)
            arch = st.task_arch.get(task_id, "")
            st.active_by_arch[arch] = max(0, st.active_by_arch[arch] - 1)
            if st.task_agent.get(task_id):
                st.active_agents = max(0, st.active_agents - 1)
        for d in (st.task_arch, st.task_agent, st.task_ctx):
            d.pop(task_id, None)
        self._wake.set()

    async def run(self):
        while not self._stop:
            await self._wake.wait()
            self._wake.clear()
            while self.queue and self.state.inflight < self.state.K:
                # Only requests that can run now: the task already holds a slot, or a slot is free.
                # Otherwise a new task at the head blocks the next steps of tasks holding slots,
                # and with every slot held nothing dispatches until tasks time out.
                runnable = [r for r in self.queue
                            if r.task_id in self.state.held_slots or self.state.free_slots]
                if not runnable:
                    break
                req = self.policy.select(runnable, self.state)
                if req is None:
                    break
                slot = self._pick_slot(req)
                if slot is None:
                    break
                self.queue.remove(req)
                self.state.inflight += 1
                st = self.state
                if req.task_id not in st.started:
                    st.started.add(req.task_id)
                    st.active_by_arch[req.arch] += 1
                    if req.agent:
                        st.active_agents += 1
                asyncio.create_task(self._dispatch(req, slot))

    def _pick_slot(self, req: Request) -> int | None:
        if req.preferred_slot is not None and req.task_id in self.state.held_slots:
            return self.state.held_slots[req.task_id]
        if self.state.free_slots:
            return self.state.free_slots.pop(0)
        return None

    async def _dispatch(self, req: Request, slot: int):
        t0 = time.time()
        self.log.write(ev="dispatch", task=req.task_id, step=req.step, slot=slot,
                       queue_s=t0 - req.enqueue_t, inflight=self.state.inflight)
        self._busy[slot] = req.task_id
        res = await self.backend.complete(req.prompt, req.max_tokens, slot)
        t1 = time.time()
        self.state.inflight -= 1
        res.slot = slot
        orphan = req.fut.done()
        if req.task_id in self.state.task_ctx and not res.error:
            self.state.task_ctx[req.task_id] = res.prompt_tokens + res.gen_tokens
        self.log.write(ev="done", task=req.task_id, step=req.step, slot=slot, dur_s=t1 - t0,
                       prompt_tokens=res.prompt_tokens, gen_tokens=res.gen_tokens,
                       max_tokens=req.max_tokens, cached_tokens=res.cached_tokens,
                       prompt_ms=res.prompt_ms, gen_ms=res.gen_ms, truncated=res.truncated,
                       error=res.error, orphan=orphan)
        self._busy.pop(slot, None)             # after the log write, so the drain wait covers it
        if not orphan:
            req.fut.set_result(res)
        if slot in self._orphan:
            self._orphan.discard(slot)
            if slot not in self.state.free_slots and slot not in self.state.held_slots.values():
                self.state.free_slots.append(slot)
        self._wake.set()

    def stop(self):
        self._stop = True
        self._wake.set()
