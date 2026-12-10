"""
One queue, K in-flight, N server slots. A policy decides which queued request runs next
and whether a sleeping task keeps its slot.

Policies:
  FIFOFixed(hold)      Baseline 1. Global hold or global release, FIFO order.
  ThresholdPolicy      Baseline 2. A fixed-configuration policy with three knobs:
                       release threshold multiplier, ready-step lane share,
                       admission limit. Global hold and release are its two extremes
                       (threshold inf / 0, lane 0, no limit). Phase 2's online controller
                       changes the knobs during a run through set_params.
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

    def on_admit(self, req: "Request", t: float):
        """Called when a task's step 0 is dispatched (the task becomes active)."""

    def on_task_end(self, task_id: str, t: float):
        """Called when a task ends for any reason."""

    def on_dispatch(self, req: "Request", t: float):
        """Called when any request is dispatched."""

    def on_done(self, req: "Request", dur_s: float):
        """Called when a dispatched request returns."""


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

    admit_ramp_s > 0 (Phase 2): when set_params raises a single-number limit, or removes it, the
    limit opens gradually, one more agent every admit_ramp_s seconds from the limit in force,
    instead of admitting every agent held back by the old limit at once. Lowering a limit takes
    effect at once (it only stops new admissions). 0 is the Baseline 2 behaviour.

    deadline_s > 0 (Phase 2, the deadline-aware gate): a single-number agent limit is raised, never
    lowered, when the agents waiting for admission would otherwise reach the task timeout before
    they start. With the waiting agents in FIFO order, oldest first, agent i (0-based) of age g_i
    starts after about (i + 1) x s / a seconds at limit a, where s is the mean time an admitted
    agent stays active (step 0 dispatch to end, over agents that ended in the last
    deadline_window_s seconds; 60 s before any has ended). It still needs s to finish, so its slack
    is deadline_s - g_i - s, and the limit it asks for is ceil((i + 1) x s / slack_i). Agents with
    no slack left are skipped: they would time out whatever the limit. The gate asks for the
    largest such limit, at most deadline_max, and rises by at most one agent every deadline_step_s
    seconds, so it never admits a flood. Release (no limit) is unaffected. deadline_s_scale multiplies s:
    s is measured at the limit in force, and agents run longer once the limit rises.
    deadline_slow_fall: the gate also falls by at most one agent per deadline_step_s, instead of
    dropping at once when the waiting line's ask dips (which made it climb again from the base).
    chat_guard_s > 0: while the oldest new chat in the queue has waited longer than chat_guard_s, the
    gate does not rise and falls by one agent per update. With lane share 1 every admitted agent's
    next step goes before a new chat, so a gate that only watches agent deadlines starves chats.
    """

    def __init__(self, threshold=math.inf, lane_share: float = 0.0, admit_limit=None,
                 prefill_tps: float = 500.0, admit_ramp_s: float = 0.0, deadline_s: float = 0.0,
                 deadline_max: int = 8, deadline_window_s: float = 300.0, deadline_step_s: float = 15.0,
                 deadline_s_scale: float = 1.0, deadline_slow_fall: bool = False,
                 chat_guard_s: float = 0.0):
        self.threshold = threshold
        self.lane_share = float(lane_share)
        self.admit_limit = admit_limit
        self.prefill_tps = float(prefill_tps)
        self.admit_ramp_s = float(admit_ramp_s)
        self._ramp = None                      # (limit when the raise began, time of the raise)
        self.deadline_s = float(deadline_s)
        self.deadline_max = int(deadline_max)
        self.deadline_window_s = float(deadline_window_s)
        self.deadline_step_s = float(deadline_step_s)
        self.deadline_s_scale = float(deadline_s_scale)
        self.deadline_slow_fall = bool(deadline_slow_fall)
        self.chat_guard_s = float(chat_guard_s)
        self.chat_wait_s = 0.0                 # age of the oldest waiting new chat at the last update
        self._start_t: dict[str, float] = {}   # active agent task -> time its step 0 was dispatched
        self._ended: list[tuple[float, float]] = []   # (end time, active time) of ended agent tasks
        self.gate_need = 0                     # limit the deadline gate asks for, after rate limiting
        self.proj_miss = 0                     # waiting agents projected to miss the timeout at the limit in force
        self._gate_t = 0.0                     # last time gate_need was recomputed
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
                    admit_limit=self.admit_limit, prefill_tps=self.prefill_tps, admit_ramp_s=self.admit_ramp_s,
                    deadline_s=self.deadline_s, deadline_max=self.deadline_max,
                    deadline_window_s=self.deadline_window_s, deadline_step_s=self.deadline_step_s,
                    deadline_s_scale=self.deadline_s_scale, deadline_slow_fall=self.deadline_slow_fall,
                    chat_guard_s=self.chat_guard_s)

    # -- knobs used by the online controller (Phase 2) ---------------------------------
    def set_params(self, threshold=None, lane_share=None, admit_limit=None):
        """Change the knobs during a run. admit_limit=-1 means no limit."""
        if threshold is not None:
            self.threshold = threshold
            self._thr = _per_type(threshold, math.inf)
        if lane_share is not None:
            self.lane_share = float(lane_share)
        if admit_limit is not None:
            new = None if admit_limit == -1 else admit_limit
            old = self.effective_admit_limit()
            raised = isinstance(old, int) and not isinstance(new, dict) and (new is None or new > old)
            self._ramp = (old, time.time()) if self.admit_ramp_s > 0 and raised else None
            self.admit_limit = new

    def effective_admit_limit(self, now: float | None = None):
        """The admission limit in force now: admit_limit, or the opening limit during a ramp."""
        if self._ramp is None:
            return self.admit_limit
        base, t = self._ramp
        eff = base + int(((time.time() if now is None else now) - t) // self.admit_ramp_s)
        if self.admit_limit is not None and eff >= self.admit_limit:
            self._ramp = None
            return self.admit_limit
        return eff

    # -- deadline-aware gate (Phase 2) -------------------------------------------------
    def on_admit(self, req, t):
        if req.agent:
            self._start_t[req.task_id] = t

    def on_task_end(self, task_id, t):
        t_s = self._start_t.pop(task_id, None)
        if t_s is not None:
            self._ended.append((t, t - t_s))

    def active_time_s(self, now: float) -> float:
        lo = now - self.deadline_window_s
        while self._ended and self._ended[0][0] < lo:
            self._ended.pop(0)
        return sum(d for _, d in self._ended) / len(self._ended) if self._ended else 60.0

    def _update_gate(self, queue, state, now):
        if now - self._gate_t < 1.0:
            return
        self._gate_t = now
        s = self.deadline_s_scale * self.active_time_s(now)
        waiting = sorted(r.enqueue_t for r in queue if r.step == 0 and r.agent and r.task_id not in state.started)
        need = 0
        lim = self.effective_admit_limit()
        lim = None if lim is None or isinstance(lim, dict) else max(lim, self.gate_need, 1)
        miss = 0
        for i, t_enq in enumerate(waiting):
            slack = self.deadline_s - (now - t_enq) - s
            if slack > 0:
                need = max(need, math.ceil((i + 1) * s / slack))
            if lim is not None and (slack <= 0 or (i + 1) * s / lim > slack):
                miss += 1
        self.proj_miss = miss
        need = min(need, self.deadline_max)
        if self.chat_guard_s > 0:              # chats push back: no rise, and fall, while a new chat waits too long
            chats = [r.enqueue_t for r in queue if r.step == 0 and not r.agent]
            self.chat_wait_s = now - min(chats) if chats else 0.0
            if self.chat_wait_s > self.chat_guard_s:
                need = min(need, max(0, self.gate_need - 1))
        if need > self.gate_need:              # rise by at most one agent per deadline_step_s
            if now - getattr(self, "_gate_rise_t", 0.0) >= self.deadline_step_s:
                self.gate_need += 1
                self._gate_rise_t = now
        elif need < self.gate_need:
            if not self.deadline_slow_fall:
                self.gate_need = need
            elif now - getattr(self, "_gate_rise_t", 0.0) >= self.deadline_step_s:
                self.gate_need -= 1            # slow fall: one agent per deadline_step_s as well
                self._gate_rise_t = now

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
        lim = self.effective_admit_limit()
        if lim is None:
            return True
        if self.deadline_s > 0 and not isinstance(lim, dict):
            lim = max(lim, self.gate_need)
        if isinstance(lim, dict):
            n = lim.get(r.arch, lim.get("*"))
            return n is None or state.active_by_arch[r.arch] < n
        return (not r.agent) or state.active_agents < lim

    def observe_queue(self, queue, state):
        """Called by the scheduler with the whole queue before each dispatch round. The deadline gate
        must see every waiting agent: select() only gets the requests that can run now, which
        leaves out every new task whenever all slots are busy, i.e. exactly when the queue is long."""
        if self.deadline_s > 0:
            self._update_gate(queue, state, time.time())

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


class AgentixPolicy(ThresholdPolicy):
    """
    Related-work baseline: the program-aware scheduler of Agentix (Luo et al., NSDI 2026), reduced
    to what a non-preemptive llama.cpp server allows. Each task is a program. Its attained service is
    the summed run time of its completed requests (PLAS, Eq. 1 of the paper). Requests are binned
    into queues by their task's attained service (bounds `bins`, seconds) and served FIFO within the
    highest non-empty queue. Anti-starvation: a request whose task has waited at least `beta` times
    its attained service (waits summed over its dispatched requests plus the current wait) goes to
    the first queue. A new task has no service and starts in the first queue.

    What is left out: preemption and quanta (llama.cpp cannot preempt a running request, so a
    request runs to the end once dispatched), KV swapping and the multi-engine load balancer. Slot
    hold during tool waits uses ThresholdPolicy's rule (threshold), and there is no admission
    limit unless one is given: Agentix has none. lane_share is unused: priority replaces it.
    """

    def __init__(self, threshold=1.0, beta=3.0, bins=(5.0, 20.0, 60.0), admit_limit=None,
                 prefill_tps: float = 500.0):
        super().__init__(threshold=threshold, lane_share=0.0, admit_limit=admit_limit, prefill_tps=prefill_tps)
        self.beta = float(beta)
        self.bins = tuple(float(b) for b in bins)
        self._svc: dict[str, float] = {}       # task -> attained service, s
        self._wait: dict[str, float] = {}      # task -> summed queue wait of its dispatched requests, s
        self.name = f"agentix_t{self._fmt(threshold)}_b{self.beta:g}_a{self._fmt(admit_limit)}"

    def describe(self):
        d = super().describe()
        d.update(policy=self.name, beta=self.beta, bins=list(self.bins))
        return d

    def on_dispatch(self, req, t):
        self._wait[req.task_id] = self._wait.get(req.task_id, 0.0) + max(0.0, t - req.enqueue_t)

    def on_done(self, req, dur_s):
        self._svc[req.task_id] = self._svc.get(req.task_id, 0.0) + dur_s

    def on_task_end(self, task_id, t):
        super().on_task_end(task_id, t)
        self._svc.pop(task_id, None)
        self._wait.pop(task_id, None)

    def queue_index(self, r, now):
        svc = self._svc.get(r.task_id, 0.0)
        if svc <= 0.0:
            return 0
        wait = self._wait.get(r.task_id, 0.0) + max(0.0, now - r.enqueue_t)
        if wait >= self.beta * svc:
            return 0                           # anti-starvation promotion
        return sum(1 for b in self.bins if svc >= b)

    def select(self, queue, state):
        cand = [r for r in queue if r.step > 0 or self._admissible(r, state)]
        if not cand:
            return None
        now = time.time()
        return min(cand, key=lambda r: (self.queue_index(r, now), r.enqueue_t, r.seq))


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
        self._gate_logged = 0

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
        self.policy.on_task_end(task_id, time.time())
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
            observe = getattr(self.policy, "observe_queue", None)
            if observe is not None:
                observe(self.queue, self.state)
            while self.queue and self.state.inflight < self.state.K:
                # Only requests that can run now: the task already holds a slot, or a slot is free.
                # Otherwise a new task at the head blocks the next steps of tasks holding slots,
                # and with every slot held nothing dispatches until tasks time out.
                runnable = [r for r in self.queue
                            if r.task_id in self.state.held_slots or self.state.free_slots]
                if not runnable:
                    break
                req = self.policy.select(runnable, self.state)
                g = getattr(self.policy, "gate_need", None)
                if g is not None and g != self._gate_logged:
                    self._gate_logged = g
                    self.log.write(ev="gate", need=g, active_s=round(self.policy.active_time_s(time.time()), 1),
                                   active_agents=self.state.active_agents)
                if req is None:
                    break
                slot = self._pick_slot(req)
                if slot is None:
                    break
                self.queue.remove(req)
                self.state.inflight += 1
                st = self.state
                if req.task_id not in st.started:
                    self.policy.on_admit(req, time.time())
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
        self.policy.on_dispatch(req, t0)
        self.log.write(ev="dispatch", task=req.task_id, step=req.step, slot=slot,
                       queue_s=t0 - req.enqueue_t, inflight=self.state.inflight)
        self._busy[slot] = req.task_id
        res = await self.backend.complete(req.prompt, req.max_tokens, slot)
        t1 = time.time()
        self.policy.on_done(req, t1 - t0)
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
