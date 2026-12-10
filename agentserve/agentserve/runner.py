"""
Generates tasks from a mix, drives each agent loop through the scheduler, logs per task.

Evaluation-workload features: arrival traces (BurstGPT inter-arrival gaps replayed at a chosen mean
rate), per-mix schedules for type weights, tool-delay scale and arrival rate (drift and
overload), tool failures with retries the scheduler is not told about, and branching agents.
"""
import asyncio
import time
from pathlib import Path

import numpy as np

from agentserve.config import Archetype, Workload
from agentserve.log import JsonlWriter
from agentserve.scheduler import Scheduler

FILLER = ("The quick brown fox jumps over the lazy dog near the quiet river bank while "
          "autumn leaves drift slowly across the cobblestone path toward the old mill. ")

_TRACE_CACHE: dict[str, np.ndarray] = {}
TRACE_CANDIDATES = 20


def load_trace_gaps(path: str) -> np.ndarray:
    """Inter-arrival gaps (s) of a request trace. BurstGPT CSV: Timestamp column, Conversation log rows."""
    if path in _TRACE_CACHE:
        return _TRACE_CACHE[path]
    import pandas as pd
    df = pd.read_csv(path, usecols=lambda c: c.strip() in ("Timestamp", "Log Type"))
    df.columns = [c.strip() for c in df.columns]
    if "Log Type" in df:
        df = df[df["Log Type"].astype(str).str.contains("Conversation", na=False)]
    ts = np.sort(df["Timestamp"].to_numpy(float))
    gaps = np.diff(ts)
    gaps = gaps[gaps >= 0]
    if len(gaps) < 100:
        raise ValueError(f"trace {path} has too few arrivals ({len(gaps)})")
    _TRACE_CACHE[path] = gaps
    return gaps


_DAY_CACHE: dict[str, np.ndarray] = {}
DAY_MIN_PEAK = 150        # a trace day is eligible if its busiest hour has at least this many requests


def load_trace_times(path: str) -> np.ndarray:
    """Sorted request timestamps (s) of a trace. BurstGPT CSV: Timestamp column, Conversation log rows."""
    if path in _DAY_CACHE:
        return _DAY_CACHE[path]
    import pandas as pd
    df = pd.read_csv(path, usecols=lambda c: c.strip() in ("Timestamp", "Log Type"))
    df.columns = [c.strip() for c in df.columns]
    if "Log Type" in df:
        df = df[df["Log Type"].astype(str).str.contains("Conversation", na=False)]
    ts = np.sort(df["Timestamp"].to_numpy(float))
    _DAY_CACHE[path] = ts
    return ts


class PromptMaker:
    """Builds prompts with a target token count, calibrated once against the backend."""

    def __init__(self, backend):
        self.backend = backend
        self.tok_per_char = None

    async def calibrate(self):
        n = await self.backend.tokenize(FILLER * 20)
        self.tok_per_char = n / len(FILLER * 20)

    def make(self, task_id: str, target_tokens: int) -> str:
        chars = int(target_tokens / self.tok_per_char)
        body = (FILLER * (chars // len(FILLER) + 1))[:chars]
        return f"[task {task_id}] {body}\nRespond briefly."


class Runner:
    def __init__(self, sched: Scheduler, workload: Workload, mix: str, rate_per_min: float,
                 duration_s: float, seed: int, log: JsonlWriter, prompts: PromptMaker,
                 task_timeout_s: float = 900, arrivals: str = "poisson",
                 burst_factor: float = 10.0, burst_frac: float = 0.1, burst_mean_s: float = 15.0,
                 delay_scale: float = 1.0, growth_scale: float = 1.0, trace: str | None = None):
        self.sched = sched
        self.w = workload
        self.mix = workload.mixes[mix]
        self.rate = rate_per_min / 60.0
        self.duration = duration_s
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.log = log
        self.prompts = prompts
        self.timeout = task_timeout_s
        self.tasks: list[asyncio.Task] = []
        self.delay_scale = delay_scale        # tool-delay sweep: scales the sample and its cap together
        self.growth_scale = growth_scale      # context-growth sweep: scales tokens added per step
        # arrival process: poisson | bursty (two-state) | trace (replayed inter-arrival gaps)
        self.arrivals = self.mix.arrivals or arrivals
        self.trace = trace or self.mix.trace
        if self.arrivals in ("trace", "day") and not self.trace:
            raise ValueError("arrivals=trace or day needs --trace or a `trace:` path in the mix")
        self.burst_factor, self.burst_frac, self.burst_mean = burst_factor, burst_frac, burst_mean_s
        self._in_burst = False
        self._state_until = 0.0
        self._t_start = None
        self.trace_cv = None
        self.trace_day = None            # arrivals: day, the trace day replayed
        self.trace_day_hourly = None

    # ---------------------------------------------------------------- arrivals
    def _next_gap(self, now: float) -> float:
        mult = self.mix.rate_mult_at(now / self.duration)
        if self.arrivals == "poisson":
            return self.rng.exponential(1 / (self.rate * mult))
        if now >= self._state_until:
            self._in_burst = not self._in_burst
            mean = self.burst_mean if self._in_burst else self.burst_mean * (1 - self.burst_frac) / self.burst_frac
            self._state_until = now + self.rng.exponential(mean)
        base = self.rate * mult / (1 - self.burst_frac + self.burst_frac * self.burst_factor)
        return self.rng.exponential(1 / (base * self.burst_factor if self._in_burst else base))

    def _trace_offsets(self) -> list[float]:
        """A random window of the trace with n ~ rate*duration arrivals, rescaled so the window
        spans exactly `duration` seconds. Keeps the trace's burst shape, fixes the mean rate.
        The mix's rate_mult schedule is applied on top by stretching time within each segment."""
        gaps = load_trace_gaps(self.trace)
        n = max(10, int(round(self.rate * self.duration)))
        # Pre-registered rule: of TRACE_CANDIDATES seed-drawn windows, replay the burstiest
        # (highest inter-arrival CV). A random window of 200 requests from BurstGPT is close to
        # Poisson (CV about 1); the trace's burstiness lives in its tail, and that is the test.
        best, best_cv = None, -1.0
        for _ in range(TRACE_CANDIDATES):
            start = int(self.rng.integers(0, len(gaps) - n))
            cand = gaps[start:start + n].astype(float)
            cv = cand.std() / cand.mean() if cand.mean() > 0 else 0.0
            if cv > best_cv:
                best, best_cv = cand, cv
        g = best * (self.duration / best.sum())
        self.trace_cv = float(best_cv)
        offsets, t = [], 0.0
        for gap in g:
            if t >= self.duration:
                break
            offsets.append(t)
            t += gap / self.mix.rate_mult_at(t / self.duration)
        return offsets

    def _day_offsets(self) -> list[float]:
        """One real day of the trace, compressed into `duration` seconds (arrivals: day).
        The seed picks the day among those whose busiest hour has DAY_MIN_PEAK requests or more
        (seed s takes the s-th in one fixed shuffled order, so seeds replay different days).
        Each hour keeps a uniform random subset of its real requests, sized so that the busiest hour
        arrives at `rate` per minute and every other hour in proportion to its real count; arrival
        times within an hour are the real ones, compressed. So the day's shape and the burstiness
        within each hour are the trace's, and the peak load is set by --rate."""
        ts = load_trace_times(self.trace)
        day = (ts // 86400).astype(int)
        hour = ((ts % 86400) // 3600).astype(int)
        days = np.unique(day)
        counts = {d: np.bincount(hour[day == d], minlength=24) for d in days}
        eligible = [d for d in days if counts[d].max() >= DAY_MIN_PEAK and counts[d].min() > 0]
        if not eligible:
            raise ValueError(f"trace {self.trace} has no day with a peak hour of {DAY_MIN_PEAK}+ requests")
        # distinct days per seed: the eligible days in one fixed shuffled order, seed s takes the s-th
        order = np.random.default_rng(0).permutation(len(eligible))
        d = int(eligible[order[(self.seed - 1) % len(eligible)]])
        c = counts[d]
        comp = 86400.0 / self.duration                  # compression factor
        per_hour = self.rate * (3600.0 / comp)          # arrivals in the busiest compressed hour (rate is per s)
        offsets = []
        for h in range(24):
            real = ts[(day == d) & (hour == h)]
            n = int(round(per_hour * c[h] / c.max()))
            n = min(n, len(real))
            if n:
                pick = np.sort(self.rng.choice(len(real), size=n, replace=False))
                offsets.extend(((real[pick] - d * 86400.0) / comp).tolist())
        self.trace_day = d
        self.trace_day_hourly = c.tolist()
        return sorted(o for o in offsets if o < self.duration)

    def schedule(self) -> list[tuple[float, str, int]]:
        """(offset_s, archetype, task_seed) for the whole run, drawn once from the seed."""
        def draw(t):
            weights = self.mix.weights_at(t / self.duration)
            names = list(weights)
            arch = str(self.rng.choice(names, p=np.array([weights[n] for n in names])))
            return (t, arch, int(self.rng.integers(0, 2**31 - 1)))
        if self.arrivals == "trace":
            return [draw(t) for t in self._trace_offsets()]
        if self.arrivals == "day":
            return [draw(t) for t in self._day_offsets()]
        # Poisson and bursty: archetype, task seed, then the gap, in this order. This is the original
        # draw order, so a calibration seed reproduces the same schedule under the current code.
        out, t = [], 0.0
        while t < self.duration:
            out.append(draw(t))
            t += self._next_gap(t)
        return out

    def _frac_now(self) -> float:
        if self._t_start is None:
            return 0.0
        return min(1.0, (time.time() - self._t_start) / self.duration)

    # ---------------------------------------------------------------- run
    async def run(self):
        plan = self.schedule()
        self.log.write(ev="schedule", n_tasks=len(plan), arrivals=self.arrivals, trace=self.trace, trace_cv=self.trace_cv,
                       trace_day=self.trace_day, trace_day_hourly=self.trace_day_hourly,
                       scheduled_mix=self.mix.is_scheduled)
        self._t_start = t_start = time.time()
        for i, (offset, arch_name, task_seed) in enumerate(plan, 1):
            await asyncio.sleep(max(0.0, t_start + offset - time.time()))
            rng = np.random.default_rng(task_seed)
            self.tasks.append(asyncio.create_task(self._agent(f"t{i:05d}", self.w.archetypes[arch_name], rng)))
        await asyncio.gather(*self.tasks, return_exceptions=True)

    async def _agent(self, task_id: str, arch: Archetype, rng: np.random.Generator):
        t0 = time.time()
        steps = arch.steps.sample_int(rng)
        ctx_tokens = arch.initial_ctx.sample_int(rng, lo=8)
        self.log.write(ev="task_submit", task=task_id, arch=arch.name, steps=steps, initial_ctx=ctx_tokens,
                       kind="agent" if arch.is_agent else "chat")
        prompt = self.prompts.make(task_id, ctx_tokens)
        slot = None
        outcome, steps_done, out_tokens = "done", 0, 0
        retries, branches, tool_wait = 0, 0, 0.0
        try:
            async with asyncio.timeout(self.timeout):
                step = 0
                while step < steps:
                    target_out = int(min(arch.max_tokens, max(1, arch.output.sample(rng))))
                    res = await self.sched.submit(task_id, step, prompt, ctx_tokens, target_out,
                                                  arch=arch.name, agent=arch.is_agent)
                    if res.error:
                        outcome = "overflow" if res.error.startswith("http 400") else "error"
                        break
                    slot = res.slot
                    steps_done += 1
                    out_tokens += res.gen_tokens
                    if step == steps - 1:
                        break
                    # branching: the agent discovers more work; remaining steps double
                    if arch.branch_prob and rng.random() < arch.branch_prob:
                        cap = arch.max_steps or steps
                        new_steps = min(cap, steps + (steps - step - 1))
                        if new_steps > steps:
                            branches += 1
                            self.log.write(ev="branch", task=task_id, step=step, steps_from=steps, steps_to=new_steps)
                            steps = new_steps
                    scale = self.delay_scale * self.mix.delay_scale_at(self._frac_now())
                    delay = arch.tool_delay.sample(rng) * scale
                    self.sched.tool_start(task_id, delay, slot)   # the scheduler sees the nominal wait only
                    await asyncio.sleep(delay)
                    tool_wait += delay
                    # tool failures: each retry adds a wait the scheduler was not told about
                    tries = 0
                    while arch.fail_prob and tries < arch.max_retries and rng.random() < arch.fail_prob:
                        tries += 1
                        extra = (arch.retry_delay.sample(rng) if arch.retry_delay else delay) * scale
                        self.log.write(ev="tool_fail", task=task_id, step=step, retry=tries, extra_s=extra)
                        await asyncio.sleep(extra)
                        tool_wait += extra
                    retries += tries
                    growth = int(arch.growth.sample_int(rng, lo=0) * self.growth_scale)
                    ctx_tokens += res.gen_tokens + growth
                    prompt = prompt + res.text + "\n" + self.prompts.make(task_id, growth)
                    step += 1
        except TimeoutError:
            outcome = "timeout"
        finally:
            self.sched.task_done(task_id, slot)
        self.log.write(ev="task_done", task=task_id, arch=arch.name, outcome=outcome,
                       kind="agent" if arch.is_agent else "chat",
                       steps_done=steps_done, steps=steps, dur_s=time.time() - t0,
                       out_tokens=out_tokens, final_ctx=ctx_tokens,
                       tool_wait_s=tool_wait, retries=retries, branches=branches)
