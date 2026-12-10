from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml


@dataclass
class Dist:
    spec: dict

    def sample(self, rng: np.random.Generator) -> float:
        d = self.spec["dist"]
        if d == "const":
            return float(self.spec["v"])
        if d == "lognormal":
            x = rng.lognormal(np.log(self.spec["median"]), self.spec["sigma"])
            return float(min(x, self.spec.get("cap", np.inf)))
        if d == "pareto":
            x = self.spec["xm"] * (1 + rng.pareto(self.spec["alpha"]))
            return float(min(x, self.spec.get("cap", np.inf)))
        raise ValueError(f"unknown dist {d}")

    def sample_int(self, rng, lo=1) -> int:
        return int(max(lo, round(self.sample(rng))))


def as_dist(v) -> Dist:
    """Accept a bare number (constant) or a {dist: ...} spec."""
    return Dist(v if isinstance(v, dict) else {"dist": "const", "v": v})


@dataclass
class Archetype:
    name: str
    initial_ctx: Dist
    output: Dist
    max_tokens: int
    steps: Dist
    tool_delay: Dist
    growth: Dist
    note: str = ""
    # Evaluation-workload fields. All optional; the calibration archetypes leave them at their defaults.
    fail_prob: float = 0.0           # per tool call: probability the tool fails and is retried
    retry_delay: Dist | None = None  # extra wait per retry; the scheduler is not told about it
    max_retries: int = 2
    branch_prob: float = 0.0         # per step: probability the remaining steps double
    max_steps: int | None = None     # cap on steps after branching
    kind: str = ""                   # "chat" or "agent"; derived from steps when empty

    @property
    def is_agent(self) -> bool:
        if self.kind:
            return self.kind == "agent"
        s = self.steps.spec
        return not (s["dist"] == "const" and float(s["v"]) <= 1)


@dataclass
class Segment:
    """One piece of a mix schedule: from `at` (fraction of the run) use these settings."""
    at: float
    weights: dict | None = None
    delay_scale: float | None = None
    rate_mult: float | None = None


@dataclass
class Mix:
    name: str
    weights: dict
    shift_at: float | None = None
    shift_to: dict | None = None
    schedule: list[Segment] = field(default_factory=list)
    arrivals: str | None = None      # None (CLI decides), "poisson", "bursty", "trace" or "day"
    trace: str | None = None         # path of an arrival trace CSV for arrivals: trace
    layout: str = ""                 # documentation only: which server layout the mix is meant for
    note: str = ""

    def _segment(self, frac: float) -> list[Segment]:
        return [s for s in self.schedule if frac >= s.at]

    def weights_at(self, frac: float) -> dict:
        if self.shift_at is not None and frac >= self.shift_at:
            return self.shift_to
        w = self.weights
        for s in self._segment(frac):
            if s.weights is not None:
                w = s.weights
        return w

    def delay_scale_at(self, frac: float) -> float:
        v = 1.0
        for s in self._segment(frac):
            if s.delay_scale is not None:
                v = s.delay_scale
        return v

    def rate_mult_at(self, frac: float) -> float:
        v = 1.0
        for s in self._segment(frac):
            if s.rate_mult is not None:
                v = s.rate_mult
        return v

    @property
    def is_scheduled(self) -> bool:
        return bool(self.schedule) or self.shift_at is not None


@dataclass
class Workload:
    archetypes: dict = field(default_factory=dict)
    mixes: dict = field(default_factory=dict)


def _archetype(name: str, a: dict) -> Archetype:
    return Archetype(
        name=name,
        initial_ctx=as_dist(a["initial_ctx"]),
        output=Dist(a["output"]),
        max_tokens=a["max_tokens"],
        steps=as_dist(a["steps"]),
        tool_delay=as_dist(a["tool_delay"]),
        growth=as_dist(a["growth"]),
        note=a.get("note", ""),
        fail_prob=float(a.get("fail_prob", 0.0)),
        retry_delay=as_dist(a["retry_delay"]) if "retry_delay" in a else None,
        max_retries=int(a.get("max_retries", 2)),
        branch_prob=float(a.get("branch_prob", 0.0)),
        max_steps=a.get("max_steps"),
        kind=a.get("kind", ""),
    )


def _mix(name: str, m: dict, root: Path) -> Mix:
    sched = [Segment(float(s["at"]), s.get("weights"), s.get("delay_scale"), s.get("rate_mult"))
             for s in m.get("schedule", [])]
    sched.sort(key=lambda s: s.at)
    trace = m.get("trace")
    if trace and not Path(trace).is_absolute():
        trace = str((root / trace).resolve())
    return Mix(name, m["weights"], m.get("shift_at"), m.get("shift_to"), sched,
               m.get("arrivals"), trace, m.get("layout", ""), m.get("note", ""))


def load_workload(root: Path) -> Workload:
    """
    archetypes.yaml and mixes.yaml are the calibration workload. Any other *.yaml in the directory
    with top-level `archetypes:` and/or `mixes:` keys (eval.yaml) is merged on top.
    """
    root = Path(root)
    w = Workload()
    for name, a in yaml.safe_load((root / "archetypes.yaml").read_text()).items():
        w.archetypes[name] = _archetype(name, a)
    for name, m in yaml.safe_load((root / "mixes.yaml").read_text()).items():
        w.mixes[name] = _mix(name, m, root)
    for extra in sorted(root.glob("*.yaml")):
        if extra.name in ("archetypes.yaml", "mixes.yaml"):
            continue
        doc = yaml.safe_load(extra.read_text()) or {}
        for name, a in (doc.get("archetypes") or {}).items():
            w.archetypes[name] = _archetype(name, a)
        for name, m in (doc.get("mixes") or {}).items():
            w.mixes[name] = _mix(name, m, root)
    for m in w.mixes.values():
        for frac in (0.0, 0.5, 0.999):
            missing = [k for k in m.weights_at(frac) if k not in w.archetypes]
            if missing:
                raise ValueError(f"mix {m.name} names unknown archetypes {missing}")
    return w
