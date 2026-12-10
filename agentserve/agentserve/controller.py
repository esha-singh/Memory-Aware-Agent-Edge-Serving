"""
Phase 2: an online controller that picks Baseline 2's knobs (tau, lambda, a) during a run.

Every `decide_every` epochs of 30 s the controller reads the evaluation score of the epochs just
ended (agentserve/score.py, the score of the report), credits it to the arm that was in force,
asks a bandit for the next arm and applies it through ThresholdPolicy.set_params. An arm is one
setting of the baseline grid. The bandit sees one number per decision for the joint choice of
three knobs, nothing per knob or per task type.

Arm statistics are recomputed from the scorer at every decision rather than accumulated, so an
epoch whose score was still provisional when it was first credited (a timed-out task with a
request in flight) is corrected once its last request returns.

Bandits (choose() returns an arm index from the history of (arm, reward, prob) per decision):
  ducb   discounted UCB (Garivier and Moulines 2011): past rewards decay by gamma per decision,
         so the arm means track a drifting workload
  swucb  sliding-window UCB: only the last `window` decisions count
  exp3   EXP3 (Auer et al. 2002) with mixing gamma; rewards are mapped to [0, 1] by the range
         seen so far in the run
  fixed  always the same arm: Baseline 2 run through the controller, a check of the harness
"""
import asyncio
import math
import time

import numpy as np

from agentserve.score import OnlineScorer


def parse_arm(s: str):
    """'tau/lambda/a', e.g. '0/0/none', '3/1/2', 'inf/0/none' -> (tau, lambda, a or None)."""
    t, l, a = s.split("/")
    return (float(t), float(l), None if a in ("none", "") else int(a))


def arm_name(arm):
    t, l, a = arm
    return f"t{t:g}_l{l:g}_a{'none' if a is None else a}"


class Bandit:
    name = "base"

    def __init__(self, n_arms: int):
        self.n = n_arms

    def choose(self, hist: list[tuple[int, float, float]], rng) -> tuple[int, float, dict]:
        """hist: (arm, reward, prob) per past decision, oldest first. Returns (arm, prob, info)."""
        raise NotImplementedError

    def describe(self) -> dict:
        return dict(bandit=self.name)


class Fixed(Bandit):
    name = "fixed"

    def __init__(self, n_arms, arm=0):
        super().__init__(n_arms)
        self.arm = arm

    def choose(self, hist, rng):
        return self.arm, 1.0, {}

    def describe(self):
        return dict(bandit=self.name, fixed_arm=self.arm)


class _UCB(Bandit):
    """UCB on weighted statistics. Unplayed arms first, in order. The bonus is scaled by the
    weighted standard deviation of all rewards seen, so it is in score units whatever the layout.

    robust_k > 0: rewards are clipped to median +- robust_k x scaled MAD of all rewards seen before
    they enter the arm means, and the bonus is scaled by the scaled MAD instead of the standard
    deviation. One epoch that carries another arm's backlog then cannot dominate an arm's mean or
    blow up the bonus for every arm."""

    def __init__(self, n_arms, c=1.0, robust_k=0.0):
        super().__init__(n_arms)
        self.c = float(c)
        self.robust_k = float(robust_k)

    def weights(self, T):
        raise NotImplementedError

    def choose(self, hist, rng):
        T = len(hist)
        played = {a for a, _, _ in hist}
        for i in range(self.n):
            if i not in played:
                return i, 1.0, dict(reason="unplayed")
        w = self.weights(T)
        rs = np.array([r for _, r, _ in hist])
        if self.robust_k > 0:
            med = float(np.median(rs))
            mad = 1.4826 * float(np.median(np.abs(rs - med)))
            sigma = max(1.0, mad)
            rs = np.clip(rs, med - self.robust_k * sigma, med + self.robust_k * sigma)
        else:
            sw = w.sum()
            mu_all = (w * rs).sum() / sw
            sigma = max(1.0, math.sqrt(max(0.0, (w * (rs - mu_all) ** 2).sum() / sw)))
        N = np.zeros(self.n)
        S = np.zeros(self.n)
        for (a, _, _), r, wt in zip(hist, rs, w):
            N[a] += wt
            S[a] += wt * r
        n_tot = max(N.sum(), 1.0)
        idx = np.full(self.n, np.inf)
        mean = np.full(self.n, np.nan)
        for i in range(self.n):
            if N[i] > 1e-9:
                mean[i] = S[i] / N[i]
                idx[i] = mean[i] + self.c * sigma * math.sqrt(2.0 * math.log(max(n_tot, 1.0 + 1e-9)) / N[i])
        a = int(np.argmax(idx))
        return a, 1.0, dict(mean=[None if math.isnan(x) else round(float(x), 1) for x in mean],
                            n=[round(float(x), 2) for x in N],
                            index=[None if math.isinf(x) else round(float(x), 1) for x in idx],
                            sigma=round(sigma, 1))


class DUCB(_UCB):
    name = "ducb"

    def __init__(self, n_arms, c=1.0, gamma=0.9, robust_k=0.0):
        super().__init__(n_arms, c, robust_k)
        self.gamma = float(gamma)

    def weights(self, T):
        return self.gamma ** np.arange(T - 1, -1, -1, dtype=float)

    def describe(self):
        return dict(bandit=self.name, c=self.c, gamma=self.gamma, robust_k=self.robust_k)


class SWUCB(_UCB):
    name = "swucb"

    def __init__(self, n_arms, c=1.0, window=10, robust_k=0.0):
        super().__init__(n_arms, c, robust_k)
        self.window = int(window)

    def weights(self, T):
        w = np.zeros(T)
        w[max(0, T - self.window):] = 1.0
        return w

    def choose(self, hist, rng):
        # an arm that has dropped out of the window counts as unplayed again
        T = len(hist)
        recent = {a for a, _, _ in hist[max(0, T - self.window):]}
        for i in range(self.n):
            if i not in recent:
                return i, 1.0, dict(reason="not in window")
        return super().choose(hist, rng)

    def describe(self):
        return dict(bandit=self.name, c=self.c, window=self.window, robust_k=self.robust_k)


class EXP3(Bandit):
    name = "exp3"

    def __init__(self, n_arms, gamma=0.1):
        super().__init__(n_arms)
        self.gamma = float(gamma)

    def choose(self, hist, rng):
        K = self.n
        if hist:
            rs = [r for _, r, _ in hist]
            lo, hi = min(rs), max(rs)
            span = hi - lo if hi > lo else 1.0
        G = np.zeros(K)                         # importance-weighted cumulative reward in [0, 1] units
        for a, r, p in hist:
            G[a] += ((r - lo) / span) / max(p, 1e-6)
        eta = self.gamma / K
        z = eta * (G - G.max())
        w = np.exp(z)
        probs = (1 - self.gamma) * w / w.sum() + self.gamma / K
        a = int(rng.choice(K, p=probs))
        return a, float(probs[a]), dict(probs=[round(float(x), 3) for x in probs])

    def describe(self):
        return dict(bandit=self.name, gamma=self.gamma)


class LinUCB(Bandit):
    """Contextual bandit (Phase 2, real-world test): a discounted ridge model per arm of the
    decision's reward on the context the decision was made in, and the arm with the highest
    upper confidence bound theta_a . x + c sqrt(x' A_a^-1 x) for the current context x
    (Li et al. 2010, with a discount per decision for drift). Needs per-task credit: the rewards
    are the mean values of the tasks submitted under each decision, and change as they resolve.
    Controller passes rows (x_j, arm_j, r_j) through choose_ctx."""
    name = "linucb"

    def __init__(self, n_arms, c=1.0, gamma=0.95, ridge=1.0):
        super().__init__(n_arms)
        self.c, self.gamma, self.ridge = float(c), float(gamma), float(ridge)

    def choose(self, hist, rng):
        raise RuntimeError("LinUCB needs a context: the controller calls choose_ctx")

    def choose_ctx(self, rows, x, rng):
        x = np.asarray(x, float)
        d = len(x)
        J = len(rows)
        ucb, mean, bonus, n = [], [], [], []
        for a in range(self.n):
            A = self.ridge * np.eye(d)
            b = np.zeros(d)
            k = 0
            for i, (xj, aj, r) in enumerate(rows):
                if aj != a:
                    continue
                w = self.gamma ** (J - 1 - i)
                xj = np.asarray(xj, float)
                A += w * np.outer(xj, xj)
                b += w * r * xj
                k += 1
            Ai = np.linalg.inv(A)
            th = Ai @ b
            m = float(th @ x)
            bo = float(self.c * np.sqrt(max(0.0, x @ Ai @ x)))
            mean.append(m); bonus.append(bo); ucb.append(m + bo); n.append(k)
        untried = [a for a in range(self.n) if n[a] == 0]
        if untried:      # each arm once first, as the UCB bandits do: an untried arm's bonus alone
            a = int(untried[int(rng.integers(len(untried)))])   # is smaller than a typical reward
        else:
            best = max(ucb)
            ties = [a for a in range(self.n) if ucb[a] >= best - 1e-9]
            a = int(ties[int(rng.integers(len(ties)))])
        return a, 1.0, dict(ucb=[round(u, 3) for u in ucb], mean=[round(m, 3) for m in mean],
                            n_arm=n, context=[round(float(v), 3) for v in x])

    def describe(self):
        return dict(bandit=self.name, c=self.c, gamma=self.gamma, ridge=self.ridge)


def make_bandit(name, n_arms, c=1.0, gamma=0.9, window=10, exp3_gamma=0.1, fixed_arm=0, robust_k=0.0) -> Bandit:
    if name == "ducb":
        return DUCB(n_arms, c=c, gamma=gamma, robust_k=robust_k)
    if name == "swucb":
        return SWUCB(n_arms, c=c, window=window, robust_k=robust_k)
    if name == "exp3":
        return EXP3(n_arms, gamma=exp3_gamma)
    if name == "fixed":
        return Fixed(n_arms, arm=fixed_arm)
    if name == "linucb":
        return LinUCB(n_arms, c=c, gamma=gamma)
    raise ValueError(f"unknown bandit {name}")


class Controller:
    """Runs alongside the scheduler. Epoch k is [t0 + 30k, t0 + 30(k+1)), t0 = the schedule row,
    the same epochs as the score. Decision j covers epochs [j*d, (j+1)*d), d = decide_every.

    shape_w (Phase 2 reward shaping): weights of a backlog potential Phi(s) = w . backlog(s), the
    features of OnlineScorer.backlog, fitted offline as the score still to come from state s
    (scripts/fit_value.py). Decision j is then credited r_j + Phi(s_{j+1}) - Phi(s_j), with s_j the
    backlog when decision j was made. The potential has no constant term, so Phi = 0 when the
    system is empty, at the start and end of a run, and the shaped credits of a run sum to its
    score: shaping only moves the cost of a backlog to the decision that built it
    (Ng, Harada and Russell 1999).

    shape_deadline > 0 adds -shape_deadline x (waiting agents the deadline gate projects to miss the
    timeout at the limit in force) to the potential: the timeout penalty is charged when the
    timeout becomes likely, not 15 minutes later. Needs the deadline gate on (it computes the
    projection). That term is 0 once no agent waits, so the run's credits still sum to its score."""

    def __init__(self, scorer: OnlineScorer, policy, arms, bandit: Bandit, log, decide_every=1,
                 seed=0, margin_s=0.2, shape_w=None, timeout_s=900.0, shape_deadline=0.0,
                 credit="epoch", w_slow=1.0):
        self.scorer = scorer
        self.policy = policy
        self.arms = arms
        self.bandit = bandit
        self.log = log
        self.d = int(decide_every)
        self.rng = np.random.default_rng(seed)
        self.margin_s = float(margin_s)
        self.decisions: list[tuple[int, float]] = []   # (arm, prob) per decision
        self.shape_w = None if shape_w is None else np.asarray(shape_w, float)
        self.timeout_s = float(timeout_s)
        self.shape_deadline = float(shape_deadline)
        self.phi: list[float] = []             # potential at each decision
        self._stop = False
        # credit="task": each task is credited to the decision in force when it was submitted, with
        # its own outcome: agent steps done (or 1 for a chat answered within the chat target), -5 if
        # it timed out, -w_slow x max(0, slowdown - 3). An unresolved task counts provisionally as its
        # steps so far - 5 x age / timeout. Decision j's reward is the mean over its tasks; decisions
        # with no tasks (the drain) are left out of the bandit's history.
        self.credit = credit
        self.w_slow = float(w_slow)
        self._task_j: dict[str, int] = {}      # task -> decision index at submit
        self._task_v: dict[str, float] = {}    # resolved task -> value
        self._task_steps: dict[str, int] = {}  # agent task -> steps done so far
        self._task_t: dict[str, float] = {}    # task -> submit time
        self._task_agent: dict[str, bool] = {}
        # contextual bandit: recent arrivals, tool calls and tool failures, and the context of each decision
        self._recent_sub: list[tuple[float, bool]] = []
        self._recent_tool: list[float] = []
        self._recent_fail: list[float] = []
        self.ctx: list[list[float]] = []

    def _apply(self, i):
        t, l, a = self.arms[i]
        self.policy.set_params(threshold=t, lane_share=l, admit_limit=-1 if a is None else a)

    def feed_task(self, e):
        x = e.get("ev")
        if x == "tool_start":
            self._recent_tool.append(e["t"])
        elif x == "tool_fail":
            self._recent_fail.append(e["t"])
        if x == "task_submit":
            self._recent_sub.append((e["t"], e.get("kind") == "agent"))
            self._task_j[e["task"]] = max(0, len(self.decisions) - 1)
            self._task_t[e["task"]] = e["t"]
            self._task_agent[e["task"]] = e.get("kind") == "agent"
        elif x == "done" and not e.get("error") and not e.get("orphan") and self._task_agent.get(e.get("task")):
            self._task_steps[e["task"]] = self._task_steps.get(e["task"], 0) + 1
        elif x == "task_done" and e["task"] in self._task_j and e.get("outcome") in ("done", "timeout"):
            from agentserve.score import CHAT_TARGET_S
            busy = max(0.0, e["dur_s"] - e.get("tool_wait_s", 0.0))
            svc = self.scorer._ideal(e["task"])
            sd = busy / svc if svc > 0 else 0.0
            if self._task_agent.get(e["task"]):
                v = float(e.get("steps_done", self._task_steps.get(e["task"], 0)))
            else:
                v = 1.0 if e["outcome"] == "done" and busy <= CHAT_TARGET_S else 0.0
            v -= 5.0 * (e["outcome"] == "timeout") + self.w_slow * max(0.0, sd - 3.0)
            self._task_v[e["task"]] = v

    def _task_hist(self):
        now = time.time()
        S = [0.0] * len(self.decisions)
        n = [0] * len(self.decisions)
        for task, j in self._task_j.items():
            if j >= len(S):
                continue
            if task in self._task_v:
                v = self._task_v[task]
            else:
                v = self._task_steps.get(task, 0) - 5.0 * min(1.0, (now - self._task_t[task]) / self.timeout_s)
            S[j] += v
            n[j] += 1
        return [(a, S[j] / n[j], p) for j, (a, p) in enumerate(self.decisions) if n[j] > 0]

    CONTEXT = ["bias", "arrivals_per_min/20", "agent_share", "tool_fail_rate*5", "waiting_agents/10",
               "waiting_chats/10", "waiting_age/5", "running_agents/4"]
    CONTEXT_WINDOW_S = 120.0

    def _context(self, now):
        """Signals at a decision, on fixed scales (CONTEXT): arrivals and agent share over the
        last CONTEXT_WINDOW_S, tool failures per tool call over the same window, and the backlog
        now (OnlineScorer.backlog: waiting agents and chats, their summed age in timeouts,
        running agents)."""
        lo = now - self.CONTEXT_WINDOW_S
        sub = [ag for t, ag in self._recent_sub if t >= lo]
        tools = sum(1 for t in self._recent_tool if t >= lo)
        fails = sum(1 for t in self._recent_fail if t >= lo)
        wa, wc, ra, rc, age = self.scorer.backlog(now, self.timeout_s)
        return [1.0, len(sub) / (self.CONTEXT_WINDOW_S / 60.0) / 20.0, (sum(sub) / len(sub)) if sub else 0.0,
                5.0 * fails / max(1, tools), wa / 10.0, wc / 10.0, age / 5.0, ra / 4.0]

    def _task_rows(self):
        """(context, arm, reward) per decision with tasks, under per-task credit."""
        now = time.time()
        S = [0.0] * len(self.decisions)
        n = [0] * len(self.decisions)
        for task, j in self._task_j.items():
            if j >= len(S):
                continue
            v = self._task_v[task] if task in self._task_v else \
                self._task_steps.get(task, 0) - 5.0 * min(1.0, (now - self._task_t[task]) / self.timeout_s)
            S[j] += v
            n[j] += 1
        return [(self.ctx[j], a, S[j] / n[j]) for j, (a, p) in enumerate(self.decisions) if n[j] > 0 and j < len(self.ctx)]

    def _hist(self):
        if self.credit == "task":
            return self._task_hist()
        out = []
        for j, (a, p) in enumerate(self.decisions):
            r = sum(self.scorer.epoch(k)["reward"] for k in range(j * self.d, (j + 1) * self.d))
            if self.phi and j + 1 < len(self.phi):
                r += self.phi[j + 1] - self.phi[j]
            out.append((a, r, p))
        return out

    def _decide(self, j):
        t_c = time.perf_counter()
        phi = None
        if self.shape_w is not None or self.shape_deadline > 0:
            phi = 0.0
            if self.shape_w is not None:
                phi += float(self.shape_w @ np.asarray(self.scorer.backlog(time.time(), self.timeout_s)))
            if self.shape_deadline > 0:          # each projected timeout costs its penalty now
                phi -= self.shape_deadline * getattr(self.policy, "proj_miss", 0)
            self.phi.append(phi)
        hist = self._hist()
        drain = (self.credit == "task" and j > 0 and hist
                 and not any(jj == len(self.decisions) - 1 for jj in self._task_j.values()))
        if drain:   # no task arrived under the last decision: arrivals are over, keep the best arm so far
            means = {}
            for arm, r, _ in hist:
                means.setdefault(arm, []).append(r)
            a = max(means, key=lambda k: sum(means[k]) / len(means[k]))
            p, info = 1.0, dict(reason="drain: best mean", mean={str(k): round(sum(v) / len(v), 3) for k, v in means.items()})
        elif isinstance(self.bandit, LinUCB):
            x = self._context(time.time())
            a, p, info = self.bandit.choose_ctx(self._task_rows(), x, self.rng)
        else:
            a, p, info = self.bandit.choose(hist, self.rng)
        if isinstance(self.bandit, LinUCB):
            self.ctx.append(self._context(time.time()) if drain else info["context"])
        ms = 1000 * (time.perf_counter() - t_c)
        self._apply(a)
        self.decisions.append((a, p))
        last = hist[-1] if hist else None
        gate = self.policy.effective_admit_limit() if hasattr(self.policy, "effective_admit_limit") else None
        self.log.write(ev="ctrl", decision=j, first_epoch=j * self.d, arm=a, arm_name=arm_name(self.arms[a]), gate=gate,
                       prob=p, prev_arm=None if last is None else last[0],
                       prev_reward=None if last is None else last[1],
                       pending=sum(self.scorer.pending(k) for k in range((j - 1) * self.d, j * self.d)) if j else 0,
                       phi=phi, deadline_gate=getattr(self.policy, "gate_need", None),
                       proj_miss=getattr(self.policy, "proj_miss", None),
                       overhead_ms=ms, **info)

    async def run(self):
        while self.scorer.t0 is None and not self._stop:
            await asyncio.sleep(0.05)
        if self._stop:
            return
        t0 = self.scorer.t0
        self._decide(0)
        j = 1
        while not self._stop:
            await asyncio.sleep(max(0.0, t0 + j * self.d * self.scorer.epoch_s + self.margin_s - time.time()))
            if self._stop:
                break
            self._decide(j)
            j += 1

    def stop(self):
        self._stop = True

    def describe(self) -> dict:
        return dict(arms=[arm_name(a) for a in self.arms], decide_every=self.d,
                    shape_w=None if self.shape_w is None else [float(x) for x in self.shape_w],
                    shape_deadline=self.shape_deadline, credit=self.credit, w_slow=self.w_slow,
                    **self.bandit.describe())


# -- Phase 2, the controller of the Phase 1 report (Section "Phase 2", Algorithm) ------------------

def _norm(rs):
    """Map rewards to [0, 1] by the range seen so far in the run."""
    lo, hi = min(rs), max(rs)
    span = hi - lo if hi > lo else 1.0
    return [(r - lo) / span for r in rs]


class _Position:
    """One task type's learner: a mixture of three experts over its arms (UCB for exploration under
    noise, EXP3 for robustness to adversarial shifts, FTRL on discounted gains to track the recent
    trajectory), combined EXP4-style: the arm is drawn from the expert-weighted vote, and each
    expert's weight grows with the importance-weighted reward of the arms it voted for.

    hist rows are (arm, reward, q, sampled): reward is this position's credit for a decision, q
    the probability the vote gave the arm, sampled whether the position re-chose at that decision
    (with the local search only one position re-chooses per decision; the others keep their arm,
    and those decisions only enter the UCB statistics)."""

    EXPERTS = ("ucb", "exp3", "ftrl")

    def __init__(self, arch, n_arms, ucb_c=1.0, ucb_gamma=0.9, exp3_gamma=0.1, ftrl_discount=0.9,
                 meta_eta=0.5, floor=0.05, first_arm=0):
        self.arch = arch
        self.n = n_arms
        self.ucb_c, self.ucb_gamma = float(ucb_c), float(ucb_gamma)
        self.exp3_gamma, self.ftrl_discount = float(exp3_gamma), float(ftrl_discount)
        self.meta_eta, self.floor = float(meta_eta), float(floor)
        self.first_arm = int(first_arm)
        self.hist: list[tuple[int, float, float, bool]] = []

    def _ucb(self):
        T = len(self.hist)
        played = {a for a, _, _, _ in self.hist}
        order = [self.first_arm] + [i for i in range(self.n) if i != self.first_arm]
        p = np.zeros(self.n)
        for i in order:                         # unplayed arms first, the warm-start arm first of all
            if i not in played:
                p[i] = 1.0
                return p, None
        w = self.ucb_gamma ** np.arange(T - 1, -1, -1, dtype=float)
        rs = np.array([r for _, r, _, _ in self.hist])
        sw = w.sum()
        mu = (w * rs).sum() / sw
        sigma = max(1e-3, math.sqrt(max(0.0, (w * (rs - mu) ** 2).sum() / sw)))
        N, S = np.zeros(self.n), np.zeros(self.n)
        for (a, _, _, _), r, wt in zip(self.hist, rs, w):
            N[a] += wt
            S[a] += wt * r
        idx = np.array([S[i] / N[i] + self.ucb_c * sigma * math.sqrt(2 * math.log(max(N.sum(), 1.0 + 1e-9)) / N[i])
                        if N[i] > 1e-9 else np.inf for i in range(self.n)])
        p[int(np.argmax(idx))] = 1.0
        return p, idx

    def _gains(self, discount):
        G = np.zeros(self.n)
        for a, r, q, s in self.hist:
            if s:
                G *= discount
                G[a] += r / max(q, 1e-6)
        return G

    def _exp3(self):
        G = self._gains(1.0)
        eta = self.exp3_gamma / self.n
        w = np.exp(eta * (G - G.max()))
        return (1 - self.exp3_gamma) * w / w.sum() + self.exp3_gamma / self.n

    def _ftrl(self):
        G = self._gains(self.ftrl_discount)
        t = max(1, sum(1 for h in self.hist if h[3]))
        eta = math.sqrt(2 * math.log(max(self.n, 2)) / (self.n * t))
        w = np.exp(eta * (G - G.max()))
        return w / w.sum()

    def vote(self):
        """(q, expert probabilities, expert weights): q is the mixture the arm is drawn from."""
        P = {}
        P["ucb"], idx = self._ucb()
        P["exp3"], P["ftrl"] = self._exp3(), self._ftrl()
        # expert weights: exp(eta x importance-weighted reward of each expert's votes), past sampled decisions
        score = np.zeros(len(self.EXPERTS))
        for row, past in zip(self.hist, getattr(self, "_past_votes", [])):
            a, r, q, s = row
            if s and past is not None:
                score += np.array([r * past[e][a] / max(q, 1e-6) for e in self.EXPERTS])
        n_s = max(1, sum(1 for h in self.hist if h[3]))
        z = self.meta_eta / math.sqrt(n_s) * score
        W = np.exp(z - z.max())
        W /= W.sum()
        q = sum(W[i] * P[e] for i, e in enumerate(self.EXPERTS))
        q = (1 - self.floor) * q + self.floor / self.n
        return q / q.sum(), P, W, idx

    def record(self, arm, reward, q, sampled, votes):
        self.hist.append((arm, reward, q, sampled))
        if not hasattr(self, "_past_votes"):
            self._past_votes = []
        self._past_votes.append(votes)


class PerTypeController(Controller):
    """The controller of the Phase 1 report's Phase 2 section, in the form it was built:

      position   an agent task type of the mix; chats are never limited and keep tau = chat_tau
      arm        a per-type setting (tau, admission limit for that type); lane share is global
      feedback   one number per decision, the score of its epochs, the same for every position
                 (full-bandit feedback: no credit per position)
      learner    per position a mixture of UCB, EXP3 and FTRL experts (_Position)
      coupling   a Lagrangian price mu on the slot budget: each position's credit is the normalised
                 score minus mu x (slots its arm claims) / N, and mu rises while the arms together
                 claim more than N slots (a type with no limit claims N), falls when they claim less
      local search  after the first decision, one position re-chooses per decision, in turn, so the
                 score of a decision reflects one change
      warm start  every position starts on, and first tries, the arm of the best single setting

    It does not use the deadline gate or reward shaping: it is the controller as proposed.

    credit="task" (added 2026-12-10) changes only the reward: a decision's feedback is the mean value
    of the tasks submitted while it was in force (Controller.feed_task, the per-task credit of the
    bandits) instead of the score of its epochs, still the same number for every position. Decisions
    with no tasks are left out, and once arrivals stop (no task under the last decision) each position
    keeps the arm with its best mean credit, as the per-task bandit does."""

    def __init__(self, scorer, policy, positions, arms, log, n_slots, decide_every=1, seed=0,
                 margin_s=0.2, chat_tau=1.0, dual_eta=0.1, first_arm=0, local_search=True,
                 credit="epoch", w_slow=1.0, timeout_s=900.0, **pos_kw):
        super().__init__(scorer, policy, arms, Fixed(len(arms)), log, decide_every=decide_every,
                         seed=seed, margin_s=margin_s, credit=credit, w_slow=w_slow, timeout_s=timeout_s)
        self.positions = [_Position(p, len(arms), first_arm=first_arm, **pos_kw) for p in positions]
        self.n_slots = int(n_slots)
        self.chat_tau = float(chat_tau)
        self.dual_eta = float(dual_eta)
        self.first_arm = int(first_arm)
        self.local_search = bool(local_search)
        self.mu = 0.0
        self.cur = [self.first_arm] * len(self.positions)
        self.joint: list[tuple[list[int], list[float], list[bool], list]] = []   # per decision: arms, q, sampled, votes
        self.raw: list[float] = []

    def _claim(self, arm):
        a = self.arms[arm][1]
        return self.n_slots if a is None else min(a, self.n_slots)

    def _apply_joint(self, arms):
        thr = {"*": self.chat_tau}
        lim = {}
        for pos, i in zip(self.positions, arms):
            t, a = self.arms[i]
            thr[pos.arch] = t
            if a is not None:
                lim[pos.arch] = a
        self.policy.set_params(threshold=thr, admit_limit=lim if lim else -1)

    def _decide(self, j):
        t_c = time.perf_counter()
        # credit the decision that just ended (j - 1) to every position
        drain = False
        if j > 0:
            # rebuild position histories from scratch: rewards are renormalised and late rows corrected
            if self.credit == "task":
                now = time.time()
                S, n = [0.0] * len(self.joint), [0] * len(self.joint)
                for task, i in self._task_j.items():
                    if i < len(S):
                        S[i] += self._task_v[task] if task in self._task_v else \
                            self._task_steps.get(task, 0) - 5.0 * min(1.0, (now - self._task_t[task]) / self.timeout_s)
                        n[i] += 1
                rows = [(i, S[i] / n[i]) for i in range(len(S)) if n[i]]
                drain = n[-1] == 0
            else:
                rows = [(i, sum(self.scorer.epoch(k)["reward"] for k in range(i * self.d, (i + 1) * self.d)))
                        for i in range(len(self.joint))]
            self.raw = [r for _, r in rows]
            nr = _norm(self.raw) if self.raw else []
            claims = [sum(self._claim(a) for a in arms) for arms, _, _, _ in self.joint]
            self.mu = max(0.0, self.mu + self.dual_eta * (claims[-1] - self.n_slots) / self.n_slots)
            for p_i, pos in enumerate(self.positions):
                pos.hist, pos._past_votes = [], []
                for (i, _), r in zip(rows, nr):
                    arms, qs, smp, votes = self.joint[i]
                    credit = r - self.mu * self._claim(arms[p_i]) / self.n_slots
                    pos.record(arms[p_i], credit, qs[p_i], smp[p_i], votes[p_i])
        # choose: at decision 0 every position starts on the warm-start arm; then one position per decision
        new = list(self.cur)
        qs, smp, votes, infos = [1.0] * len(self.positions), [False] * len(self.positions), [None] * len(self.positions), []
        if j > 0 and drain:   # arrivals are over: every position keeps the arm with its best mean credit
            for p_i, pos in enumerate(self.positions):
                means = {}
                for arm, r, _, _ in pos.hist:
                    means.setdefault(arm, []).append(r)
                if means:
                    new[p_i] = max(means, key=lambda k: sum(means[k]) / len(means[k]))
            infos.append(dict(reason="drain: best mean credit per position"))
        elif j > 0:
            movers = [(j - 1) % len(self.positions)] if self.local_search else range(len(self.positions))
            for p_i in movers:
                pos = self.positions[p_i]
                q, P, W, idx = pos.vote()
                a = int(self.rng.choice(pos.n, p=q))
                new[p_i], qs[p_i], smp[p_i], votes[p_i] = a, float(q[a]), True, P
                infos.append(dict(position=pos.arch, q=[round(float(x), 3) for x in q],
                                  expert_w={e: round(float(w), 3) for e, w in zip(pos.EXPERTS, W)},
                                  ucb_index=None if idx is None else [None if math.isinf(x) else round(float(x), 3) for x in idx]))
        self.cur = new
        self._apply_joint(new)
        self.joint.append((list(new), qs, smp, votes))
        self.decisions.append((0, 1.0))   # feed_task indexes tasks by len(self.decisions)
        ms = 1000 * (time.perf_counter() - t_c)
        self.log.write(ev="ctrl", decision=j, first_epoch=j * self.d,
                       arms={pos.arch: arm_name((self.arms[a][0], 1, self.arms[a][1])) for pos, a in zip(self.positions, new)},
                       prev_reward=self.raw[-1] if self.raw else None, mu=round(self.mu, 4),
                       votes=infos, overhead_ms=ms)

    def describe(self):
        p0 = self.positions[0] if self.positions else None
        return dict(controller="pertype", positions=[p.arch for p in self.positions],
                    type_arms=[f"{t:g}/{'none' if a is None else a}" for t, a in self.arms],
                    decide_every=self.d, chat_tau=self.chat_tau, dual_eta=self.dual_eta,
                    first_arm=self.first_arm, local_search=self.local_search, n_slots=self.n_slots,
                    credit=self.credit, w_slow=self.w_slow,
                    **({} if p0 is None else dict(ucb_c=p0.ucb_c, ucb_gamma=p0.ucb_gamma, exp3_gamma=p0.exp3_gamma,
                                                  ftrl_discount=p0.ftrl_discount, meta_eta=p0.meta_eta, floor=p0.floor)))


class CapController(Controller):
    """The adaptive cap of the proposal: every epoch a discounted UCB bandit picks the concurrency cap
    K (in-flight requests) from a few values, warm-started at the slot count (Phase 1's best K). The
    reward is the proposal's, not the report's score: tasks completed in the epoch, scaled down by
    target / p99 when the p99 task time of the tasks completed in the epoch exceeds the target.
    Slots are held through tool waits (FIFO hold, Baseline 1), as in the proposal; memory is bounded
    by the static per-slot KV, so the gate of the proposal is implicit."""

    def __init__(self, scorer, sched, caps, log, decide_every=1, seed=0, margin_s=0.2, p99_target_s=300.0,
                 c=1.0, gamma=0.9):
        super().__init__(scorer, sched.policy, caps, DUCB(len(caps), c=c, gamma=gamma), log,
                         decide_every=decide_every, seed=seed, margin_s=margin_s)
        self.sched = sched
        self.p99_target_s = float(p99_target_s)
        self._done = {}                         # epoch -> list of task durations (completed tasks)

    def feed(self, e):
        if e.get("ev") == "task_done" and e.get("outcome") == "done" and self.scorer.t0 is not None:
            self._done.setdefault(self.scorer.epoch_of(e["t"]), []).append(float(e.get("dur_s", 0.0)))

    def reward(self, k):
        d = self._done.get(k, [])
        if not d:
            return 0.0
        p99 = float(np.percentile(d, 99))
        return len(d) * (1.0 if p99 <= self.p99_target_s else self.p99_target_s / p99)

    def _apply(self, i):
        self.sched.state.K = int(self.arms[i])

    def _hist(self):
        return [(a, sum(self.reward(k) for k in range(j * self.d, (j + 1) * self.d)), p)
                for j, (a, p) in enumerate(self.decisions)]

    def _decide(self, j):
        t_c = time.perf_counter()
        hist = self._hist()
        a, p, info = self.bandit.choose(hist, self.rng)
        self._apply(a)
        self.decisions.append((a, p))
        self.log.write(ev="ctrl", decision=j, first_epoch=j * self.d, arm=a, cap=int(self.arms[a]),
                       prev_reward=hist[-1][1] if hist else None,
                       overhead_ms=1000 * (time.perf_counter() - t_c), **info)

    def describe(self):
        return dict(controller="adaptcap", caps=[int(x) for x in self.arms], decide_every=self.d,
                    p99_target_s=self.p99_target_s, **self.bandit.describe())
