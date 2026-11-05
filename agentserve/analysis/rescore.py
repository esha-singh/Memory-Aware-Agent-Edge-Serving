"""
Rescore stage 1 cells offline with two measurement fixes to the pre-registered reward.

Same formula and weights as agentserve/reward.py:
    r = steps + chat_ok - 5*timeouts - 2*max(0, slowdown - 3)   per 30 s epoch
Two changes to how slowdown is measured:
  1. Timed-out tasks are included. A task that times out enters its type's slowdown median in
     the epoch it times out, like a finished task does.
  2. The denominator is the task's ideal service time: each step's NEW prompt tokens (step 0: the
     whole prompt; later steps: growth since the previous call) at the layout's prefill speed,
     plus generated tokens at the layout's decode speed. Re-prefill after a release is overhead
     and counts in the numerator only. For a timed-out task the denominator covers every step it
     enqueued, including the one it was waiting on.
Layout speeds are one constant per layout, measured over all cells of that layout, so they are
the same for every setting.

Also writes plain per-type counts per cell (completed, timed out, agent steps, chats on time,
median slowdown under the fixed definition).

usage: python -I rescore.py <agentserve dir> <out dir>
"""
import glob, json, math, os, sys
from collections import defaultdict

EPOCH_S, CHAT_TARGET_S = 30.0, 15.0
W = dict(step=1.0, chat=1.0, timeout=5.0, slowdown=2.0, slowdown_free=3.0)


def median(xs):
    xs = sorted(xs); n = len(xs)
    if not n: return float("nan")
    return xs[n // 2] if n % 2 else 0.5 * (xs[n // 2 - 1] + xs[n // 2])


def load(cell):
    return [json.loads(l) for l in open(os.path.join(cell, "events.jsonl"))]


def layout_speeds(cells):
    pt = pm = gt = gm = 0.0
    for c in cells:
        for e in load(c):
            if e.get("ev") == "done" and not e.get("error") and e.get("prompt_ms") and e.get("gen_ms"):
                pt += e["prompt_tokens"] - e.get("cached_tokens", 0); pm += e["prompt_ms"]
                gt += e["gen_tokens"]; gm += e["gen_ms"]
    return pt / pm * 1000, gt / gm * 1000      # tok/s


def score_cell(ev, prefill_tps, decode_tps):
    t0 = next(e["t"] for e in ev if e.get("ev") == "schedule")
    kind, enq, done = {}, defaultdict(dict), defaultdict(dict)
    for e in ev:
        x = e.get("ev")
        if x == "task_submit":
            kind[e["task"]] = e.get("kind")
        elif x == "enqueue":
            enq[e["task"]][e["step"]] = e            # last enqueue of a step wins
        elif x == "done" and not e.get("error"):
            done[e["task"]][e["step"]] = e

    def ideal(task):
        s, prev_end = 0.0, None
        for k in sorted(enq[task]):
            d = done[task].get(k)
            p = (d or enq[task][k])["prompt_tokens"]
            g = d["gen_tokens"] if d else enq[task][k]["max_tokens"]
            new = p if prev_end is None else max(1, p - prev_end)
            s += new / prefill_tps + g / decode_tps
            prev_end = p + g
        return s

    epochs = defaultdict(lambda: dict(steps=0, chat_ok=0, timeouts=0, slow=defaultdict(list)))
    for e in ev:
        if e.get("ev") == "done" and not e.get("error") and not e.get("orphan") and kind.get(e["task"]) == "agent":
            epochs[int((e["t"] - t0) // EPOCH_S)]["steps"] += 1
    per_type = defaultdict(lambda: dict(n=0, done=0, timeout=0, other=0, steps_done=0, steps_planned=0,
                                        chat_ok=0, slow=[]))
    for e in ev:
        if e.get("ev") != "task_done":
            continue
        k = int((e["t"] - t0) // EPOCH_S); ep = epochs[k]; pt = per_type[e["arch"]]
        pt["n"] += 1; pt["steps_done"] += e["steps_done"]; pt["steps_planned"] += e["steps"]
        out = e["outcome"]
        if out == "timeout":
            ep["timeouts"] += 1; pt["timeout"] += 1
        elif out == "done":
            pt["done"] += 1
            if kind.get(e["task"]) == "chat" and e["dur_s"] - e.get("tool_wait_s", 0) <= CHAT_TARGET_S:
                ep["chat_ok"] += 1; pt["chat_ok"] += 1
        else:
            pt["other"] += 1
        if out in ("done", "timeout"):
            svc = ideal(e["task"])
            if svc > 0:
                sd = max(0.0, e["dur_s"] - e.get("tool_wait_s", 0.0)) / svc
                ep["slow"][e["arch"]].append(sd); pt["slow"].append(sd)
    R = 0.0; pen = 0.0; per_epoch = []
    for k in range(max(epochs) + 1):
        ep = epochs[k]
        sl = max((median(v) for v in ep["slow"].values()), default=float("nan"))
        p = W["slowdown"] * max(0.0, sl - W["slowdown_free"]) if sl == sl else 0.0
        pen += p
        r = W["step"] * ep["steps"] + W["chat"] * ep["chat_ok"] - W["timeout"] * ep["timeouts"] - p
        per_epoch.append(r); R += r
    types = {a: dict({k: v for k, v in d.items() if k != "slow"}, slow_med=round(median(d["slow"]), 1),
                     slow_p90=round(sorted(d["slow"])[int(0.9 * (len(d["slow"]) - 1))], 1) if d["slow"] else None)
             for a, d in per_type.items()}
    return dict(R=round(R), slow_pen=round(pen), types=types, epochs=per_epoch)   # epochs sum to R


def main(root, outdir):
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for s in ("stage1_4x4k", "stage1_8x32k"):
        cells = [c for c in sorted(glob.glob(os.path.join(root, "results", s, "*")))
                 if os.path.isdir(c) and json.load(open(os.path.join(c, "meta.json"))).get("wall_s")]
        pf, dc = layout_speeds(cells)
        print(f"{s}: {len(cells)} finished cells, layout speeds prefill {pf:.0f} tok/s, decode {dc:.1f} tok/s")
        for c in cells:
            m = json.load(open(os.path.join(c, "meta.json")))
            r = score_cell(load(c), pf, dc)
            r.update(set=s, mix=m["mix"], cfg=m["policy"].replace("threshold_", ""), cell=os.path.basename(c))
            rows.append(r)
    json.dump(rows, open(os.path.join(outdir, "rescored.json"), "w"), indent=1)
    return rows


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
