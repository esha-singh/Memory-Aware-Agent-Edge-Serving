"""Pull SWE-agent trajectories and fit per-step context growth. Tokens via the running llama-server."""
import json
import random
import sys
import urllib.request

import numpy as np

API = ("https://datasets-server.huggingface.co/rows?dataset=nebius/SWE-agent-trajectories"
       "&config=default&split=train&offset={off}&length=100")
TOK = "http://localhost:18080/tokenize"
out_raw = sys.argv[1]
n_pages = int(sys.argv[2]) if len(sys.argv) > 2 else 3


def post_json(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def ntok(text):
    return len(post_json(TOK, {"content": text})["tokens"])


trajs = []
for page in range(n_pages):
    with urllib.request.urlopen(API.format(off=page * 100), timeout=300) as r:
        rows = json.load(r)["rows"]
    for row in rows:
        r = row["row"]
        steps, init = [], 0
        for m in r["trajectory"]:
            txt = m.get("text") or m.get("system_prompt") or ""
            if m["role"] == "system":
                init += len(txt)
            elif m["role"] == "user" and not steps:
                init += len(txt)                      # issue statement before the first action
            elif m["role"] == "ai":
                steps.append({"ai": len(txt), "obs": 0})
            elif m["role"] == "user" and steps:
                steps[-1]["obs"] += len(txt)          # tool observation after the action
        trajs.append(dict(instance=r["instance_id"], model=r["model_name"], exit=r["exit_status"],
                          init_chars=init, steps=steps))
    print(f"page {page} done, {len(trajs)} trajectories", file=sys.stderr)

with open(out_raw, "w") as f:
    for t in trajs:
        f.write(json.dumps(t) + "\n")

# chars-per-token ratio from a sample of real messages, tokenized by our model
random.seed(0)
sample_texts = []
with urllib.request.urlopen(API.format(off=0), timeout=300) as r:
    for row in json.load(r)["rows"][:20]:
        for m in row["row"]["trajectory"]:
            txt = m.get("text") or m.get("system_prompt") or ""
            if len(txt) > 20:
                sample_texts.append(txt)
sample_texts = random.sample(sample_texts, min(300, len(sample_texts)))
ratio = sum(len(t) for t in sample_texts) / sum(ntok(t) for t in sample_texts)


def q(a, ps=(50, 90, 99)):
    a = np.asarray(a, float)
    return {f"p{p}": int(np.percentile(a, p)) for p in ps} | {"mean": int(a.mean()), "n": len(a)}


def lognormal_fit(a):
    a = np.log(np.asarray(a, float).clip(1))
    return {"median": int(np.exp(a.mean())), "sigma": round(float(a.std()), 2)}


t2 = lambda chars: chars / ratio  # noqa: E731
n_steps = [len(t["steps"]) for t in trajs]
init_tok = [t2(t["init_chars"]) for t in trajs]
ai_tok = [t2(s["ai"]) for t in trajs for s in t["steps"]]
obs_tok = [t2(s["obs"]) for t in trajs for s in t["steps"]]
growth = [t2(s["ai"] + s["obs"]) for t in trajs for s in t["steps"]]
peak = [t2(t["init_chars"] + sum(s["ai"] + s["obs"] for s in t["steps"])) for t in trajs]

fits = {
    "source": f"nebius/SWE-agent-trajectories, first {len(trajs)} rows; chars/token={ratio:.2f} from Llama-3.2-1B tokenizer",
    "models": sorted({t["model"] for t in trajs}),
    "steps_per_task": q(n_steps) | {"lognormal": lognormal_fit(n_steps)},
    "initial_ctx_tokens": q(init_tok),
    "ai_output_tokens_per_step": q(ai_tok) | {"lognormal": lognormal_fit(ai_tok)},
    "tool_observation_tokens_per_step": q(obs_tok) | {"lognormal": lognormal_fit(obs_tok)},
    "growth_tokens_per_step": q(growth) | {"lognormal": lognormal_fit(growth)},
    "peak_context_tokens_no_truncation": q(peak),
}
print(json.dumps(fits, indent=1))
