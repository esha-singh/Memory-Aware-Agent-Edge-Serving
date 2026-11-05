"""Token-length and turn statistics for a WildChat sample, tokenized by the running llama-server."""
import json
import sys
import urllib.request

import numpy as np

URL = "http://localhost:18080/tokenize"


def ntok(text: str) -> int:
    req = urllib.request.Request(URL, json.dumps({"content": text}).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return len(json.load(r)["tokens"])


def q(a, ps=(50, 90, 99)):
    a = np.asarray(a)
    return {f"p{p}": int(np.percentile(a, p)) for p in ps} | {"mean": round(float(a.mean()), 1), "n": len(a)}


def lognormal_fit(a):
    a = np.log(np.asarray(a, float).clip(1))
    return {"median": int(np.exp(a.mean())), "sigma": round(float(a.std()), 2)}


rows = [json.loads(l) for l in open(sys.argv[1])]
first_user, reply, turns, growth = [], [], [], []
for r in rows:
    turns.append(r["turn"])
    conv = r["conv"]
    if len(conv) >= 2 and conv[0]["role"] == "user" and conv[1]["role"] == "assistant":
        first_user.append(ntok(conv[0]["content"]))
        reply.append(ntok(conv[1]["content"]))
    # tokens added per later turn = next user msg + previous reply
    for i in range(2, len(conv) - 1, 2):
        if conv[i]["role"] == "user":
            growth.append(ntok(conv[i]["content"]))

out = {
    "source": "allenai/WildChat-1M, first 400 rows, tokenized with Llama-3.2-1B tokenizer",
    "turns": q(turns) | {"single_turn_frac": round(sum(t == 1 for t in turns) / len(turns), 2)},
    "first_user_prompt_tokens": q(first_user) | {"lognormal": lognormal_fit(first_user)},
    "assistant_reply_tokens": q(reply) | {"lognormal": lognormal_fit(reply)},
    "later_user_turn_tokens": q(growth) | {"lognormal": lognormal_fit(growth)} if growth else {},
}
print(json.dumps(out, indent=1))
