"""Print the message keys and roles of one SWE-agent trajectory row."""
import json
import urllib.request

u = ("https://datasets-server.huggingface.co/rows?dataset=nebius/SWE-agent-trajectories"
     "&config=default&split=train&offset=0&length=1")
with urllib.request.urlopen(u, timeout=60) as r:
    t = json.load(r)["rows"][0]["row"]["trajectory"]
for m in t[:4]:
    print({k: (v[:80].replace("\n", " ") if isinstance(v, str) else v) for k, v in m.items()})
print("roles:", sorted({m["role"] for m in t}), "keys:", sorted({k for m in t for k in m}))
