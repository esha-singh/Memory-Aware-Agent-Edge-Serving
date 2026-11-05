PY=../.venv/bin/python
ENV=--env-file .env
export PYTHONDONTWRITEBYTECODE=1
.PHONY: venv smoke smoke-threshold sweep-fake server server-mem8 server-longctx server-xl server-a8 real-a real-longctx

venv:
	cd .. && python3 -m venv .venv && .venv/bin/pip install -r agentserve/requirements.txt
smoke:
	$(PY) scripts/run_experiment.py --backend fake --K 4 --rate 8 --mix dev --seed 1 --duration 40 --out results/smoke
	$(PY) analysis/plots.py results/smoke
sweep-fake:
	$(PY) scripts/sweep.py --backend fake --K 1 2 4 8 --rate 8 --mix dev --seeds 1 2 --mode hold release --duration 60 --out results/sweep_fake
	$(PY) analysis/plots.py results/sweep_fake

# Server configs (see server/.env*)
server:
	cd ../server && docker compose $(ENV) up -d
server-mem8:
	cd ../server && docker compose $(ENV) --env-file .env.mem8 up -d
server-longctx:
	cd ../server && docker compose $(ENV) --env-file .env.longctx up -d
server-xl:
	cd ../server && docker compose $(ENV) --env-file .env.xl up -d
server-a8:
	cd ../server && docker compose $(ENV) --env-file .env.a8 up -d

# Short real runs, one per config
real-a:
	$(PY) scripts/run_experiment.py --backend llama --slots 4 --K 4 --rate 8 --mix dev --duration 90 --task-timeout 300 --note "b11783, config A 4x4096, 3g" --out results/real_a
	$(PY) analysis/plots.py results/real_a
real-longctx:
	$(PY) scripts/run_experiment.py --backend llama --slots 4 --K 4 --rate 4 --mix long-context --duration 120 --task-timeout 900 --note "b11783, config C 4x16384, 5g" --out results/real_longctx
	$(PY) analysis/plots.py results/real_longctx
smoke-threshold:
	$(PY) scripts/run_experiment.py --backend fake --K 4 --rate 12 --mix flaky-tools --mode threshold --threshold 3 --lane-share 1 --admit-limit 2 --seed 1 --duration 40 --task-timeout 90 --out results/smoke_threshold
	$(PY) analysis/epochs.py results/smoke_threshold
