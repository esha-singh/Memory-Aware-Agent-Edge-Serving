# Results

A summary of what the two phases found. Every number here can be rebuilt from the archives in this folder with the scripts in [`report/`](../../report) and [`agentserve/scripts/`](../../agentserve/scripts); [REPRODUCE.md](../../REPRODUCE.md) gives the commands. Scores are the evaluation score of [REPRODUCE.md](../../REPRODUCE.md#evaluation-score) at the frozen layout speeds: higher is better, and it is negative on most workloads because timeouts and slowdown cost more than completed work earns, so only differences between policies matter. A policy *passes* a workload when it scores within 10% of the best fixed setting chosen in hindsight.

## Setup in brief

- **Server:** llama.cpp (`server-b11783`) serving Llama-3.2-1B-Instruct (4-bit) on CPU, in a Docker container with a memory cap. Its KV memory is a fixed set of slots reserved at startup: 4×4k (4 slots of 4,096 tokens, 3 GB) or 8×32k (8 slots of 32,768 tokens, 16 GB).
- **Tasks:** chats and agents, with lengths, steps and arrival times fitted to WildChat-1M, SWE-agent trajectories and BurstGPT. A task times out after 900 s. One seed fixes the whole arrival plan, so every policy sees identical tasks.
- **Evaluation workloads:** six workloads, each built around one way a fixed policy fails: `flaky-tools`, `drifting`, `overload`, `bursty-chat` (4×4k), `long-horizon`, `gaming-trap` (8×32k). Phase 2 adds `workday` (one real BurstGPT day, compressed to 2 h) and long drifting (drifting with 2 h of arrivals).
- **Policies:** FIFO with every agent always holding or always releasing its slot during tool waits, and the tuned policy τ λ a: release threshold τ, lane share λ for running agents, agent admission limit a.

## Phase 1: the trade-off and fixed policies

Phase 1 calibrated the server over five memory layouts (145 runs) and ran the grid of 15 fixed settings on the six evaluation workloads at seed 1 (89 runs, and the 90th later), plus 12 runs at seeds 2 and 3 of the leading settings on bursty-chat and drifting.

- **Memory pressure is competition for slots, not growing RAM.** Peak container memory is set by the layout and does not change with load, policy or *K*: within a layout it varies by under 0.1 GiB on 4×4k and under 0.6 GiB on 8×32k, and the highest peak is 64% of the cap. What changes is idle KV: under hold, agents waiting on tools occupy a third of the used KV at normal tool delays and four fifths at ten times longer delays.
- **Compute is the bottleneck.** One request already keeps the CPU busy 96% of the time, so more slots or a higher concurrency cap *K* do not complete more work.
- **Hold against release.** At normal tool delays hold completes more tasks than release, up to 2.3 times as many on an agent-heavy mix, because it avoids rebuilding contexts (with the prefix cache off, hold falls to release's level). Hold falls behind release once tool delays are 3 to 10 times longer.
- **No fixed setting serves every workload.** At seed 1 release is the best fixed setting on four workloads, τ3 λ1 a2 on flaky-tools and τ1 λ1 a2 on bursty-chat. No setting is within 10% of the best everywhere; the best single setting, τ1 λ1 a2, falls short of the per-workload best by up to 56%. An agent limit of 2 cuts chat p95 latency on drifting from 580–800 s to about 250 s, at the cost of more agent timeouts.

Phase 1 ended with a plan: a controller that sets the knobs online, during a run.

## Phase 2: online controllers

Phase 2 built and evaluated controllers that change τ, λ and a during a run, in 108 controller runs (96 complete) and 21 baseline runs alongside the Phase 1 grid.

### Deadline-aware admission gate

The gate keeps one agent limit and raises it only as far as needed for the agents waiting to start to finish before the 900 s timeout, using the measured active time of recent agents (which includes tool retries the scheduler is never told about). A chat guard stops it rising while a new chat has waited more than 10 s.

Three-seed means, relative to the best fixed setting of each workload:

| workload | best fixed setting | gate | FIFO (release) | best single (τ1 λ1 a2) | gate |
|:--|:--|--:|--:|--:|:--|
| flaky-tools | τ3 λ1 a2 | **+6%** | −80% | −10% | pass, beats best fixed |
| drifting | release | −6% | 0 | −53% | pass |
| long-horizon | release | **+38%** | 0 | −62% | pass, beats best fixed |
| gaming-trap | τ1 λ1 a2 | **+47%** | −24% | 0 | pass, beats best fixed |
| overload | release | −41% | 0 | −20% | fail |
| bursty-chat | hold | −411% | −355% | −618% | fail |

- The gate passes four of six workloads and beats every fixed setting on three. It never lets a chat time out, and answers 9 to 10 times as many chats within 15 s as FIFO on flaky-tools, long-horizon and gaming-trap.
- **Overload:** chats wait more than 10 s from load alone, so the chat guard keeps the limit at 2 and the agents held back time out. The whole loss is in the slowdown term: at seed 1 the gate has 46 fewer timeouts than FIFO but pays 2,073 more in slowdown.
- **Bursty-chat:** the best fixed score is close to zero (−54), so percentages are large, and the three seeds differ more than the policies do.
- Latency follows the score: where the gate wins, its median chat completes in 35 s on flaky-tools and 22 and 11 s on the two long-context workloads, against 173, 122 and 121 s under FIFO. Peak memory is 1.41–1.45 GB on 4×4k and 8.98–9.14 GB on 8×32k under every policy. The gate generates as many tokens as FIFO or more on every workload, so it does not gain by skipping work.

### Learning controllers and the delayed reward

- **Rewarding a bandit with the current score fails.** 85 to 99% of a run's score is earned after arrivals stop, and an admission decision's cost arrives up to 15 minutes later, when held-back agents time out. A bandit rewarded per 30 s epoch credits the setting that built a backlog and blames whichever setting is in force later. Discounted and sliding-window UCB, EXP3, reward clipping and reward shaping all failed this way.
- **Per-task credit repairs the reward.** Each task's outcome is credited to the setting in force when the task arrived. An admission ramp (one more agent every 15 s when a limit is raised) prevents floods of 11 to 35 agents at once.
- **2 h drifting, three seeds:** DUCB and LinUCB with per-task credit beat the best single setting at every seed (by 21% and 24% on the mean), but release beats both at every seed; only LinUCB at seed 3 comes within 10% of it. The learners score best where they choose release most, so on this workload they mostly learn to stop limiting admission.
- **Workday, three seeds:** LinUCB, untuned on this workload, beats FIFO at every seed (by 36% on the mean) with no chat timeouts. The fixed limit τ3 λ1 a2 beats LinUCB at every seed (68% better than FIFO on the mean): the best setting changes little during the day, and LinUCB pays for exploring.
- On the 10-minute workloads a learner has time to try each setting about once, so per-task credit is not a test of learning there.

### Other designs

| design | result |
|:--|:--|
| per-task-type controller (a Divide and Learn port: UCB, EXP3 and FTRL experts per agent type, coupled by a slot price) | below FIFO on flaky-tools with epoch credit; per-task credit improves the three-seed mean by 8% but it stays far below the gate, and is last on 2 h drifting |
| adaptive concurrency cap (bandit over *K* under hold) | finishes every task but answers no chat in time; lowering *K* below the slot count only idles slots |
| Agentix-style scheduler (least attained service, no admission limit) | below FIFO on all six workloads and below the gate on five: it orders the queue well but admits every agent |

### Takeaways

- On a server whose KV is reserved per slot, being memory-aware means deciding which tasks occupy the slots, and the decision that matters most is how many agents to admit.
- Computing the admission limit from the timeout (the gate) matches or beats tuned fixed settings wherever the backlog can still clear before the timeout, and fails when it cannot.
- Learning from the score needs the reward to reach the decision that caused it. With per-task credit, learners beat the best single setting and FIFO, but not a fixed setting chosen in hindsight.
- No method meets the pre-registered success rule in full. No policy, fixed or adaptive, meets its starvation clause at these loads.
