"""
Samples backend metrics, per-slot KV occupancy, and llama container memory every interval.
Memory comes from cAdvisor (Prometheus text) when a URL is given, else from the local cgroup.
KV tokens are split into held (task sleeping on a tool) vs inflight (slot generating).
"""
import asyncio
import re
import time
from pathlib import Path

import aiohttp

from agentserve.log import JsonlWriter

CADVISOR_SERIES = {
    "mem_bytes": "container_memory_working_set_bytes",
    "mem_rss_bytes": "container_memory_rss",
    "mem_cache_bytes": "container_memory_cache",
    "mem_limit_bytes": "container_spec_memory_limit_bytes",
}


def cgroup_memory_bytes(container_id: str) -> int | None:
    for p in (f"/sys/fs/cgroup/system.slice/docker-{container_id}.scope/memory.current",
              f"/sys/fs/cgroup/docker/{container_id}/memory.current",
              f"/sys/fs/cgroup/memory/docker/{container_id}/memory.usage_in_bytes"):
        f = Path(p)
        if f.exists():
            return int(f.read_text().strip())
    return None


def parse_cadvisor(text: str, container: str) -> dict:
    out = {}
    for key, series in CADVISOR_SERIES.items():
        m = re.search(rf'^{series}\{{[^}}]*name="{container}"[^}}]*\}} ([\d.e+-]+)', text, re.M)
        if m:
            out[key] = int(float(m.group(1)))
    return out


class Sampler:
    def __init__(self, backend, sched, log: JsonlWriter, interval_s=0.25,
                 container_id: str | None = None, cadvisor_url: str | None = None,
                 container_name: str = "llama"):
        self.backend = backend
        self.sched = sched
        self.log = log
        self.interval = interval_s
        self.cid = container_id
        self.cadvisor = cadvisor_url.rstrip("/") if cadvisor_url else None
        self.cname = container_name
        self._stop = False
        self._session: aiohttp.ClientSession | None = None

    async def _memory(self) -> dict:
        if self.cadvisor:
            try:
                async with self._session.get(f"{self.cadvisor}/metrics") as r:
                    return parse_cadvisor(await r.text(), self.cname)
            except Exception as e:
                return {"mem_error": str(e)}
        if self.cid:
            return {"mem_bytes": cgroup_memory_bytes(self.cid)}
        return {}

    async def _kv(self) -> dict:
        try:
            slots = await self.backend.slots()
        except Exception as e:
            return {"kv_error": str(e)}
        held = set(self.sched.state.held_slots.values())
        total = sum(s["tokens"] for s in slots)
        inflight = sum(s["tokens"] for s in slots if s["processing"])
        held_kv = sum(s["tokens"] for s in slots if s["id"] in held and not s["processing"])
        return dict(kv_cache_tokens=total, kv_inflight_tokens=inflight, kv_held_tokens=held_kv,
                    kv_idle_tokens=total - inflight - held_kv,
                    slots_processing=sum(s["processing"] for s in slots))

    async def run(self):
        self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5))
        try:
            while not self._stop:
                t = time.time()
                try:
                    m = await self.backend.metrics()
                except Exception as e:  # metrics endpoint flaking must not kill the run
                    m = {"error": str(e)}
                kv, mem = await asyncio.gather(self._kv(), self._memory())
                st = self.sched.state
                self.log.write(ev="sample", inflight=st.inflight, held_slots=len(st.held_slots),
                               free_slots=len(st.free_slots), qlen=len(self.sched.queue),
                               **mem, **kv, **{k.replace("llamacpp:", ""): v for k, v in m.items()})
                await asyncio.sleep(max(0, self.interval - (time.time() - t)))
        finally:
            await self._session.close()

    def stop(self):
        self._stop = True
