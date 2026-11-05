"""
Serves cAdvisor's /metrics with a name="<container>" label added.

The rootless Docker daemon's containerd socket is not reachable from cAdvisor,
so cAdvisor only sees raw cgroups and emits no name label. Every service in
docker-compose.yml sets cgroup_parent: <name>.slice, which puts the name in the
cgroup path: /user.slice/user-0.slice/<name>.slice:docker:<id>.
"""
import re
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

UPSTREAM = "http://cadvisor-raw:8080/metrics"
ID = re.compile(r'id="[^"]*/([a-z0-9-]+)\.slice:docker:[0-9a-f]+"')


def relabel(line: str) -> str:
    if line.startswith("#") or 'name="' in line:
        return line
    m = ID.search(line)
    return line.replace("{", f'{{name="{m.group(1)}",', 1) if m else line


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.split("?")[0] != "/metrics":
            self.send_response(404); self.end_headers(); return
        with urllib.request.urlopen(UPSTREAM, timeout=5) as r:
            body = "\n".join(relabel(l) for l in r.read().decode().splitlines()) + "\n"
        data = body.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; version=0.0.4")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


ThreadingHTTPServer(("0.0.0.0", 8080), Handler).serve_forever()
