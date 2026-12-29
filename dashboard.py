"""Loopback-only experiment viewer. Run from the repository root."""

import json, webbrowser, yaml
from pathlib import Path
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit, parse_qs
from src.dataset import get, targets
from src.model import concepts, counts
from src.train import trial

cfg = yaml.safe_load(Path("config.yaml").read_text())


def simulate(name, order, dist, n, k, shift, seed):
    if (
        name not in [*targets, "Digits"]
        or order not in cfg["orders"]
        or dist not in cfg["distributions"]
        or shift not in ["independent", "shared"]
        or not (1 <= n <= 1000 and 0 <= k <= 32 and 0 <= seed < 2**32)
    ):
        raise ValueError("Invalid parameters")
    c = get(name)
    L = concepts(c)
    H = counts(L)
    ref = {b: (a, H[b] / (1 << b.bit_count())) for b, a in L.items()}
    rows = {}
    for method in cfg["methods"]:
        stream = (seed, name, 0, "I", method, order, dist, n, k)
        rows[method] = trial(
            c, ref, "I", method, order, dist, n, k, stream, dict(cfg, shift=shift)
        )
    return dict(
        rows=rows,
        concepts=len(ref),
        shape=c.incidence.shape,
        source={"Digits": "Figure 1", "WomenDavis": "NetworkX Davis"}.get(
            name, "Synthetic context"
        ),
        name=name,
        n=n,
        order=order,
        dist=dist,
        shift=shift,
    )


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        request = urlsplit(self.path)
        if request.path == "/":
            body = Path("dashboard.html").read_bytes()
            mime = "text/html"
        elif request.path == "/run":
            try:
                p = {key: v[0] for key, v in parse_qs(request.query).items()}
                for key in ["n", "k", "seed"]:
                    p[key] = int(p[key])
                body = json.dumps(simulate(**p)).encode()
                mime = "application/json"
            except (TypeError, KeyError, ValueError):
                return self.send_error(400)
        else:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    with HTTPServer(("127.0.0.1", 8765), Handler) as server:
        print("http://127.0.0.1:8765/ • Ctrl+C to close", flush=True)
        webbrowser.open("http://127.0.0.1:8765/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
