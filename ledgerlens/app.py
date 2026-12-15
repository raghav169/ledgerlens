"""Live LedgerLens demo: graph RAG vs vector RAG on FinQA test questions.

Both systems retrieve live (dense MiniLM vs HydraDB graph traversal) and are
answered live by the same Claude Opus 4.6 reader, prompt and evidence budget.
Run from the repository root: `uv run --frozen python -m ledgerlens.app`.
"""

import asyncio
import json
import math
import os
import random
import threading
import time
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .data import LOCAL, digest, encoder, index, load
from .graph import connect, ingest
from .reader import answer, client
from .report import BOARD
from .run import LIVE_BUDGET, retrieve

PRICES = (5.50, 27.50)  # USD per million input / output tokens (Bedrock Opus 4.6)
SYSTEMS = ("dense", "graph")
CAP = int(os.environ.get("APP_LIVE_CAP", "800"))  # live model calls before cache-only
PER_IP = int(os.environ.get("APP_PER_IP_HOUR", "40"))
CACHE = LOCAL / "app-cache"
CACHE.mkdir(parents=True, exist_ok=True)

queries, labels = load("test")
QMAP = {qid: (qid, page, q) for qid, page, q in queries}
IDS = [qid for qid, _, _ in queries]
vectors, tokenizer = index(queries, include_queries=False)
encoder()
bedrock = client(8)
pool = ThreadPoolExecutor(max_workers=8)
loop = asyncio.new_event_loop()
threading.Thread(target=loop.run_forever, daemon=True).start()
state = {"used": len(list(CACHE.glob("*.json"))), "graph": None}
lock = threading.Lock()
hits = defaultdict(deque)


async def _open():
    state["graph"] = await connect().__aenter__()
    state["glock"] = asyncio.Lock()


asyncio.run_coroutine_threadsafe(_open(), loop).result()


async def _retrieve(query):
    async with state["glock"]:
        await ingest(state["graph"], query[1])
        return await retrieve(
            state["graph"],
            query,
            vectors,
            tokenizer,
            SYSTEMS,
            online=True,
            **LIVE_BUDGET,
        )


def matches(pred, gold):
    if pred is None or isinstance(pred, str) or isinstance(gold, str):
        return pred == gold
    return math.isclose(round(pred, 5), round(gold, 5), rel_tol=1e-4, abs_tol=1e-5)


def solve(qid, question, ip):
    _, page, original = QMAP[qid]
    question = (question or original).strip()[:400]
    key = digest(f"{qid}\n{question}")
    cached = CACHE / f"{key}.json"
    if cached.exists():
        result = json.loads(cached.read_text())
        result["cached"] = True
        return result
    now = time.time()
    with lock:
        window = hits[ip]
        while window and now - window[0] > 3600:
            window.popleft()
        if len(window) >= PER_IP:
            raise PermissionError(
                "Hourly limit for live runs reached; try again later."
            )
        if state["used"] + 2 > CAP:
            raise PermissionError("Live model budget for this demo is used up.")
        window.append(now)
        state["used"] += 2
    traces = asyncio.run_coroutine_threadsafe(
        _retrieve((qid, page, question)), loop
    ).result(timeout=60)
    rows = list(pool.map(lambda t: answer(bedrock, t, page), traces))
    gold = labels[qid][1]
    out = {"qid": qid, "question": question, "edited": question != original}
    out["gold"] = gold if question == original else None
    for row in rows:
        evidence = row["evidence"]
        cited = {
            c.get("source") for c in row.get("citations") or [] if isinstance(c, dict)
        }
        out[row["system"]] = {
            "prediction": row.get("prediction"),
            "correct": matches(row.get("prediction"), gold)
            if question == original
            else None,
            "error": row.get("error"),
            "program": row.get("raw", "")[:600],
            "latency_s": round(row["total_ms"] / 1000, 2),
            "retrieval_ms": round(row["retrieval_ms"], 1),
            "usd": round(
                (row["input_tokens"] * PRICES[0] + row["output_tokens"] * PRICES[1])
                / 1e6,
                5,
            ),
            "evidence": [
                {
                    "key": k,
                    "path": row["paths"].get(k, []),
                    "text": evidence[k][:220],
                    "cited": k in cited,
                }
                for k in evidence
            ],
            "citations": [
                {k: c.get(k) for k in ("source", "literal", "operand") if k in c}
                for c in row.get("citations") or []
                if isinstance(c, dict)
            ],
        }
    cached.write_text(json.dumps(out))
    return out


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LedgerLens: live graph RAG vs vector RAG</title>
<style>
:root{--bg:#0d0f12;--panel:#161a20;--line:#262c35;--fg:#e8ecf1;--mut:#8b95a3;--g:#36c37a;--r:#ef5a5a;--a:#e2a33b;--hi:#4b8df8}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:1180px;margin:0 auto;padding:28px 20px 60px}h1{font-size:28px;margin:0 0 4px}h2{font-size:18px;margin:34px 0 12px}
.sub{color:var(--mut);margin:0 0 18px}.badge{display:inline-block;background:#b31b1b;color:#fff;border-radius:6px;padding:2px 9px;font-size:13px;font-weight:600;margin-right:6px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(330px,1fr));gap:16px}.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:16px}
.bar{display:grid;grid-template-columns:200px 1fr 64px;gap:10px;align-items:center;margin:7px 0;font-size:14px}.bar .t{height:16px;background:#232a33;border-radius:4px;overflow:hidden}
.bar .f{height:100%;background:#4a5563}.bar.us .f{background:var(--hi)}.bar.us{font-weight:600}.num{text-align:right;font-variant-numeric:tabular-nums}
table{width:100%;border-collapse:collapse;font-size:14px}td,th{padding:6px 8px;border-bottom:1px solid var(--line);text-align:left}th{color:var(--mut);font-weight:500}td.n{text-align:right;font-variant-numeric:tabular-nums}
.note{color:var(--mut);font-size:13px;margin-top:8px}button{background:var(--hi);color:#fff;border:0;border-radius:8px;padding:9px 16px;font-size:14px;cursor:pointer;font-weight:600}
button.ghost{background:#2a313b}button:disabled{opacity:.5;cursor:wait}textarea{width:100%;background:#0f1216;color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:10px;font:inherit;min-height:64px}
.row{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin:10px 0}.pill{border-radius:999px;padding:2px 10px;font-size:13px;font-weight:600}.ok{background:#173a28;color:var(--g)}.no{background:#3d1919;color:var(--r)}.na{background:#2a313b;color:var(--mut)}
.ans{font-size:26px;font-weight:700;margin:6px 0}.ev{font-size:13px;border-left:3px solid var(--line);padding:4px 8px;margin:6px 0;color:#c4ccd6;word-break:break-word}.ev.c{border-color:var(--a);background:#2a2414}
.path{font-family:ui-monospace,Menlo,monospace;font-size:11.5px;color:var(--mut)}.tally{font-size:14px;color:var(--mut)}code{font-family:ui-monospace,Menlo,monospace;font-size:12px;color:#b9c3cf;white-space:pre-wrap}
.err{color:var(--r)}a{color:var(--hi)}
</style></head><body><main>
<span class="badge">#1 by score · FinQA public board (unofficial)</span><span class="badge" style="background:#24402f">Live: HydraDB + SelfGraph</span>
<h1>LedgerLens: graph RAG vs vector RAG, live</h1>
<p class="sub">Financial Q&amp;A that shows the exact source cells and arithmetic behind every number. Built on <a href="https://github.com/hydra-db/hydradb">HydraDB</a> with <a href="https://github.com/hydra-db/selfgraph">SelfGraph</a>. <a href="https://github.com/raghav169/ledgerlens">Source and reproducible benchmarks</a>.</p>

<h2>1 · Live test: same question, same LLM, two retrievers</h2>
<div class="card">
<div class="row"><button id="rand">Random FinQA test question</button><button class="ghost" id="run">Run live</button>
<span class="tally" id="tally"></span></div>
<textarea id="q" placeholder="Pick a random official test question, then press Run live. You can edit the wording (the answer key is then hidden)."></textarea>
<div class="note" id="meta">Both sides retrieve live (vector: MiniLM dense search; graph: live HydraDB traversal of the SelfGraph filing graph) under the same 10-item / 1,280-token budget, then the same Claude Opus 4.6 reader answers with a cited program that Python executes.</div>
<div class="grid" id="out" style="margin-top:12px"></div>
</div>

<h2>2 · Benchmarked results (official FinQA test, 1,147 questions)</h2>
<div class="grid">
<div class="card"><b>Same text, same LLM: graph vs vector RAG</b>
<table><tr><th>Retrieval</th><th class="n">Accuracy</th><th class="n">$ / question</th><th class="n">p50 / p95 s</th></tr>
<tr><td>Dense vector RAG</td><td class="n">67.04%</td><td class="n">0.00940</td><td class="n">1.07 / 4.73</td></tr>
<tr><td>Dense + lexical + year</td><td class="n">68.79%</td><td class="n">0.00932</td><td class="n">1.06 / 3.64</td></tr>
<tr><td>Fusion + table siblings</td><td class="n">70.79%</td><td class="n">0.00916</td><td class="n">1.06 / 3.22</td></tr>
<tr><td><b>LedgerLens graph</b></td><td class="n"><b>72.19%</b></td><td class="n"><b>0.00906</b></td><td class="n"><b>1.08 / 2.83</b></td></tr></table>
<div class="note">+5.14 points over vector RAG (95% paired interval +3.30 to +7.05). Claude Opus 4.6 reader, identical prompt and evidence budget.</div></div>
<div class="card"><b>FinQA public-test leaderboard (execution accuracy)</b><div id="board"></div>
<div class="note">Unofficial: scored locally with the upstream FinQA evaluator because CodaLab stopped processing submissions in January 2026. Board snapshot 15 Dec 2026; entries 2–10 are the board's listed scores.</div></div>
</div>

<h2>3 · Cross-document retrieval (T²-RAGBench, 23,088 questions, 7,318 pages)</h2>
<div class="card"><table><tr><th>Retrieval</th><th class="n">MRR@3</th><th class="n">Recall@3</th></tr>
<tr><td>BM25</td><td class="n">74.62%</td><td class="n">87.26%</td></tr>
<tr><td>BM25 + company/year metadata</td><td class="n">78.77%</td><td class="n">89.90%</td></tr>
<tr><td><b>BM25 + metadata + graph features</b></td><td class="n"><b>79.43%</b></td><td class="n"><b>90.26%</b></td></tr></table>
<div class="note">TAT-DQA MRR@3: LedgerLens 71.15% vs 69.70% best displayed 2026 entry on the <a href="https://t2ragbench.demo.hcds.uni-hamburg.de/">T²-RAGBench board</a> (local, unofficial). End-to-end Number Match run in progress.</div></div>
</main>
<script>
const BOARD=__BOARD__;
const b=document.getElementById('board');
const rows=[["LedgerLens (graph + consensus)",78.03,1]].concat(BOARD.map((s,i)=>["Board entry #"+(i+1),s,0]));
rows.sort((x,y)=>y[1]-x[1]);
b.innerHTML=rows.map((r,i)=>`<div class="bar ${r[2]?'us':''}"><span>${i+1}. ${r[0]}</span><span class="t"><span class="f" style="display:block;width:${r[1]}%"></span></span><span class="num">${r[1].toFixed(2)}%</span></div>`).join('');
let cur=null,orig='';const T=JSON.parse(localStorage.getItem('ll_tally')||'{"n":0,"g":0,"d":0}');
function tally(){document.getElementById('tally').textContent=T.n?`Your live session: graph ${T.g}/${T.n} · vector ${T.d}/${T.n}`:''}tally();
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
document.getElementById('rand').onclick=async()=>{const r=await fetch('api/random');const j=await r.json();cur=j.qid;orig=j.question;document.getElementById('q').value=j.question;document.getElementById('meta').textContent=`Official FinQA test question ${j.qid}. Press Run live.`;document.getElementById('out').innerHTML=''};
function fmt(v){if(v===null||v===undefined)return'—';if(typeof v==='number')return Math.abs(v)<1&&v!==0?v.toFixed(5).replace(/0+$/,''):(+v.toFixed(4)).toLocaleString();return esc(v)}
function card(name,r,gold){const pill=r.correct===null?'<span class="pill na">no answer key</span>':r.correct?'<span class="pill ok">✓ correct</span>':'<span class="pill no">✗ wrong</span>';
return `<div class="card"><div class="row" style="justify-content:space-between;margin:0"><b>${name}</b>${pill}</div>
<div class="ans">${fmt(r.prediction)}</div><div class="note">gold: ${fmt(gold)} · ${r.latency_s}s total · retrieval ${r.retrieval_ms} ms · $${r.usd}</div>
${r.error?`<div class="err">${esc(r.error)}</div>`:''}<details><summary class="note">Program</summary><code>${esc(r.program)}</code></details>
<div class="note" style="margin-top:8px">Evidence (cited in amber) with its path:</div>
${r.evidence.map(e=>`<div class="ev ${e.cited?'c':''}"><div class="path">${esc(e.path.join(' → '))}</div>${esc(e.text)}</div>`).join('')}</div>`}
document.getElementById('run').onclick=async()=>{const q=document.getElementById('q').value;if(!cur){document.getElementById('meta').textContent='Pick a random question first.';return}
const btn=document.getElementById('run');btn.disabled=true;document.getElementById('meta').textContent='Running live retrieval on HydraDB and two Opus 4.6 calls…';
try{const r=await fetch('api/solve',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({qid:cur,question:q})});const j=await r.json();
if(!r.ok)throw new Error(j.error||r.status);
document.getElementById('out').innerHTML=card('Vector RAG (dense)',j.dense,j.gold)+card('LedgerLens graph RAG',j.graph,j.gold);
document.getElementById('meta').textContent=(j.cached?'Cached result of an earlier live run. ':'Live run complete. ')+(j.edited?'Question edited, so the answer key is hidden.':'');
if(!j.cached&&!j.edited){T.n++;T.g+=j.graph.correct?1:0;T.d+=j.dense.correct?1:0;localStorage.setItem('ll_tally',JSON.stringify(T));tally()}}
catch(e){document.getElementById('meta').innerHTML='<span class="err">'+esc(e.message)+'</span>'}btn.disabled=false};
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body, kind="application/json"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _ip(self):
        return self.headers.get("CF-Connecting-IP") or self.client_address[0]

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(
                200,
                PAGE.replace("__BOARD__", json.dumps(BOARD)),
                "text/html; charset=utf-8",
            )
        elif self.path == "/api/random":
            qid = random.choice(IDS)
            self._send(200, json.dumps({"qid": qid, "question": QMAP[qid][2]}))
        elif self.path == "/healthz":
            self._send(
                200,
                json.dumps({"ok": True, "live_calls_used": state["used"], "cap": CAP}),
            )
        else:
            self._send(404, json.dumps({"error": "not found"}))

    def do_POST(self):
        if self.path != "/api/solve":
            return self._send(404, json.dumps({"error": "not found"}))
        try:
            length = min(int(self.headers.get("Content-Length", 0)), 4096)
            body = json.loads(self.rfile.read(length) or b"{}")
            qid = body.get("qid")
            if qid not in QMAP:
                return self._send(400, json.dumps({"error": "Unknown question"}))
            self._send(200, json.dumps(solve(qid, body.get("question"), self._ip())))
        except PermissionError as exc:
            self._send(429, json.dumps({"error": str(exc)}))
        except Exception as exc:  # noqa: BLE001 - report failures to the page
            self._send(500, json.dumps({"error": f"{type(exc).__name__}: {exc}"[:300]}))

    def log_message(self, fmt, *args):
        print(f"{self._ip()} {fmt % args}", flush=True)


def main():
    port = int(os.environ.get("APP_PORT", "8787"))
    print(f"LedgerLens live demo on http://127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
