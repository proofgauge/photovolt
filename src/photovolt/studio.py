"""Dark-mode local solar-cell web studio for photovolt (stdlib HTTP server)."""

from __future__ import annotations

import io
import json
import math
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from .presets import PRESET_KEYS, PRESET_LIST, analysis_json, get_preset, simulate, telemetry
from .renderer import render_frame

_HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>photovolt Studio — Solar Cell Detailed-Balance Lab</title>
<style>
:root { color-scheme: dark; }
:root{--bg:#07090e;--panel:#0d1018;--border:#232a3a;--text:#e8ecf4;--muted:#8a94a8;--accent:#ffb040;--cyan:#38d6f0}
*{box-sizing:border-box}
body{margin:0;font-family:ui-sans-serif,system-ui,sans-serif;background:var(--bg);color:var(--text);display:flex;min-height:100vh}
aside{width:320px;background:var(--panel);border-right:1px solid var(--border);padding:20px;display:flex;flex-direction:column;gap:12px}
h1{margin:0;font-size:20px;letter-spacing:.08em;color:var(--accent)}.sub{color:var(--muted);font-size:12px;margin-top:2px}
label{display:flex;flex-direction:column;gap:5px;font-size:12px;color:var(--muted)}
.row{display:flex;justify-content:space-between;color:var(--text);font-weight:600}
select,input[type=range]{width:100%;background:#090c13;color:var(--text);border:1px solid var(--border);border-radius:6px;padding:7px}
input[type=range]{padding:0;accent-color:var(--accent)}
.btns{display:grid;grid-template-columns:1fr 1fr;gap:8px}
button,a.dl{background:#161c2a;color:var(--text);border:1px solid #34405a;border-radius:6px;padding:9px;font-size:12px;font-weight:600;text-align:center;text-decoration:none;cursor:pointer}
a.dl.primary{background:#d98a1f;border-color:var(--accent);color:#120a02}
.stats{font-family:ui-monospace,monospace;font-size:11px;color:var(--muted);background:#090c13;border:1px solid var(--border);border-radius:6px;padding:10px;line-height:1.6;white-space:pre-line}
main{flex:1;display:flex;align-items:center;justify-content:center;padding:24px}
#preview{max-width:100%;max-height:86vh;border:1px solid var(--border);border-radius:8px;box-shadow:0 16px 48px rgba(0,0,0,.6)}
aside, main, select { min-width: 0; }
.stats { white-space: pre-wrap; overflow-wrap: anywhere; }
a[aria-disabled="true"] { opacity: .5; cursor: wait; }
#preview[hidden] { display: none; }
:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
@media (max-width: 760px) {
  body { flex-direction: column; }
  aside { width: 100%; border-right: 0; padding: 14px; }
  main { padding: 14px; }
  #preview { width: 100%; height: auto; object-fit: contain; }
  select, button, .btns a { font-size: 16px; min-height: 44px; }
  input[type=range] { min-height: 32px; }
  .row { gap: 6px; flex-wrap: wrap; }
  .btns { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .btns button { grid-column: 1 / -1; }
  .btns > span:empty { display: none; }
}
</style></head><body>
<aside>
<div><h1>PHOTOVOLT STUDIO</h1><div class="sub">Shockley-Queisser · Tandem Matching · I-V / P-V · MIT</div></div>
<label>Preset<select id="preset">__OPTIONS__</select></label>
<label><span class="row"><span>Top Bandgap</span><span id="v_top">preset</span></span><input id="top" type="range" min="0.6" max="2.6" step="0.01" value="1.4"/></label>
<label><span class="row"><span>Bottom Bandgap</span><span id="v_bottom">preset</span></span><input id="bottom" type="range" min="0.4" max="2.0" step="0.01" value="1.12"/></label>
<label><span class="row"><span>Cell Temperature</span><span id="v_temp">preset</span></span><input id="temp" type="range" min="200" max="400" step="1" value="298"/></label>
<label><span class="row"><span>Concentration</span><span id="v_conc">preset</span></span><input id="conc" type="range" min="0" max="3" step="0.01" value="0"/></label>
<label><span class="row"><span>Dust &tau; / Rear Albedo</span><span id="v_env">preset</span></span><input id="env" type="range" min="0" max="1" step="0.01" value="0.3"/></label>
<div class="btns">
<button id="resetBtn" type="button">Reset to Preset</button><span></span>
<a id="dlPng" class="dl primary" href="#">Export PNG</a><a id="dlJson" class="dl" href="#">Export JSON</a>
</div>
<div class="stats" id="stats" role="status" aria-live="polite">Loading telemetry...</div>
</aside>
<main><img id="preview" alt="Solar cell simulation"/></main>
<script>
const ids=["preset","top","bottom","temp","conc","env"];
const el=Object.fromEntries(ids.map(k=>[k,document.getElementById(k)]));
let touched={top:false,bottom:false,temp:false,conc:false,env:false};
function conc(){return Math.pow(10,Number(el.conc.value));}
function q(){const p=new URLSearchParams({preset:el.preset.value});
 for(const k of ["top","bottom","temp"]) if(touched[k]&&!el[k].disabled) p.set(k,el[k].value);
 if(touched.conc) p.set("conc",conc().toFixed(3));
 if(touched.env) p.set("env",el.env.value);
 return p.toString();}
const stats = document.getElementById("stats");
const preview = document.getElementById("preview");
const png = document.getElementById("dlPng");
const jsonLink = document.getElementById("dlJson");
let revision = 0;
let timer;
let pending;

function showResults(d) {
  stats.textContent=
    "PRESET: "+d.preset+"\nSPECTRUM: "+d.spectrum+"  "+d.incident_irradiance_w_m2.toFixed(0)+" W/m2\nBANDGAPS: "+d.bandgaps_ev.map(x=>x.toFixed(2)).join(" / ")+" eV"+
    "\nEFFICIENCY: "+(d.efficiency*100).toFixed(2)+"%\nSQ LIMIT: "+(d.sq_efficiency*100).toFixed(2)+"%\nVoc: "+d.voc_v.toFixed(3)+" V\nJsc: "+d.jsc_ma_cm2.toFixed(2)+
    " mA/cm2\nFILL FACTOR: "+(d.fill_factor*100).toFixed(1)+"%\nSUBCELL Jsc: "+d.subcell_jsc_ma_cm2.map(x=>x.toFixed(2)).join(" / ")+
    "\nMISMATCH: "+(d.current_mismatch*100).toFixed(1)+"%\nTHERMALIZATION LOSS: "+(d.losses.thermalization*100).toFixed(1)+"%\nTRANSMISSION LOSS: "+(d.losses.transmitted_below_bandgap*100).toFixed(1)+"%";
}

// One generation owns the numbers, the preview and both download URLs.
async function loadResult(query, version) {
  pending = new AbortController();
  try {
    const response = await fetch("/api/analyze?" + query, {signal: pending.signal});
    const data = await response.json();
    if (version !== revision) return;
    if (!response.ok || data.error) throw new Error(data.error || "Analysis failed.");
    const image = new Image();
    image.src = "/api/render.png?" + query;
    await image.decode();
    if (version !== revision) return;
    showResults(data);
    preview.src = image.src;
    preview.hidden = false;
    png.href = image.src + "&download=1";
    jsonLink.href = "/api/analysis.json?" + query;
    for (const link of [png, jsonLink]) link.removeAttribute("aria-disabled");
  } catch (error) {
    if (version === revision) {
      stats.textContent = "Preview unavailable. " + error.message;
    }
  } finally {
    if (version === revision) {
      pending = null;
      stats.removeAttribute("aria-busy");
    }
  }
}

function refresh(){
 el.bottom.disabled=el.preset.selectedOptions[0].dataset.junctions==="1";
 document.getElementById("v_top").textContent=touched.top?Number(el.top.value).toFixed(2)+" eV":"preset";
 document.getElementById("v_bottom").textContent=el.bottom.disabled?"single junction":touched.bottom?Number(el.bottom.value).toFixed(2)+" eV":"preset";
 document.getElementById("v_temp").textContent=touched.temp?el.temp.value+" K":"preset";
 document.getElementById("v_conc").textContent=touched.conc?conc().toFixed(conc()<10?2:0)+" suns":"preset";
 document.getElementById("v_env").textContent=touched.env?Number(el.env.value).toFixed(2):"preset";
  const version = ++revision;
  clearTimeout(timer);
  if (pending) pending.abort();
  for (const link of [png, jsonLink]) {
    link.removeAttribute("href");
    link.setAttribute("aria-disabled", "true");
  }
  preview.hidden = true;
  stats.setAttribute("aria-busy", "true");
  stats.textContent = "Updating preview…";
  timer = setTimeout(() => loadResult(q(), version), 120);
}

function resetControls() {
  for (const key in touched) {
    touched[key] = false;
    el[key].value = el[key].defaultValue;
  }
  refresh();
}
for (const key of ids) {
  el[key].addEventListener("input", () => {
    if (key === "preset") {
      resetControls();
    } else {
      touched[key] = true;
      refresh();
    }
  });
}
document.getElementById("resetBtn").onclick = resetControls;
refresh();
</script></body></html>"""


def studio_html() -> str:
    options = "\n".join(
        f'<option value="{p.key}" data-junctions="{len(p.bandgaps)}">{p.title}</option>'
        for p in PRESET_LIST
    )
    return _HTML.replace("__OPTIONS__", options)


def parse_params(query: dict[str, list[str]]) -> dict:
    preset = query.get("preset", ["silicon-perc"])[0]
    get_preset(preset)

    def f(name: str) -> float | None:
        if name not in query or query[name][0] == "":
            return None
        value = float(query[name][0])
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")
        return value

    def clamp(v: float | None, lo: float, hi: float) -> float | None:
        return None if v is None else min(max(v, lo), hi)

    env = clamp(f("env"), 0.0, 1.0)
    return {
        "preset": preset,
        "top_eg": clamp(f("top"), 0.4, 3.0),
        "bottom_eg": clamp(f("bottom"), 0.3, 2.5),
        "temp": clamp(f("temp"), 150.0, 500.0),
        "concentration": clamp(f("conc"), 0.1, 1000.0),
        "env": env,
    }


def _simulate(params: dict):
    preset = get_preset(params["preset"])
    kw: dict = {
        "top_eg": params["top_eg"],
        "bottom_eg": params["bottom_eg"],
        "temp": params["temp"],
        "concentration": params["concentration"],
    }
    if params["env"] is not None:
        if preset.spectrum == "mars":
            kw["dust_tau"] = params["env"] * 3.0
        else:
            kw["albedo"] = params["env"]
            if preset.bifaciality <= 0:
                kw["bifaciality"] = 0.7
    return simulate(preset, **kw)


class StudioHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return

    def _send(self, status: int, ctype: str, body: bytes, filename: str | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if filename:
            self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path in ("/", "/index.html"):
            self._send(HTTPStatus.OK, "text/html; charset=utf-8", studio_html().encode("utf-8"))
            return
        if parsed.path not in ("/api/render.png", "/api/analysis.json", "/api/analyze"):
            self._send(HTTPStatus.NOT_FOUND, "application/json", b'{"error":"not found"}')
            return
        try:
            params = parse_params(query)
            p, res = _simulate(params)
        except (ValueError, KeyError) as exc:
            self._send(HTTPStatus.BAD_REQUEST, "application/json", json.dumps({"error": str(exc)}).encode())
            return
        name = params["preset"]
        if parsed.path == "/api/render.png":
            buf = io.BytesIO()
            render_frame(p, res, 960, 600).save(buf, format="PNG")
            dl = f"{name}.png" if "download" in query else None
            self._send(HTTPStatus.OK, "image/png", buf.getvalue(), filename=dl)
        elif parsed.path == "/api/analysis.json":
            body = json.dumps(analysis_json(p, res), indent=1).encode("utf-8")
            self._send(HTTPStatus.OK, "application/json", body, filename=f"{name}-analysis.json")
        else:
            self._send(HTTPStatus.OK, "application/json", json.dumps(telemetry(p, res)).encode("utf-8"))


def create_server(host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioHandler)


def run_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = create_server(host, port)
    print(f"photovolt studio running at http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = ["PRESET_KEYS", "StudioHandler", "create_server", "parse_params", "run_studio", "studio_html"]
