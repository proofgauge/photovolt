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
.btns button { grid-column: 1 / -1; }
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
}
</style></head><body>
<aside>
<div><h1>PHOTOVOLT STUDIO</h1><div class="sub">Shockley-Queisser · Tandem Matching · I-V / P-V · MIT</div></div>
<label>Preset<select id="preset">__OPTIONS__</select></label>
<label><span class="row"><span>Top Bandgap</span><span id="v_top"></span></span><input id="top" type="range" min="0.6" max="2.6" step="0.01"/></label>
<label><span class="row"><span>Bottom Bandgap</span><span id="v_bottom"></span></span><input id="bottom" type="range" min="0.4" max="2.0" step="0.01"/></label>
<label><span class="row"><span>Cell Temperature</span><span id="v_temp"></span></span><input id="temp" type="range" min="200" max="400" step="0.05"/></label>
<label><span class="row"><span>Concentration</span><span id="v_conc"></span></span><input id="conc" type="range" min="0" max="3" step="0.01"/></label>
<label><span class="row"><span id="envLabel"></span><span id="v_env"></span></span><input id="env" type="range" min="0" max="1" step="0.01"/></label>
<div class="btns">
<button id="resetBtn" type="button">Reset to Preset</button>
<button id="retryBtn" type="button" hidden>Retry preview</button>
<a id="dlPng" class="dl primary" aria-disabled="true">Export PNG</a><a id="dlJson" class="dl" aria-disabled="true">Export JSON</a>
</div>
<div class="stats" id="stats" role="status" aria-live="polite">Loading telemetry...</div>
</aside>
<main><img id="preview" alt="Solar cell simulation"/></main>
<script>
const ids=["preset","top","bottom","temp","conc","env"];
const el=Object.fromEntries(ids.map(k=>[k,document.getElementById(k)]));
const defaults = () => el.preset.selectedOptions[0].dataset;
const logPosition = () => Number(Math.log10(Number(defaults().conc)).toFixed(2));
function conc() {
  // The exact 500-sun preset lies between ticks on the logarithmic scale.
  const position = Number(el.conc.value);
  return position === logPosition() ? Number(defaults().conc) : Number((10 ** position).toFixed(3));
}
function q() {
  const p = new URLSearchParams({preset: el.preset.value});
  const base = defaults();
  for (const key of ["top", "bottom", "temp", "env"]) {
    if (!el[key].disabled && Number(el[key].value) !== Number(base[key])) {
      p.set(key === "env" && base.spectrum === "mars" ? "dust" : key, el[key].value);
    }
  }
  if (conc() !== Number(base.conc)) p.set("conc", conc());
  return p.toString();
}
const stats = document.getElementById("stats");
const preview = document.getElementById("preview");
const png = document.getElementById("dlPng");
const jsonLink = document.getElementById("dlJson");
const retry = document.getElementById("retryBtn");
let revision = 0;
let timer;
let pending;

function showResults(d) {
  stats.textContent=
    "PRESET: "+d.preset+"\nSPECTRUM: "+d.spectrum+"  "+d.incident_irradiance_w_m2.toFixed(0)+" W/m2\nBANDGAPS: "+d.bandgaps_ev.map(x=>x.toFixed(2)).join(" / ")+" eV"+
    (d.bifaciality > 0 ? "\nBIFACIALITY: "+d.bifaciality.toFixed(2)+"  REAR GAIN: "+(100*d.rear_gain).toFixed(1)+"%" : "")+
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
    const selected = new URLSearchParams(query).get("preset");
    png.download = selected + ".png";
    jsonLink.download = selected + "-analysis.json";
    png.href = image.src + "&download=1";
    jsonLink.href = "/api/analysis.json?" + query;
    for (const link of [png, jsonLink]) link.removeAttribute("aria-disabled");
  } catch (error) {
    if (version === revision) {
      stats.textContent = "Preview unavailable. " + error.message;
      retry.hidden = false;
    }
  } finally {
    if (version === revision) {
      pending = null;
      stats.removeAttribute("aria-busy");
    }
  }
}

function readout(key, text) {
  document.getElementById("v_" + key).textContent = text;
  el[key].setAttribute("aria-valuetext", text);
}
function refresh() {
  readout("top", Number(el.top.value).toFixed(2)+" eV");
  readout("bottom", el.bottom.disabled ? "single junction" : Number(el.bottom.value).toFixed(2)+" eV");
  readout("temp", Number(el.temp.value).toFixed(2)+" K");
  readout("conc", conc()+" suns");
  readout("env", Number(el.env.value).toFixed(2));
  retry.hidden = true;
  const version = ++revision;
  clearTimeout(timer);
  if (pending) pending.abort();
  for (const link of [png, jsonLink]) {
    link.removeAttribute("href");
    link.removeAttribute("download");
    link.setAttribute("aria-disabled", "true");
  }
  preview.hidden = true;
  stats.setAttribute("aria-busy", "true");
  stats.textContent = "Updating preview…";
  timer = setTimeout(() => loadResult(q(), version), 120);
}

function resetControls() {
  const base = defaults();
  const mars = base.spectrum === "mars";
  el.bottom.disabled = base.junctions === "1";
  document.getElementById("envLabel").textContent = mars ? "Mars dust τ" : "Rear albedo";
  el.env.max = mars ? "3" : "1";
  for (const key of ["top", "bottom", "temp", "env"]) el[key].value = base[key];
  el.conc.value = logPosition();
  refresh();
}
for (const key of ids) {
  el[key].addEventListener("input", key === "preset" ? resetControls : refresh);
}
document.getElementById("resetBtn").onclick = resetControls;
retry.onclick = refresh;
resetControls();
</script></body></html>"""


def studio_html() -> str:
    options = "\n".join(
        f'<option value="{p.key}" data-junctions="{len(p.bandgaps)}" data-spectrum="{p.spectrum}" '
        f'data-top="{p.bandgaps[0]}" data-bottom="{p.bandgaps[-1]}" data-temp="{p.temp}" '
        f'data-conc="{p.concentration}" data-env="{p.dust_tau if p.spectrum == "mars" else p.albedo}">'
        f'{p.title}</option>'
        for p in PRESET_LIST
    )
    return _HTML.replace("__OPTIONS__", options)


def parse_params(query: dict[str, list[str]]) -> dict:
    preset = query.get("preset", ["silicon-perc"])[0]
    scenario = get_preset(preset)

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
    params = {
        "preset": preset,
        "top_eg": clamp(f("top"), 0.4, 3.0),
        "bottom_eg": clamp(f("bottom"), 0.3, 2.5),
        "temp": clamp(f("temp"), 150.0, 500.0),
        "concentration": clamp(f("conc"), 0.1, 1000.0),
        "env": env,
    }
    dust = f("dust")
    if dust is not None:
        if scenario.spectrum != "mars" or not 0 <= dust <= 3:
            raise ValueError("Studio dust requires the Mars spectrum and an optical depth from 0 to 3")
        if env is not None:
            raise ValueError("Choose dust or normalized env, not both")
        params["dust_tau"] = dust
    return params


def _simulate(params: dict):
    preset = get_preset(params["preset"])
    kw: dict = {
        "top_eg": params["top_eg"],
        "bottom_eg": params["bottom_eg"],
        "temp": params["temp"],
        "concentration": params["concentration"],
        "dust_tau": params.get("dust_tau"),
    }
    if params["env"] is not None:
        if preset.spectrum == "mars":
            kw["dust_tau"] = params["env"] * 3.0
        else:
            kw["albedo"] = params["env"]
            if params["env"] > 0 and preset.bifaciality <= 0:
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
