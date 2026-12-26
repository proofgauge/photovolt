"""Test suite for photovolt."""

from __future__ import annotations

import json
import math
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest
from PIL import Image

from photovolt import (
    PRESET_KEYS,
    get_preset,
    irradiance,
    optimize_tandem,
    render_frame,
    simulate,
    simulate_cell,
    spectrum,
    sq_curve,
    telemetry,
)
from photovolt.cli import main as cli_main
from photovolt.physics import blackbody_photon_flux_above, planck_spectral
from photovolt.studio import create_server, parse_params, studio_html

EXPECTED = {
    "silicon-perc",
    "perovskite-si-tandem",
    "triple-junction-space",
    "martian-dust-array",
    "concentrator-cpv",
    "bifacial-utility",
}


def test_preset_keys():
    assert set(PRESET_KEYS) == EXPECTED
    assert len(PRESET_KEYS) == 6
    with pytest.raises(KeyError):
        get_preset("nope")


def test_spectra_integrals_and_shapes():
    assert irradiance("am0") == pytest.approx(1366.1, rel=1e-6)
    assert irradiance("am15g") == pytest.approx(1000.0, rel=1e-6)
    assert 560 < irradiance("mars", 0.0) < 600
    assert irradiance("mars", 2.0) < irradiance("mars", 0.5) < irradiance("mars", 0.0)
    wl, s = spectrum("am15g")
    assert wl[0] == 280 and wl[-1] == 2500 and np.all(s >= 0)
    with pytest.raises(KeyError):
        spectrum("nope")


def test_planck_wien_peak():
    wl = np.linspace(100, 3000, 3000)
    peak = wl[np.argmax(planck_spectral(wl, 5772.0))]
    assert peak == pytest.approx(2.897771955e6 / 5772.0, rel=0.01)


def test_blackbody_flux_decreases_with_bandgap():
    assert blackbody_photon_flux_above(1.0, 300.0) > blackbody_photon_flux_above(1.5, 300.0)


def test_sq_limit_near_134_ev():
    r = simulate_cell((1.34,))
    assert 0.31 <= r.efficiency <= 0.345
    egs, eff = sq_curve()
    assert 0.31 <= eff.max() <= 0.35
    assert 1.0 <= egs[int(np.argmax(eff))] <= 1.4
    assert 0.80 < r.ff < 0.92
    assert 1.0 < r.voc < 1.2


def test_silicon_sq_and_practical():
    p, r = simulate("silicon-perc")
    assert 0.31 <= r.sq_efficiency <= 0.345
    assert 0.24 <= r.efficiency <= 0.275


def test_tandem_beats_single_junction():
    single = simulate_cell((1.12,)).efficiency
    best_single = sq_curve()[1].max()
    tandem = simulate_cell((1.68, 1.12))
    assert tandem.efficiency > single
    assert tandem.sq_efficiency > 0.42
    assert tandem.efficiency > best_single
    p, r = simulate("perovskite-si-tandem")
    assert r.efficiency > 0.33


def test_tandem_optimization_current_matching():
    gaps, eff = optimize_tandem(2, bottom=1.12)
    assert gaps[1] == pytest.approx(1.12)
    assert 1.55 <= gaps[0] <= 1.80
    assert eff >= simulate_cell((1.68, 1.12)).efficiency - 1e-6
    assert eff > simulate_cell((1.35, 1.12)).efficiency
    assert eff > simulate_cell((2.1, 1.12)).efficiency
    g1, e1 = optimize_tandem(1)
    assert e1 < eff
    with pytest.raises(ValueError):
        optimize_tandem(3)


def test_series_current_is_limited_by_weakest_subcell():
    r = simulate_cell((1.9, 1.12))
    assert r.jsc == pytest.approx(min(s.jsc for s in r.subcells))
    assert r.voc == pytest.approx(sum(s.voc for s in r.subcells), rel=1e-9)


def test_temperature_reduces_voc():
    vocs = [simulate_cell((1.12,), temp=t).voc for t in (280, 300, 320, 350)]
    assert vocs == sorted(vocs, reverse=True)
    effs = [simulate_cell((1.12,), temp=t).efficiency for t in (280, 320, 350)]
    assert effs == sorted(effs, reverse=True)


def test_concentration_increases_voc_logarithmically():
    kT = 1.380649e-23 * 298.15 / 1.602176634e-19
    v1 = simulate_cell((1.34,), concentration=1).voc
    v10 = simulate_cell((1.34,), concentration=10).voc
    v100 = simulate_cell((1.34,), concentration=100).voc
    assert v10 - v1 == pytest.approx(kT * math.log(10), rel=0.02)
    assert v100 - v10 == pytest.approx(kT * math.log(10), rel=0.02)
    assert simulate_cell((1.34,), concentration=100).efficiency > simulate_cell((1.34,), concentration=1).efficiency


def test_cpv_and_bifacial_presets():
    _, r = simulate("concentrator-cpv")
    assert r.sq_efficiency > 0.47
    assert r.efficiency > 0.47
    p, rb = simulate("bifacial-utility")
    assert 0.15 <= rb.gain - 1.0 <= 0.25
    assert rb.voc < simulate_cell((1.12,)).voc


def test_energy_balance_losses():
    for key in PRESET_KEYS:
        _, r = simulate(key)
        lo = r.losses
        total = lo["transmitted_below_bandgap"] + lo["thermalization"] + lo["junction_and_fill"] + lo["converted"]
        assert total == pytest.approx(1.0, abs=1e-6)
        assert lo["converted"] == pytest.approx(r.efficiency, rel=1e-9)


def test_iv_curve_consistency():
    r = simulate_cell((1.4,))
    assert r.current[-1] == pytest.approx(r.jsc, rel=1e-3)
    assert r.voltage[0] == pytest.approx(r.voc, rel=1e-6)
    k = int(np.argmax(r.power))
    assert r.voltage[k] == pytest.approx(r.vmp)
    assert r.ff == pytest.approx(r.vmp * r.jmp / (r.voc * r.jsc))


def test_telemetry_json_serialisable():
    p, r = simulate("martian-dust-array")
    t = telemetry(p, r)
    json.dumps(t)
    assert t["spectrum"] == "mars" and t["dust_tau"] == 0.5


def test_renderer_frame_and_overrides():
    p, r = simulate("triple-junction-space", temp=320)
    assert p.temp == 320
    img = render_frame(p, r, 640, 400)
    assert img.size == (640, 400) and img.mode == "RGB"
    arr = np.asarray(img)
    assert arr.std() > 10


def test_cli_list_render_analyze(tmp_path, capsys):
    assert cli_main(["list"]) == 0
    assert "concentrator-cpv" in capsys.readouterr().out
    png = tmp_path / "f.png"
    assert cli_main(["render", "--preset", "bifacial-utility", "--width", "480", "--height", "300", "-o", str(png)]) == 0
    with Image.open(png) as frame:
        assert frame.size == (480, 300)
    capsys.readouterr()
    assert cli_main(["analyze", "--preset", "perovskite-si-tandem", "--top-eg", "1.75"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["bandgaps_ev"][0] == pytest.approx(1.75)
    js = tmp_path / "a.json"
    assert cli_main(["analyze", "--curves", "-o", str(js)]) == 0
    assert "iv_curve" in json.loads(js.read_text())
    with pytest.raises(SystemExit):
        cli_main(["render", "--preset", "nope", "-o", str(png)])


def test_cli_sheet(tmp_path):
    out = tmp_path / "sheet.png"
    assert cli_main(["sheet", "-o", str(out)]) == 0
    with Image.open(out) as sheet:
        w, h = sheet.size
    assert w > 2000 and h > 900


def test_studio_params_and_html():
    html = studio_html()
    for key in EXPECTED:
        assert key in html
    p = parse_params({"preset": ["martian-dust-array"], "top": ["1.7"], "temp": ["250"]})
    assert p["preset"] == "martian-dust-array" and p["top_eg"] == 1.7 and p["temp"] == 250
    assert parse_params({})["concentration"] is None
    with pytest.raises(KeyError):
        parse_params({"preset": ["bad"]})


def test_studio_server_endpoints():
    server = create_server("127.0.0.1", 0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"

    def read(path):
        with urllib.request.urlopen(base + path, timeout=10) as response:
            return response.read()

    try:
        assert b"PHOTOVOLT STUDIO" in read("/")
        png = read("/api/render.png?preset=concentrator-cpv&conc=300")
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        tel = json.loads(read("/api/analyze?preset=bifacial-utility&env=0.5"))
        assert tel["preset"] == "bifacial-utility" and tel["rear_gain"] == pytest.approx(0.35)
        mars = json.loads(read("/api/analyze?preset=martian-dust-array&env=1"))
        assert mars["dust_tau"] == pytest.approx(3.0)
        an = json.loads(read("/api/analysis.json?preset=silicon-perc&top=1.4"))
        assert an["bandgaps_ev"] == [pytest.approx(1.4)] and an["iv_curve"]["voltage_v"]
        for path, expected in (
            ("/api/analyze?preset=bad", 400),
            ("/api/analyze?preset=perovskite-si-tandem&top=1", 400),
            ("/missing", 404),
        ):
            with pytest.raises(urllib.error.HTTPError) as e:
                read(path)
            with e.value as error:
                assert error.code == expected
    finally:
        server.shutdown()
        server.server_close()
        th.join(timeout=10)
