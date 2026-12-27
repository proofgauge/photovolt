"""Check constrained radiative searches with independent synthetic oracles."""

import json
import math

import numpy as np
import pytest

from photovolt import optimize_tandem, physics, simulate_cell
from photovolt.cli import main


@pytest.mark.parametrize("bottom", [1.12, 2.6, 2.81])
def test_uniform_spectrum_has_an_analytic_current_split(monkeypatch, bottom):
    # Equal dark currents and a fixed total photocurrent make the voltage
    # at every common current maximal when both photocurrents are equal.
    # For constant irradiance the photon count is proportional to lambda².
    wl = physics.WL
    monkeypatch.setattr(physics, "spectrum", lambda *_: (wl, np.ones_like(wl)))
    monkeypatch.setattr(physics, "blackbody_photon_flux_above", lambda *_: 1e14)
    (top, fixed), efficiency = optimize_tandem(2, bottom=bottom)
    edge = math.sqrt((wl[0] ** 2 + (physics.HC_EV_NM / bottom) ** 2) / 2)
    assert top == pytest.approx(physics.HC_EV_NM / edge, abs=1e-6)
    assert top > fixed == bottom
    assert efficiency == simulate_cell((top, bottom), points=137).efficiency


@pytest.mark.parametrize("bottom", [0.45, 1.12, 2.44, 2.6, 2.81, 3.0])
def test_fixed_bottom_stays_below_the_top_and_beats_a_dense_grid(bottom):
    (top, fixed), efficiency = optimize_tandem(2, bottom=bottom)
    assert top > fixed == bottom
    grid = np.linspace(max(bottom, 0.5), 4.26, 201)[1:]
    nearby = [top - 1e-4, top + 1e-4]
    for gap in [*grid, *nearby]:
        assert simulate_cell((gap, bottom), points=3).efficiency <= efficiency + 1e-11


def test_free_tandem_is_locally_optimal_in_both_dimensions():
    (top, base), efficiency = optimize_tandem(2)
    assert efficiency >= optimize_tandem(2, bottom=1.12)[1]
    for a in [-1e-4, 0, 1e-4]:
        for b in [-1e-4, 0, 1e-4]:
            assert simulate_cell((top + a, base + b)).efficiency <= efficiency + 1e-11


def test_single_junction_search_can_skip_unrepresentable_uv_tail():
    (gap,), value = optimize_tandem(1, temp=50)
    assert value == simulate_cell((gap,), temp=50).efficiency
    assert value > simulate_cell((1.12,), temp=50).efficiency


def test_newton_and_bisection_match_direct_power_maximization():
    # Maximize JV directly by ternary search. This oracle does not use a
    # derivative, Newton's method or the solver's three-point shortcut.
    rng = np.random.default_rng(77103)
    for k in range(120):
        n = k % 4 + 1
        js = (10.0 ** rng.uniform(-1, 6, n)).tolist()
        dark = (10.0 ** rng.uniform(-63, 6, n)).tolist()
        pairs = list(zip(js, dark, strict=True))

        def power(j, pairs=pairs):
            return j * math.fsum(math.log1p((c - j) / d) for c, d in pairs)

        lo, hi = 0.0, min(js)
        for _ in range(98):
            a, b = (2 * lo + hi) / 3, (lo + 2 * hi) / 3
            if power(a) < power(b):
                lo = a
            else:
                hi = b
        v, current = physics._series_iv(js, dark, 1.0, 3)
        assert v[1] * current[1] == pytest.approx(power((lo + hi) / 2), rel=2e-13, abs=0)


def test_cli_keeps_search_constraints_and_full_precision_curves(tmp_path, capsys):
    out = tmp_path / "candidate.json"
    args = ["optimize", "--spectrum", "mars", "--temp", "240", "--dust", "0.73",
            "--bottom-eg", "1.12", "--concentration", "2"]
    assert main([*args, "--curves", "--points", "53", "-o", str(out)]) == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    capsys.readouterr()
    assert main([*args, "-o", "-"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary.items() <= data.items()
    assert data["preset"] is None and data["optimization"]["fixed_bottom_ev"] == 1.12
    assert data["temperature_k"] == 240 and data["dust_tau"] == 0.73
    assert data["concentration_suns"] == 2
    assert data["bandgaps_ev"][-1] == 1.12
    assert data["efficiency"] == data["sq_efficiency"]
    curve = data["iv_curve"]
    assert len(curve["power_mw_cm2"]) == 53
    assert 10 * max(curve["power_mw_cm2"]) == pytest.approx(data["pmp_w_m2"])


@pytest.mark.parametrize("args", [
    ["--junctions", "1", "--bottom-eg", "1.1"],
    ["--bottom-eg", "0"], ["--bottom-eg", "nan"], ["--bottom-eg", "4.5"],
    ["--temp", "0"], ["--dust", "0.1"], ["--concentration", "inf"],
])
def test_invalid_search_cannot_replace_an_existing_report(tmp_path, capsys, args):
    output = tmp_path / "existing.json"
    output.write_text("original", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main(["optimize", *args, "-o", str(output)])
    assert error.value.code == 2
    assert "Traceback" not in capsys.readouterr().err
    assert output.read_text(encoding="utf-8") == "original"
