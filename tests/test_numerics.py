"""Independent numerical checks on synthetic spectra, diodes and exported units."""

from __future__ import annotations

import json
import math
from itertools import pairwise

import numpy as np
import pytest

from photovolt import PRESET_KEYS, analysis_json, physics, simulate, simulate_cell
from photovolt.cli import main


@pytest.mark.parametrize(
    "gap,temp,expected",
    [
        (0.0, 300.0, 4.1052443203614678e22),
        (0.01, 5772.0, 2.9235999479776887e26),
        (0.67, 240.0, 83185937904.22360),
        (1.12, 298.15, 3900722.763398315),
        (1.88, 301.15, 3.2162938441233824e-6),
    ],
)
def test_hemispherical_flux_against_independent_quadrature(gap, temp, expected):
    # Reference values from 60-digit quadrature of x²/expm1(x) over
    # [gap*q/(k*T), infinity), multiplied by 2*pi*(k*T)^3/(h^3*c^2).
    flux = physics.blackbody_photon_flux_above(gap, temp)
    assert flux == pytest.approx(expected, rel=5e-14, abs=0)


def test_band_edges_inside_grid_intervals(monkeypatch):
    # A linear irradiance has closed-form energy and photon-flux integrals.
    wl = physics.WL
    a, b = 0.35, 0.0002
    monkeypatch.setattr(physics, "spectrum", lambda *_: (wl, a + b * wl))
    edges = [280.0, 749.75, 1143.25]
    hc = 6.62607015e-34 * 299792458 * 1e9 / 1.602176634e-19
    cell = simulate_cell([hc / x for x in edges[1:]])
    heat = 0.0
    for (lo, hi), sub in zip(pairwise(edges), cell.subcells, strict=True):
        energy = a * (hi - lo) + b * (hi**2 - lo**2) / 2
        current = (a * (hi**2 - lo**2) / 2 + b * (hi**3 - lo**3) / 3) / hc
        assert sub.jsc * 10 == pytest.approx(current, rel=1e-13)
        heat += energy - current * sub.eg
    assert cell.losses["thermalization"] * cell.irradiance == pytest.approx(heat, rel=1e-13)


def test_single_junction_mpp_from_independent_voltage_equation():
    _, cell = simulate("silicon-perc", points=3)
    sub = cell.subcells[0]
    vt = physics.KB * cell.temp / physics.Q
    # For one diode, d(V*J)/dV = 0 implies v + log(1+v) = Voc/Vt.
    rhs = math.log1p(sub.jsc / sub.j0)
    v = rhs
    for _ in range(8):
        v -= (v + math.log1p(v) - rhs) / (1 + 1 / (1 + v))
    assert cell.vmp == pytest.approx(v * vt, rel=1e-13)
    assert cell.jmp == pytest.approx(sub.jsc - sub.j0 * math.expm1(v), rel=1e-13)


@pytest.mark.parametrize("key", PRESET_KEYS)
def test_intercepts_mpp_and_sample_count_are_consistent(key):
    _, reference = simulate(key)
    for count in (3, 17, 128):
        _, cell = simulate(key, points=count)
        assert len(cell.power) == count
        assert cell.voltage[0] == cell.voc and cell.current[0] == 0
        assert cell.current[-1] == cell.jsc and cell.voltage[-1] == 0
        assert cell.power[0] == cell.power[-1] == 0
        assert np.all(np.diff(cell.voltage) <= 0)
        assert np.all(np.diff(cell.current) >= 0)
        assert cell.power.max() == pytest.approx(reference.pmp, rel=1e-13)
        assert cell.efficiency == reference.efficiency
        assert cell.sq_efficiency == reference.sq_efficiency

    # Test the series equation in physical units at the operating point.
    vt = physics.KB * cell.temp / physics.Q
    expected = sum(vt * math.log1p((s.jsc - cell.jmp) / s.j0) for s in cell.subcells)
    assert cell.vmp == pytest.approx(expected, rel=1e-12)
    slope = -sum(vt / (s.jsc - cell.jmp + s.j0) for s in cell.subcells)
    assert cell.vmp + cell.jmp * slope == pytest.approx(0, abs=1e-10)


def test_hot_mismatched_stack_does_not_credit_reverse_current():
    cell = simulate_cell((2.2, 0.64, 0.52), temp=360, concentration=0.46, nonradiative=800)
    assert cell.current.max() == pytest.approx(min(s.jsc for s in cell.subcells))
    assert 0 < cell.efficiency <= cell.sq_efficiency


@pytest.mark.parametrize("key", PRESET_KEYS)
def test_full_resolution_json_closes_power_balance_in_si_units(key):
    p, cell = simulate(key)
    data = json.loads(json.dumps(analysis_json(p, cell), allow_nan=False))
    curve = data["spectrum_curve"]
    samples = zip(curve["wavelength_nm"], curve["irradiance_w_m2_nm"], strict=True)
    incident = math.fsum((b - a) * (u + v) / 2 for (a, u), (b, v) in pairwise(samples))
    assert incident == pytest.approx(data["incident_irradiance_w_m2"], rel=1e-13)
    balance = data["power_balance_w_m2"]
    assert sum(balance.values()) == pytest.approx(incident, rel=1e-13)
    assert data["waste_heat_w_m2"] + balance["converted"] + balance[
        "transmitted_below_bandgap"
    ] == pytest.approx(incident, rel=1e-13)
    iv = data["iv_curve"]
    assert len(iv["power_mw_cm2"]) == 400
    i = data["iv_mpp_index"]
    pmp = iv["voltage_v"][i] * iv["current_ma_cm2"][i]
    assert pmp == pytest.approx(max(iv["power_mw_cm2"]), rel=1e-13)
    assert pmp * 10 == pytest.approx(data["pmp_w_m2"], rel=1e-13)
    assert pmp * 10 == pytest.approx(balance["converted"], rel=1e-13)
    assert pmp * 10 / incident == pytest.approx(data["efficiency"], rel=1e-13)


def test_cli_applies_exact_dust_and_outputs_full_curves_to_stdout(capsys):
    args = [
        "analyze",
        "--preset",
        "martian-dust-array",
        "--dust",
        "0.5004",
        "--points",
        "17",
        "--curves",
        "--nonradiative",
        "1",
        "-o",
        "-",
    ]
    assert main(args) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["dust_tau"] == 0.5004
    assert result["incident_irradiance_w_m2"] < physics.irradiance("mars", 0.5)
    assert result["efficiency"] == result["sq_efficiency"]
    assert len(result["iv_curve"]["voltage_v"]) == 17
    assert result["iv_curve"]["voltage_v"][-1] == 0


def test_overrides_keep_labels_and_incident_power_in_sync():
    p, cell = simulate("silicon-perc", top_eg=1.3, albedo=0.2, bifaciality=0.7)
    assert "1.3 eV" in p.tagline and "1.12" not in p.tagline
    assert cell.irradiance == pytest.approx(1140.0)
    assert cell.pmp * 10 == pytest.approx(cell.efficiency * cell.irradiance)
    cpv, _ = simulate("concentrator-cpv", concentration=300)
    assert "300x" in cpv.title and "500" not in cpv.tagline


@pytest.mark.parametrize(
    "args",
    [
        ["--temp", "nan"],
        ["--temp", "0"],
        ["--concentration", "inf"],
        ["--top-eg", "-1"],
        ["--top-eg", "5"],
        ["--bottom-eg", "1"],
        ["--preset", "perovskite-si-tandem", "--top-eg", "1.1"],
        ["--dust", "0.1"],
        ["--preset", "martian-dust-array", "--dust", "-1"],
        ["--albedo", "0.4"],
        ["--bifaciality", "1.1"],
        ["--nonradiative", "0.8"],
        ["--points", "2"],
    ],
)
def test_cli_rejects_invalid_conditions_before_export(args, tmp_path, capsys):
    out = tmp_path / "analysis.json"
    with pytest.raises(SystemExit) as exc:
        main(["analyze", *args, "-o", str(out)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "error:" in err and "Traceback" not in err
    assert not out.exists()
