"""Declarative preset table for the six photovolt scenarios."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from .physics import CellResult, simulate_cell, spectrum


@dataclass(frozen=True)
class Preset:
    key: str
    title: str
    tagline: str
    bandgaps: tuple[float, ...]
    materials: tuple[str, ...]
    spectrum: str
    temp: float = 298.15
    concentration: float = 1.0
    dust_tau: float = 0.5
    albedo: float = 0.0
    bifaciality: float = 0.0
    nonradiative: float = 1.0
    practical_label: str = "practical"


PRESET_LIST: tuple[Preset, ...] = (
    Preset(
        "silicon-perc", "Silicon PERC", "Single-junction c-Si, Eg 1.12 eV, AM1.5G",
        (1.12,), ("c-Si",), "am15g", temp=298.15, nonradiative=850.0, practical_label="PERC cell",
    ),
    Preset(
        "perovskite-si-tandem", "Perovskite / Si Tandem", "2-junction 1.68 eV perovskite on 1.12 eV silicon",
        (1.68, 1.12), ("Perovskite", "c-Si"), "am15g", nonradiative=12.0, practical_label="tandem cell",
    ),
    Preset(
        "triple-junction-space", "Triple-Junction Space", "GaInP / GaAs / Ge under AM0 orbital sunlight",
        (1.88, 1.42, 0.67), ("GaInP", "GaAs", "Ge"), "am0", temp=301.15, nonradiative=30.0,
        practical_label="space 3J",
    ),
    Preset(
        "martian-dust-array", "Martian Dust Array", "Red-shifted Mars surface spectrum with dust optical depth",
        (1.88, 1.42, 0.67), ("GaInP", "GaAs", "Ge"), "mars", temp=240.0, dust_tau=0.5, nonradiative=20.0,
        practical_label="Mars array",
    ),
    Preset(
        "concentrator-cpv", "Concentrator CPV 500x", "500-sun triple-junction CPV with thermal load telemetry",
        (1.88, 1.42, 0.67), ("GaInP", "GaAs", "Ge"), "am15g", temp=338.15, concentration=500.0,
        nonradiative=4.0, practical_label="CPV module",
    ),
    Preset(
        "bifacial-utility", "Bifacial Utility", "Bifacial Si, rear albedo boost, hot-desert derating",
        (1.12,), ("c-Si bifacial",), "am15g", temp=338.15, albedo=0.30, bifaciality=0.70,
        nonradiative=900.0, practical_label="bifacial module",
    ),
)

PRESETS: dict[str, Preset] = {p.key: p for p in PRESET_LIST}
PRESET_KEYS: tuple[str, ...] = tuple(PRESETS)


def get_preset(key: str) -> Preset:
    try:
        return PRESETS[key]
    except KeyError:
        raise KeyError(f"unknown preset '{key}'. Choose from: {', '.join(PRESET_KEYS)}") from None


def list_presets() -> tuple[Preset, ...]:
    return PRESET_LIST


def with_overrides(preset: Preset | str, **overrides: float | None) -> Preset:
    p = get_preset(preset) if isinstance(preset, str) else preset
    clean = {k: v for k, v in overrides.items() if v is not None}
    if "top_eg" in clean or "bottom_eg" in clean:
        gaps = list(p.bandgaps)
        if clean.pop("top_eg", None) is not None:
            gaps[0] = float(overrides["top_eg"])  # type: ignore[arg-type]
        b = clean.pop("bottom_eg", None)
        if b is not None and len(gaps) > 1:
            gaps[-1] = float(b)
        clean["bandgaps"] = tuple(gaps)
    clean.pop("top_eg", None)
    return replace(p, **clean)


def simulate(preset: Preset | str, **overrides: float | None) -> tuple[Preset, CellResult]:
    p = with_overrides(preset, **overrides)
    res = simulate_cell(
        p.bandgaps,
        p.spectrum,
        temp=p.temp,
        concentration=p.concentration,
        dust_tau=p.dust_tau,
        albedo=p.albedo,
        bifaciality=p.bifaciality,
        nonradiative=p.nonradiative,
    )
    return p, res


def telemetry(p: Preset, res: CellResult) -> dict:
    wl, irr = spectrum(p.spectrum, p.dust_tau)
    return {
        "preset": p.key,
        "title": p.title,
        "spectrum": p.spectrum,
        "bandgaps_ev": list(res.bandgaps),
        "materials": list(p.materials),
        "temperature_k": p.temp,
        "concentration_suns": p.concentration,
        "dust_tau": p.dust_tau if p.spectrum == "mars" else 0.0,
        "rear_gain": res.gain - 1.0,
        "incident_irradiance_w_m2": round(res.irradiance, 2),
        "efficiency": round(res.efficiency, 5),
        "sq_efficiency": round(res.sq_efficiency, 5),
        "voc_v": round(res.voc, 4),
        "jsc_ma_cm2": round(res.jsc, 3),
        "fill_factor": round(res.ff, 4),
        "vmp_v": round(res.vmp, 4),
        "jmp_ma_cm2": round(res.jmp, 3),
        "pmp_mw_cm2": round(res.pmp, 3),
        "subcell_jsc_ma_cm2": [round(s.jsc, 3) for s in res.subcells],
        "subcell_voc_v": [round(s.voc, 4) for s in res.subcells],
        "current_mismatch": round(
            (max(s.jsc for s in res.subcells) - min(s.jsc for s in res.subcells)) / max(s.jsc for s in res.subcells), 4
        ),
        "losses": {k: round(v, 4) for k, v in res.losses.items()},
        "waste_heat_w_m2": round(res.irradiance * (1.0 - res.efficiency), 1),
    }


def analysis_json(p: Preset, res: CellResult) -> dict:
    data = telemetry(p, res)
    step = max(1, len(res.voltage) // 120)
    data["iv_curve"] = {
        "voltage_v": [round(float(x), 4) for x in res.voltage[::step]],
        "current_ma_cm2": [round(float(x), 4) for x in res.current[::step]],
        "power_mw_cm2": [round(float(x), 4) for x in res.power[::step]],
    }
    wl, irr = spectrum(p.spectrum, p.dust_tau)
    data["spectrum_curve"] = {
        "wavelength_nm": [float(x) for x in wl[::10]],
        "irradiance_w_m2_nm": [round(float(x) * p.concentration * res.gain, 5) for x in irr[::10]],
    }
    return data


def sq_peak(spectrum_name: str = "am15g") -> tuple[float, float]:
    from .physics import sq_curve

    egs, eff = sq_curve(spectrum_name)
    k = int(np.argmax(eff))
    return float(egs[k]), float(eff[k])
