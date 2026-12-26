"""Declarative preset table for the six photovolt scenarios."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import pairwise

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
        "concentrator-cpv", "Concentrator CPV 500x", "Triple-junction CPV under concentrated sunlight",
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
    gaps = list(p.bandgaps)
    if "top_eg" in clean:
        gaps[0] = float(clean.pop("top_eg"))
    if "bottom_eg" in clean:
        if len(gaps) == 1:
            raise ValueError("A bottom bandgap requires a multi-junction preset")
        gaps[-1] = float(clean.pop("bottom_eg"))
    if any(upper <= lower for upper, lower in pairwise(gaps)):
        raise ValueError("Preset bandgaps must decrease from the top material to the bottom")
    if "dust_tau" in clean and p.spectrum != "mars":
        raise ValueError("Dust optical depth applies only to the Mars spectrum")
    if clean.get("albedo", 0) > 0 and clean.get("bifaciality", p.bifaciality) == 0:
        raise ValueError("Positive rear albedo requires a non-zero bifaciality")
    if tuple(gaps) != p.bandgaps:
        labels = (f"{m} {g:g} eV" for m, g in zip(p.materials, gaps, strict=True))
        p = replace(p, tagline=" / ".join(labels))
    if p.key == "concentrator-cpv" and "concentration" in clean:
        p = replace(p, title=f"Concentrator CPV {clean['concentration']:g}x")
    return replace(p, bandgaps=tuple(gaps), **clean)


def simulate(
    preset: Preset | str, *, points: int = 400, **overrides: float | None
) -> tuple[Preset, CellResult]:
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
        points=points,
    )
    return p, res


def telemetry(p: Preset, res: CellResult) -> dict:
    """Return unrounded quantities with explicit units and the applied model inputs."""
    balance = {
        key: res.losses[key] * res.irradiance
        for key in ("transmitted_below_bandgap", "thermalization", "junction_and_fill", "converted")
    }
    currents = [s.jsc for s in res.subcells]
    return {
        "preset": p.key,
        "title": p.title,
        "spectrum": p.spectrum,
        "bandgaps_ev": list(res.bandgaps),
        "materials": list(p.materials),
        "temperature_k": res.temp,
        "concentration_suns": res.concentration,
        "dust_tau": p.dust_tau if p.spectrum == "mars" else 0.0,
        "albedo": p.albedo,
        "bifaciality": p.bifaciality,
        "nonradiative_multiplier": p.nonradiative,
        "rear_gain": res.gain - 1.0,
        "incident_irradiance_w_m2": res.irradiance,
        "efficiency": res.efficiency,
        "sq_efficiency": res.sq_efficiency,
        "voc_v": res.voc,
        "jsc_ma_cm2": res.jsc,
        "fill_factor": res.ff,
        "vmp_v": res.vmp,
        "jmp_ma_cm2": res.jmp,
        "pmp_mw_cm2": res.pmp,
        "pmp_w_m2": res.pmp * 10.0,
        "subcell_jsc_ma_cm2": currents,
        "subcell_j0_ma_cm2": [s.j0 for s in res.subcells],
        "subcell_voc_v": [s.voc for s in res.subcells],
        "current_mismatch": (max(currents) - min(currents)) / max(currents),
        "losses": dict(res.losses),
        "power_balance_w_m2": balance,
        "waste_heat_w_m2": balance["thermalization"] + balance["junction_and_fill"],
        "waste_heat_basis": "Upper bound on heat from absorbed power. Includes radiative losses.",
    }


def analysis_json(p: Preset, res: CellResult) -> dict:
    """Export all samples so integration, the MPP and both intercepts are reproducible."""
    data = telemetry(p, res)
    data["iv_mpp_index"] = int(np.argmax(res.power))
    data["iv_curve"] = {
        "voltage_v": res.voltage.tolist(),
        "current_ma_cm2": res.current.tolist(),
        "power_mw_cm2": res.power.tolist(),
    }
    wl, irr = spectrum(p.spectrum, p.dust_tau)
    data["spectrum_curve"] = {
        "wavelength_nm": wl.tolist(),
        "irradiance_w_m2_nm": (irr * res.concentration * res.gain).tolist(),
    }
    return data


def sq_peak(spectrum_name: str = "am15g") -> tuple[float, float]:
    from .physics import sq_curve

    egs, eff = sq_curve(spectrum_name)
    k = int(np.argmax(eff))
    return float(egs[k]), float(eff[k])
