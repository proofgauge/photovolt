"""photovolt: solar cell semiconductor physics, Shockley-Queisser limit and tandem I-V simulator."""

from .physics import (
    WL,
    CellResult,
    JunctionResult,
    blackbody_photon_flux_above,
    irradiance,
    optimize_tandem,
    planck_spectral,
    simulate_cell,
    spectrum,
    sq_curve,
)
from .presets import (
    PRESET_KEYS,
    PRESETS,
    Preset,
    analysis_json,
    get_preset,
    list_presets,
    simulate,
    telemetry,
)
from .renderer import render_demo_gif, render_frame, render_preset, render_proof_sheet

__all__ = [
    "PRESETS",
    "PRESET_KEYS",
    "WL",
    "CellResult",
    "JunctionResult",
    "Preset",
    "analysis_json",
    "blackbody_photon_flux_above",
    "get_preset",
    "irradiance",
    "list_presets",
    "optimize_tandem",
    "planck_spectral",
    "render_demo_gif",
    "render_frame",
    "render_preset",
    "render_proof_sheet",
    "simulate",
    "simulate_cell",
    "spectrum",
    "sq_curve",
    "telemetry",
]

__version__ = "1.0.0"
