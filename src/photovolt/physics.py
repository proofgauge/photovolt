"""Semiconductor detailed-balance physics: solar spectra, Shockley-Queisser limit and tandems."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

Q = 1.602176634e-19  # C
H = 6.62607015e-34  # J s
C_LIGHT = 2.99792458e8  # m/s
KB = 1.380649e-23  # J/K
HC_EV_NM = 1239.841984  # eV nm
T_SUN = 5772.0
AM0_IRRADIANCE = 1366.1  # W/m^2

WL = np.arange(280.0, 2500.0 + 1e-9, 2.0)  # nm


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    return float(np.trapezoid(y, x))


def planck_spectral(wl_nm: np.ndarray, temp: float) -> np.ndarray:
    """Blackbody spectral radiance per unit wavelength, W m^-2 sr^-1 nm^-1."""
    lam = np.asarray(wl_nm, dtype=float) * 1e-9
    x = H * C_LIGHT / (lam * KB * temp)
    return 2.0 * H * C_LIGHT**2 / lam**5 / np.expm1(x) * 1e-9


def _gauss(center: float, width: float, depth: float) -> np.ndarray:
    return depth * np.exp(-0.5 * ((WL - center) / width) ** 2)


@lru_cache(maxsize=4)
def _am0() -> np.ndarray:
    bb = planck_spectral(WL, T_SUN)
    return bb * (AM0_IRRADIANCE / _trapz(bb, WL))


@lru_cache(maxsize=4)
def _am15g() -> np.ndarray:
    """AM0 attenuated by a parametric clear-sky atmosphere (air mass 1.5), normalised to 1000 W/m^2."""
    lam_um = WL / 1000.0
    m = 1.5
    tau_rayleigh = 0.008735 * lam_um**-4.08
    tau_aerosol = 0.10 * lam_um**-1.3
    ozone = np.exp(-0.5 * ((WL - 255.0) / 18.0) ** 2) * 5.0 + np.exp(-0.5 * ((WL - 600.0) / 60.0) ** 2) * 0.05
    trans = np.exp(-m * (tau_rayleigh + tau_aerosol + ozone))
    for c, w, d in (
        (720, 9, 0.25), (760, 4, 0.55), (820, 12, 0.3), (940, 22, 0.6), (1130, 30, 0.55),
        (1380, 45, 0.97), (1870, 70, 0.99), (2010, 25, 0.6), (2500, 120, 0.3),
    ):
        trans *= 1.0 - _gauss(c, w, d)
    trans *= np.clip((WL - 290.0) / 30.0, 0.0, 1.0)  # UV ozone cut-off
    direct = _am0() * trans
    diffuse = 0.10 * _am0() * np.exp(-m * tau_aerosol) * (0.55 / lam_um) * np.sqrt(trans)
    spec = direct + diffuse
    return spec * (1000.0 / _trapz(spec, WL))


@lru_cache(maxsize=64)
def _mars(tau_milli: int = 500) -> np.ndarray:
    """Martian surface spectrum: inverse-square AM0 at 1.524 AU, reddened by airborne dust."""
    tau = tau_milli / 1000.0
    spec = _am0() / 1.524**2
    lam_um = WL / 1000.0
    dust = np.exp(-tau * (lam_um / 0.67) ** -0.9)  # dust removes blue light preferentially
    sky = 0.35 * tau / (1.0 + tau) * spec * np.exp(-0.5 * ((WL - 700.0) / 350.0) ** 2)
    out = spec * dust + sky
    for c, w, d in ((1430, 30, 0.35), (1600, 25, 0.2), (2010, 40, 0.6)):  # CO2 bands
        out *= 1.0 - _gauss(c, w, d)
    return out


def spectrum(name: str = "am15g", dust_tau: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Return (wavelength_nm, spectral irradiance W m^-2 nm^-1) for am15g | am0 | mars."""
    if name == "am15g":
        return WL.copy(), _am15g().copy()
    if name == "am0":
        return WL.copy(), _am0().copy()
    if name == "mars":
        return WL.copy(), _mars(int(round(dust_tau * 1000))).copy()
    raise KeyError(f"unknown spectrum: {name}")


def irradiance(name: str = "am15g", dust_tau: float = 0.5) -> float:
    return _trapz(spectrum(name, dust_tau)[1], WL)


def photon_flux_density(irr: np.ndarray) -> np.ndarray:
    """Spectral irradiance (W m^-2 nm^-1) -> photon flux (photons s^-1 m^-2 nm^-1)."""
    return irr / (H * C_LIGHT / (WL * 1e-9))


@lru_cache(maxsize=4096)
def blackbody_photon_flux_above(eg: float, temp: float) -> float:
    """Hemispherical blackbody photon flux (photons s^-1 m^-2) with energy >= eg (eV)."""
    eg = round(float(eg), 5)
    temp = round(float(temp), 3)
    lam = np.arange(100.0, 30000.0, 1.0)
    e_ev = HC_EV_NM / lam
    radiance = planck_spectral(lam, temp) * 1e9  # per m
    flux = np.pi * radiance / (H * C_LIGHT / (lam * 1e-9))
    return _trapz(np.where(e_ev >= eg, flux, 0.0), lam * 1e-9)


@dataclass
class JunctionResult:
    eg: float
    jsc: float  # mA/cm^2
    j0: float  # mA/cm^2
    voc: float  # V


@dataclass
class CellResult:
    spectrum: str
    bandgaps: tuple[float, ...]
    temp: float
    concentration: float
    irradiance: float  # W/m^2 incident on the cell (after concentration, gains)
    jsc: float  # mA/cm^2
    voc: float  # V
    ff: float
    vmp: float
    jmp: float  # mA/cm^2
    efficiency: float  # fraction of incident power
    sq_efficiency: float  # radiative-limit efficiency for the same optics
    subcells: list[JunctionResult] = field(default_factory=list)
    voltage: np.ndarray = field(default_factory=lambda: np.zeros(0))
    current: np.ndarray = field(default_factory=lambda: np.zeros(0))
    power: np.ndarray = field(default_factory=lambda: np.zeros(0))
    losses: dict[str, float] = field(default_factory=dict)
    bands: list[tuple[float, float, float]] = field(default_factory=list)  # (lo_nm, hi_nm, eg)
    gain: float = 1.0

    @property
    def pmp(self) -> float:
        """Maximum power density, mW/cm^2."""
        return self.vmp * self.jmp


def _photocurrent(irr: np.ndarray, e_hi: float, e_lo: float) -> float:
    """Photocurrent density (A/m^2) from photons e_lo <= E < e_hi (eV), EQE = 1."""
    e_ev = HC_EV_NM / WL
    mask = (e_ev >= e_lo) & (e_ev < e_hi)
    return Q * _trapz(np.where(mask, photon_flux_density(irr), 0.0), WL)


def _series_iv(jsc_list: list[float], j0_list: list[float], vt: float, n: int):
    """Series-connected subcells carry the same current; their voltages add."""
    jmax = min(jsc_list)
    t = np.linspace(0.0, 1.0, n)
    j = jmax * (1.0 - (1.0 - t) ** 3) * (1.0 - 1e-12)  # clustered toward the knee
    v = np.zeros_like(j)
    for jsc, j0 in zip(jsc_list, j0_list, strict=True):
        v += vt * np.log((jsc - j) / j0 + 1.0)
    return v, j


def simulate_cell(
    bandgaps: tuple[float, ...] | list[float],
    spectrum_name: str = "am15g",
    temp: float = 298.15,
    concentration: float = 1.0,
    dust_tau: float = 0.5,
    albedo: float = 0.0,
    bifaciality: float = 0.0,
    nonradiative: float = 1.0,
    points: int = 400,
) -> CellResult:
    """Detailed-balance I-V of a single-junction or series multi-junction (tandem) cell.

    ``bandgaps`` are sorted top (highest) to bottom. ``nonradiative`` multiplies the
    recombination current (1 = radiative Shockley-Queisser limit). Rear-side irradiance
    ``albedo * bifaciality`` is added for bifacial cells, which also emit from both faces.
    """
    gaps = tuple(sorted((float(g) for g in bandgaps), reverse=True))
    _, base = spectrum(spectrum_name, dust_tau)
    gain = 1.0 + albedo * bifaciality
    irr = base * concentration * gain
    incident = _trapz(irr, WL)
    vt = KB * temp / Q

    jsc_list: list[float] = []
    j0_rad: list[float] = []
    bands: list[tuple[float, float, float]] = []
    e_hi = np.inf
    for i, eg in enumerate(gaps):
        jsc_list.append(_photocurrent(irr, e_hi, eg))
        sides = 2.0 if (bifaciality > 0 and i == len(gaps) - 1) else 1.0
        j0_rad.append(Q * blackbody_photon_flux_above(eg, temp) * sides)
        lo = HC_EV_NM / e_hi if np.isfinite(e_hi) else float(WL[0])
        bands.append((lo, HC_EV_NM / eg, eg))
        e_hi = eg

    def solve(nr: float):
        j0s = [j0 * nr for j0 in j0_rad]
        v, j = _series_iv(jsc_list, j0s, vt, points)
        p = v * j
        k = int(np.argmax(p))
        voc = float(sum(vt * np.log(js / j0 + 1.0) for js, j0 in zip(jsc_list, j0s, strict=True)))
        jsc = float(min(jsc_list))
        pmp = float(p[k])
        ff = pmp / (voc * jsc) if voc * jsc > 0 else 0.0
        return v, j, p, float(v[k]), float(j[k]), voc, jsc, ff, pmp / incident, j0s

    v, j, p, vmp, jmp, voc, jsc, ff, eff, j0s = solve(nonradiative)
    sq_eff = eff if nonradiative == 1.0 else solve(1.0)[8]

    subs = [
        JunctionResult(eg, js / 10.0, j0 / 10.0, float(vt * np.log(js / j0 + 1.0)))
        for eg, js, j0 in zip(gaps, jsc_list, j0s, strict=True)
    ]

    e_j = H * C_LIGHT / (WL * 1e-9)
    e_ev = HC_EV_NM / WL
    absorbed = therm = 0.0
    e_hi = np.inf
    for eg in gaps:
        mask = (e_ev >= eg) & (e_ev < e_hi)
        absorbed += _trapz(np.where(mask, irr, 0.0), WL)
        therm += _trapz(np.where(mask, irr * (1.0 - eg * Q / e_j), 0.0), WL)
        e_hi = eg
    transmitted = _trapz(np.where(e_ev < gaps[-1], irr, 0.0), WL)
    pmp_w = vmp * jmp  # W/m^2
    losses = {
        "transmitted_below_bandgap": transmitted / incident,
        "thermalization": therm / incident,
        "absorbed": absorbed / incident,
        "converted": pmp_w / incident,
        "junction_and_fill": max(0.0, (absorbed - therm - pmp_w) / incident),
    }
    return CellResult(
        spectrum=spectrum_name,
        bandgaps=gaps,
        temp=temp,
        concentration=concentration,
        irradiance=incident,
        jsc=jsc / 10.0,
        voc=voc,
        ff=ff,
        vmp=vmp,
        jmp=jmp / 10.0,
        efficiency=eff,
        sq_efficiency=sq_eff,
        subcells=subs,
        voltage=v,
        current=j / 10.0,
        power=p / 10.0,
        losses=losses,
        bands=bands,
        gain=gain,
    )


def sq_curve(
    spectrum_name: str = "am15g",
    temp: float = 298.15,
    concentration: float = 1.0,
    egs: np.ndarray | None = None,
    dust_tau: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Single-junction detailed-balance efficiency versus bandgap."""
    egs = np.linspace(0.5, 2.6, 85) if egs is None else np.asarray(egs, dtype=float)
    effs = [simulate_cell((eg,), spectrum_name, temp, concentration, dust_tau, points=200).efficiency for eg in egs]
    return egs, np.array(effs)


def optimize_tandem(
    n: int = 2,
    spectrum_name: str = "am15g",
    temp: float = 298.15,
    concentration: float = 1.0,
    bottom: float | None = None,
    dust_tau: float = 0.5,
) -> tuple[tuple[float, ...], float]:
    """Grid search (coarse then fine) of bandgaps maximising 1- or 2-junction efficiency."""
    if n not in (1, 2):
        raise ValueError("optimize_tandem supports n = 1 or 2")

    def eff(gaps: tuple[float, ...]) -> float:
        return simulate_cell(gaps, spectrum_name, temp, concentration, dust_tau, points=150).efficiency

    best: tuple[float, ...] = ()
    best_eff = -1.0
    if n == 1:
        coarse = [(float(e),) for e in np.linspace(0.7, 2.2, 76)]
    else:
        bots = [bottom] if bottom is not None else list(np.linspace(0.7, 1.6, 19))
        coarse = [(float(t), float(b)) for b in bots for t in np.linspace(b + 0.2, 2.6, 25)]
    for g in coarse:
        e = eff(g)
        if e > best_eff:
            best_eff, best = e, g
    if n == 1:
        fine = [(float(e),) for e in np.linspace(best[0] - 0.02, best[0] + 0.02, 9)]
    else:
        t0, b0 = best
        bs = [b0] if bottom is not None else list(np.linspace(b0 - 0.05, b0 + 0.05, 11))
        fine = [(float(t), float(b)) for t in np.linspace(t0 - 0.05, t0 + 0.05, 11) for b in bs]
    for g in fine:
        e = eff(g)
        if e > best_eff:
            best_eff, best = e, g
    return best, best_eff
