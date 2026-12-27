"""Semiconductor detailed-balance physics: solar spectra, Shockley-Queisser limit and tandems."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache, lru_cache

import numpy as np

Q = 1.602176634e-19  # C
H = 6.62607015e-34  # J s
C_LIGHT = 2.99792458e8  # m/s
KB = 1.380649e-23  # J/K
HC_EV_NM = H * C_LIGHT * 1e9 / Q  # eV nm
T_SUN = 5772.0
AM0_IRRADIANCE = 1366.1  # W/m^2

WL = np.arange(280.0, 2500.0 + 1e-9, 2.0)  # nm


def _trapz(y: np.ndarray, x: np.ndarray) -> float:
    # Support NumPy 1.26, which predates np.trapezoid.
    return float(np.sum(np.diff(x) * (y[:-1] + y[1:])) / 2.0)


def _positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def planck_spectral(wl_nm: np.ndarray, temp: float) -> np.ndarray:
    """Blackbody spectral radiance per unit wavelength, W m^-2 sr^-1 nm^-1."""
    _positive(temp, "Temperature (K)")
    lam = np.asarray(wl_nm, dtype=float) * 1e-9
    if np.any(~np.isfinite(lam)) or np.any(lam <= 0):
        raise ValueError("Wavelengths (nm) must be finite and positive")
    x = H * C_LIGHT / (lam * KB * temp)
    with np.errstate(over="ignore"):  # radiance vanishes in the high-energy tail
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
def _mars(tau: float = 0.5) -> np.ndarray:
    """Martian surface spectrum: inverse-square AM0 at 1.524 AU, reddened by airborne dust."""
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
    if not math.isfinite(dust_tau) or dust_tau < 0:
        raise ValueError("Dust optical depth must be finite and non-negative")
    if name == "am15g":
        return WL.copy(), _am15g().copy()
    if name == "am0":
        return WL.copy(), _am0().copy()
    if name == "mars":
        return WL.copy(), _mars(float(dust_tau)).copy()
    raise KeyError(f"unknown spectrum: {name}")


def irradiance(name: str = "am15g", dust_tau: float = 0.5) -> float:
    return _trapz(spectrum(name, dust_tau)[1], WL)


def photon_flux_density(irr: np.ndarray) -> np.ndarray:
    """Spectral irradiance (W m^-2 nm^-1) -> photon flux (photons s^-1 m^-2 nm^-1)."""
    return irr / (H * C_LIGHT / (WL * 1e-9))


@lru_cache(maxsize=4096)
def blackbody_photon_flux_above(eg: float, temp: float) -> float:
    """Hemispherical blackbody photon flux (photons s^-1 m^-2) with energy >= eg (eV)."""
    _positive(temp, "Temperature (K)")
    if not math.isfinite(eg) or eg < 0:
        raise ValueError("Bandgap (eV) must be finite and non-negative")
    # Integrate x²/(exp(x)-1) from x = Eg/kT to infinity. Expand the
    # denominator as a geometric series and integrate each exponential exactly.
    vt = KB * temp / Q
    _positive(vt, "Thermal voltage")
    x = float(eg) / vt
    if x < 0.5:
        # Near zero subtract the integrated Taylor series from 2*zeta(3).
        z = x * x
        tail = (
            1 / 48
            + z * (-1 / 4320 + z * (1 / 241920 + z * (-1 / 12096000 + z / 574801920)))
        )
        integral = 2.4041138063191885 - z * (0.5 - x / 6 + z * tail)
    else:
        decay = math.exp(-x)
        integral = 0.0
        weight = decay
        n = 1
        while weight:
            term = weight * (x * x + 2 * x / n + 2 / n**2) / n
            if integral + term == integral:
                break
            integral += term
            n += 1
            weight *= decay
    try:
        return 2 * math.pi * (KB * temp / H) ** 3 / C_LIGHT**2 * integral
    except OverflowError as exc:
        raise ValueError("Thermal photon flux exceeds numeric range") from exc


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


def _band_integrals(irr: np.ndarray, lo: float, hi: float) -> tuple[float, float]:
    """Absorbed W/m² and photocurrent A/m² for a wavelength interval in nm."""
    lo, hi = max(lo, WL[0]), min(hi, WL[-1])
    if hi <= lo:
        return 0.0, 0.0
    # Split grid intervals at the exact band edges, then integrate the
    # piecewise-linear irradiance and its first moment (photon count).
    start = np.searchsorted(WL, lo, side="right")
    stop = np.searchsorted(WL, hi, side="left")
    wl = np.concatenate(([lo], WL[start:stop], [hi]))
    y = np.interp(wl, WL, irr)
    left, right = wl[:-1], wl[1:]
    moment = np.sum(np.diff(wl) * ((2 * left + right) * y[:-1] + (left + 2 * right) * y[1:])) / 6
    return _trapz(y, wl), float(moment / HC_EV_NM)


def _peak_current(pairs: list[tuple[float, float]], jsc: float, voc: float) -> float:
    """Find the zero of d(J V)/dJ in thermal-voltage units, capped at Jsc."""
    def slope(j: float) -> float:
        return sum(math.log1p((js - j) / dark) - j / (js - j + dark) for js, dark in pairs)

    if slope(jsc) >= 0:
        return jsc

    # The power curve is strictly concave. Maintain a sign bracket so that
    # a poor Newton step (e.g. a strongly mismatched stack) can use bisection.
    lo, hi = 0.0, jsc
    j = jsc * ((voc + 1.0) / (voc + 2.0))
    for _ in range(12):
        derivative = slope(j)
        if derivative > 0:
            lo = j
        else:
            hi = j
        curvature = 0.0
        for js, dark in pairs:
            residual = js - j + dark
            curvature += (2.0 + j / residual) / residual
        if not 0 < curvature < math.inf:
            break
        step = derivative / curvature
        if abs(step) <= math.ulp(j):
            return j
        j += step
        if not lo < j < hi:
            break
    for _ in range(56):
        mid = (lo + hi) / 2
        if slope(mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _series_iv(jsc_list: list[float], j0_list: list[float], vt: float, n: int):
    """Sample the first quadrant, including the intercepts and maximum power point."""
    pairs = list(zip(jsc_list, j0_list, strict=True))
    jsc = min(jsc_list)

    def voltage(j: float) -> float:
        return sum(math.log1p((js - j) / dark) for js, dark in pairs)

    voc = voltage(0.0)
    _positive(voc, "Reduced open-circuit voltage")
    jmp = _peak_current(pairs, jsc, voc)
    vmp = voltage(jmp)
    if n == 3:
        # Searches only need the two intercepts and the peak. There is no
        # interior IV sample to invert at this resolution.
        return vt * np.array([voc, vmp, 0.0]), np.array([0.0, jmp, jsc])
    k = n // 2
    v = np.concatenate((np.linspace(voc, vmp, k, endpoint=False), np.linspace(vmp, 0, n - k)))

    if len(pairs) == 1:
        j = jsc - j0_list[0] * np.expm1(v)
    else:
        # Invert the sum of junction voltages on the entire voltage grid.
        # The model caps current at the weakest photocurrent. It does not
        # credit additional current from reverse bias or junction breakdown.
        low = np.zeros_like(v)
        high = np.full_like(v, jsc)
        for _ in range(54):
            mid = (low + high) / 2
            series_v = sum(np.log1p((js - mid) / dark) for js, dark in pairs)
            increase = series_v > v
            low = np.where(increase, mid, low)
            high = np.where(increase, high, mid)
        j = (low + high) / 2
    j[0], j[k], j[-1] = 0.0, jmp, jsc
    return vt * v, j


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
    if not gaps or len(set(gaps)) != len(gaps):
        raise ValueError("Use at least one bandgap and give each junction a distinct bandgap")
    for gap in gaps:
        _positive(gap, "Bandgap (eV)")
    _positive(temp, "Temperature (K)")
    _positive(concentration, "Concentration (suns)")
    if not 0 <= albedo <= 1 or not 0 <= bifaciality <= 1:
        raise ValueError("Albedo and bifaciality must both be between 0 and 1")
    if not math.isfinite(nonradiative) or nonradiative < 1:
        raise ValueError("Nonradiative multiplier must be finite and at least 1")
    if not isinstance(points, (int, np.integer)) or points < 3:
        raise ValueError("At least 3 integer samples are needed for open circuit, MPP and short circuit")

    _, base = spectrum(spectrum_name, dust_tau)
    gain = 1.0 + albedo * bifaciality
    irr = base * concentration * gain
    incident = _trapz(irr, WL)
    _positive(incident, "Incident irradiance (W/m²)")
    vt = KB * temp / Q

    jsc_list: list[float] = []
    j0_rad: list[float] = []
    bands: list[tuple[float, float, float]] = []
    absorbed = therm = 0.0
    lo = float(WL[0])
    for i, eg in enumerate(gaps):
        hi = min(HC_EV_NM / eg, float(WL[-1]))
        energy, js = _band_integrals(irr, lo, hi)
        if js <= 0:
            raise ValueError(f"Bandgap {eg:g} eV receives no light in the 280–2500 nm spectrum")
        absorbed += energy
        therm += energy - eg * js  # Eg (eV) per charge times current density gives W/m²
        jsc_list.append(js)
        sides = 2.0 if (bifaciality > 0 and i == len(gaps) - 1) else 1.0
        dark = Q * blackbody_photon_flux_above(eg, temp) * sides
        _positive(dark * nonradiative, "Dark current at the requested temperature and bandgap")
        j0_rad.append(dark)
        bands.append((lo, hi, eg))
        lo = hi

    def solve(nr: float, count: int):
        return _series_iv(jsc_list, [j0 * nr for j0 in j0_rad], vt, count)

    v, j = solve(nonradiative, points)
    p = v * j
    k = points // 2
    vmp, jmp = float(v[k]), float(j[k])
    voc, jsc = float(v[0]), float(j[-1])
    pmp_w = vmp * jmp
    if pmp_w > absorbed - therm:
        raise ValueError("Converted power exceeds the available bandgap energy")
    ff = pmp_w / (voc * jsc)
    eff = pmp_w / incident
    sq_eff = eff
    if nonradiative != 1.0:
        rad_v, rad_j = solve(1.0, 3)
        sq_eff = float(rad_v[1] * rad_j[1] / incident)

    subs = []
    for eg, js, dark in zip(gaps, jsc_list, j0_rad, strict=True):
        j0 = dark * nonradiative
        subs.append(JunctionResult(eg, js / 10.0, j0 / 10.0, vt * math.log1p(js / j0)))

    transmitted = max(0.0, incident - absorbed)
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
    effs = [simulate_cell((eg,), spectrum_name, temp, concentration, dust_tau, points=3).efficiency for eg in egs]
    return egs, np.array(effs)


def _best_peak(
    score: Callable[[float], float], lower: float, upper: float, spacing: float,
) -> tuple[float, float]:
    """Bracket sampled peaks, then refine each bracket by golden-section search."""
    grid = np.linspace(lower, upper, max(8, math.ceil((upper - lower) / spacing)) + 1)
    values = [score(float(x)) for x in grid]
    best = int(np.argmax(values))
    x_best, peak = float(grid[best]), values[best]
    ratio = (math.sqrt(5) - 1) / 2
    for i, value in enumerate(values):
        left, right = max(i - 1, 0), min(i + 1, len(grid) - 1)
        if value <= 0 or value < max(values[left], values[right]):
            continue
        a, b = float(grid[left]), float(grid[right])
        c, d = b - ratio * (b - a), a + ratio * (b - a)
        fc, fd = score(c), score(d)
        while b - a > 1e-6:
            if fc < fd:
                a, c, fc = c, d, fd
                d = a + ratio * (b - a)
                fd = score(d)
            else:
                b, d, fd = d, c, fc
                c = b - ratio * (b - a)
                fc = score(c)
        if max(fc, fd) > peak:
            x_best, peak = (c, fc) if fc > fd else (d, fd)
    return x_best, peak


def optimize_tandem(
    n: int = 2,
    spectrum_name: str = "am15g",
    temp: float = 298.15,
    concentration: float = 1.0,
    bottom: float | None = None,
    dust_tau: float = 0.5,
) -> tuple[tuple[float, ...], float]:
    """Search illuminated bandgaps for the best sampled radiative efficiency.

    Each candidate has a strict top-to-bottom ordering. A supplied bottom
    gap stays fixed. Refine the sampled peaks in each dimension separately,
    since absorption bands can give the objective several local maxima.
    """
    if n not in (1, 2):
        raise ValueError("optimize_tandem supports n = 1 or 2")
    if bottom is not None:
        if n != 2:
            raise ValueError("A fixed bottom bandgap requires two junctions")
        bottom = float(bottom)
        _positive(bottom, "Bottom bandgap (eV)")

    _positive(temp, "Temperature (K)")
    _positive(concentration, "Concentration (suns)")
    # The first and last illuminated intervals include the adjacent zero
    # samples of the piecewise-linear input. A threshold at the short-wave
    # edge absorbs no light. A threshold at the long-wave edge absorbs all.
    wl, irr = spectrum(spectrum_name, dust_tau)
    lit = np.flatnonzero(irr > 0)
    if not len(lit):
        raise ValueError("The spectrum contains no light")
    lower = HC_EV_NM / float(wl[min(lit[-1] + 1, len(wl) - 1)])
    upper = HC_EV_NM / float(wl[max(0, lit[0] - 1)])
    if bottom is not None and bottom >= upper:
        raise ValueError("Bottom bandgap leaves no illuminated top junction")

    irr = irr * concentration
    incident = _trapz(irr, wl)
    _positive(incident, "Incident irradiance (W/m²)")
    vt = KB * temp / Q

    # Very cold inputs can make the dark current in the far UV too small
    # for a finite photocurrent / dark-current ratio. Bound that tail only.
    _, total_current = _band_integrals(irr, float(wl[0]), float(wl[-1]))

    def representable(gap: float) -> bool:
        dark = Q * blackbody_photon_flux_above(gap, temp)
        return dark > 0 and math.isfinite(total_current / dark)

    if not representable(upper):
        lo, hi = lower, upper
        if not representable(lo):
            raise ValueError("Dark current outside numerical range at this temperature")
        for _ in range(54):
            mid = (lo + hi) / 2
            if representable(mid):
                lo = mid
            else:
                hi = mid
        upper = lo
        if bottom is not None and bottom >= upper:
            raise ValueError("Bottom bandgap outside numerical range at this temperature")

    @cache
    def layer(gap: float) -> tuple[float, float]:
        _, current = _band_integrals(irr, float(wl[0]), HC_EV_NM / gap)
        dark = Q * blackbody_photon_flux_above(gap, temp)
        _positive(dark, "Dark current at the requested temperature and bandgap")
        return current, dark

    def score(top: float, base: float | None = None) -> float:
        if top >= upper or (base is not None and top <= max(lower, base)):
            return 0.0
        js, dark = layer(top)
        currents, darks = [js], [dark]
        if base is not None:
            total, dark_bottom = layer(base)
            bottom_current = total - js
            if bottom_current <= 0:
                return 0.0
            currents.append(bottom_current)
            darks.append(dark_bottom)
        v, j = _series_iv(currents, darks, vt, 3)
        return float(v[1] * j[1] / incident)

    def result(gaps: tuple[float, ...]) -> tuple[tuple[float, ...], float]:
        # Re-evaluate the winner by integrating each band directly. This
        # also applies the public solver's full energy balance checks.
        cell = simulate_cell(gaps, spectrum_name, temp, concentration, dust_tau, points=3)
        return gaps, cell.efficiency

    if n == 1:
        gap, _ = _best_peak(score, lower, upper, 0.02)
        return result((gap,))

    @cache
    def best_top(b: float) -> tuple[float, float]:
        start = max(b, lower)
        if start >= upper:
            return upper, 0.0
        return _best_peak(
            lambda t: score(t, b),
            start, upper, 0.05,
        )

    if bottom is None:
        bottom, _ = _best_peak(lambda b: best_top(b)[1], lower, upper, 0.05)
    top, value = best_top(bottom)
    if not bottom < top < upper or value <= 0:
        raise ValueError("No illuminated tandem within the available bandgaps")
    return result((top, bottom))
