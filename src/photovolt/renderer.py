"""Dark obsidian semiconductor-lab renderer: spectral absorption panel + I-V / P-V panel."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from ._output import staged_output
from .physics import HC_EV_NM, CellResult, spectrum, sq_curve
from .presets import PRESET_LIST, Preset, simulate, telemetry

BG = (7, 9, 14)
PANEL = (12, 15, 23)
GRID = (30, 36, 50)
TEXT = (232, 236, 244)
MUTED = (138, 148, 168)
AMBER = (255, 176, 64)
CYAN = (56, 214, 240)
SUBCELL_COLORS = [(255, 170, 60), (56, 200, 230), (170, 130, 255)]
THERM = (255, 92, 72)
TRANS = (70, 80, 104)
SPECTRUM_LABEL = {"am15g": "AM1.5G", "am0": "AM0", "mars": "Mars surface"}


def _font(size: int, bold: bool = False):
    names = ["DejaVuSans-Bold.ttf"] if bold else ["DejaVuSans.ttf"]
    for n in names:
        for root in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu/"):
            p = Path(root + n)
            if p.exists():
                return ImageFont.truetype(str(p), max(6, int(size)))
    return ImageFont.load_default()


def _mono(size: int):
    for root in ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/dejavu/"):
        p = Path(root + "DejaVuSansMono.ttf")
        if p.exists():
            return ImageFont.truetype(str(p), max(6, int(size)))
    return ImageFont.load_default()


def _wavelength_rgb(wl: float) -> tuple[int, int, int]:
    if wl < 380:
        r, g, b = 0.5, 0.0, 0.8
    elif wl < 440:
        r, g, b = -(wl - 440) / 60, 0.0, 1.0
    elif wl < 490:
        r, g, b = 0.0, (wl - 440) / 50, 1.0
    elif wl < 510:
        r, g, b = 0.0, 1.0, -(wl - 510) / 20
    elif wl < 580:
        r, g, b = (wl - 510) / 70, 1.0, 0.0
    elif wl < 645:
        r, g, b = 1.0, -(wl - 645) / 65, 0.0
    elif wl <= 780:
        r, g, b = 1.0, 0.0, 0.0
    else:
        r, g, b = 0.55, 0.12, 0.12
    f = 1.0
    if wl < 420:
        f = 0.35 + 0.65 * (wl - 280) / 140
    elif wl > 700:
        f = max(0.35, 1.0 - 0.65 * (wl - 700) / 80) if wl <= 780 else 0.6
    return tuple(int(255 * (c * f) ** 0.8) for c in (max(r, 0), max(g, 0), max(b, 0)))  # type: ignore[return-value]


def _nice_ticks(vmax: float, n: int = 4) -> list[float]:
    if vmax <= 0:
        return [0.0]
    raw = vmax / n
    mag = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if m * mag >= raw:
            step = m * mag
            break
    ticks = []
    v = 0.0
    while v <= vmax * 1.0001:
        ticks.append(v)
        v += step
    return ticks


def _fmt(v: float) -> str:
    if v >= 100:
        return f"{v:.0f}"
    if v >= 10:
        return f"{v:.0f}" if abs(v - round(v)) < 1e-6 else f"{v:.1f}"
    if v >= 1:
        return f"{v:.1f}" if abs(v - round(v)) > 1e-6 else f"{v:.0f}"
    return f"{v:.2g}"


def _dashed_vline(d: ImageDraw.ImageDraw, x: float, y0: float, y1: float, color, width: int = 1, dash: int = 5):
    y = y0
    while y < y1:
        d.line([(x, y), (x, min(y + dash, y1))], fill=color, width=width)
        y += dash * 2


def render_frame(
    p: Preset,
    res: CellResult,
    width: int = 960,
    height: int = 600,
    banner: str | None = None,
    sq_inset: tuple[np.ndarray, np.ndarray] | None = None,
) -> Image.Image:
    if width <= 0 or height <= 0:
        raise ValueError("Chart dimensions must be positive")
    if width < 480 or 16 * height < 9 * width:
        # At smaller sizes the minimum font size pushes labels into one another.
        # Fit a complete chart onto the requested canvas, including wide banners.
        draw_w = max(480, min(width, 16 * height // 9))
        draw_h = max((9 * draw_w + 15) // 16, min(draw_w, round(draw_w * height / width)))
        chart = render_frame(p, res, draw_w, draw_h, banner, sq_inset)
        return ImageOps.pad(chart, (width, height), method=Image.Resampling.LANCZOS, color=BG)
    s = width / 960.0
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img, "RGBA")
    fs = lambda px: max(7, int(round(px * s)))  # noqa: E731

    # ---------- header ----------
    head_h = int(54 * s)
    d.rectangle([0, 0, width, head_h], fill=(10, 13, 20))
    d.line([(0, head_h), (width, head_h)], fill=(40, 46, 64), width=1)
    d.text((int(18 * s), int(8 * s)), p.title, fill=TEXT, font=_font(fs(22), bold=True))
    d.text((int(18 * s), int(34 * s)), p.tagline, fill=MUTED, font=_font(fs(12)))
    brand = banner or "photovolt · detailed balance"
    bw = d.textlength(brand, font=_mono(fs(12)))
    d.text((width - bw - int(18 * s), int(12 * s)), brand, fill=AMBER, font=_mono(fs(12)))
    spec_lbl = SPECTRUM_LABEL.get(p.spectrum, p.spectrum)
    cond = f"{spec_lbl} · {p.concentration:g}x · {p.temp:g} K"
    if p.spectrum == "mars":
        cond += f" · dust tau {p.dust_tau:g}"
    if res.gain > 1.0:
        cond += f" · rear +{(res.gain - 1.0) * 100:g}%"
    cw = d.textlength(cond, font=_mono(fs(12)))
    d.text((width - cw - int(18 * s), int(31 * s)), cond, fill=CYAN, font=_mono(fs(12)))

    # ---------- HUD footer ----------
    hud_h = int(64 * s)
    hud_top = height - hud_h
    d.rectangle([0, hud_top, width, height], fill=(10, 13, 20))
    d.line([(0, hud_top), (width, hud_top)], fill=(40, 46, 64), width=1)
    separator = "/" if len(res.bandgaps) > 2 else " / "
    gaps = separator.join(f"{g:.2f}" for g in res.bandgaps)
    jscale, junit = (1e-3, "A/cm²") if res.jsc >= 1000 else (1.0, "mA/cm²")
    cells = [
        ("EFFICIENCY", f"{res.efficiency * 100:.2f}%", AMBER),
        ("SQ LIMIT", f"{res.sq_efficiency * 100:.2f}%", (255, 214, 140)),
        ("Voc", f"{res.voc:.3f} V", TEXT),
        (f"Jsc {junit}", f"{res.jsc * jscale:.2f}", TEXT),
        ("FILL FACTOR", f"{res.ff * 100:.1f}%", TEXT),
        ("BANDGAP eV", gaps, CYAN),
        ("TEMP", f"{p.temp:g} K", TEXT),
    ]
    n = len(cells)
    cw_ = width / n
    for i, (lab, val, col) in enumerate(cells):
        cx = i * cw_
        if i:
            d.line([(cx, hud_top + 12 * s), (cx, height - 12 * s)], fill=(36, 42, 58), width=1)
        lf = _font(fs(10))
        lw = d.textlength(lab, font=lf)
        d.text((cx + (cw_ - lw) / 2, hud_top + 9 * s), lab, fill=MUTED, font=lf)
        vf = _mono(fs(18 if len(val) < 12 else 14))
        vw = d.textlength(val, font=vf)
        d.text((cx + (cw_ - vw) / 2, hud_top + 28 * s), val, fill=col, font=vf)

    # ---------- panels geometry ----------
    left = int(70 * s)
    right = width - int(64 * s)
    top1 = head_h + int(30 * s)
    bot1 = head_h + int((hud_top - head_h) * 0.47)
    top2 = bot1 + int(52 * s)
    bot2 = hud_top - int(34 * s)

    wl, base = spectrum(p.spectrum, p.dust_tau)
    irr = base * p.concentration * res.gain
    scale_irr, unit = 1.0, "W/m²/nm"
    if irr.max() > 5000:
        scale_irr, unit = 1e-3, "kW/m²/nm"
    irr_p = irr * scale_irr

    # ===== top panel: spectrum =====
    d.rectangle([left, top1, right, bot1], fill=PANEL)
    x_of = lambda w: left + (w - 280.0) / (2500.0 - 280.0) * (right - left)  # noqa: E731
    ymax = float(irr_p.max()) * 1.18
    y_of = lambda v: bot1 - v / ymax * (bot1 - top1)  # noqa: E731

    # fill by columns
    e_ev = HC_EV_NM / wl
    gaps_sorted = res.bandgaps
    px0, px1 = int(left) + 1, int(right)
    for px in range(px0, px1):
        w = 280.0 + (px - left) / (right - left) * (2500.0 - 280.0)
        idx = int(np.clip(round((w - 280.0) / 2.0), 0, len(wl) - 1))
        v = irr_p[idx]
        e = e_ev[idx]
        yv = y_of(v)
        # find absorbing subcell
        sub = None
        e_hi = np.inf
        for i, eg in enumerate(gaps_sorted):
            if eg <= e < e_hi:
                sub = (i, eg)
                break
            e_hi = eg
        if sub is None:
            d.line([(px, yv), (px, bot1)], fill=(*TRANS, 150))
        else:
            i, eg = sub
            col = SUBCELL_COLORS[i % len(SUBCELL_COLORS)]
            useful = eg / e  # fraction of photon energy at the bandgap
            y_split = bot1 - (bot1 - yv) * useful
            d.line([(px, y_split), (px, bot1)], fill=(*col, 175))
            d.line([(px, yv), (px, y_split)], fill=(*THERM, 120))

    # grid + axes
    for t in _nice_ticks(ymax, 4):
        y = y_of(t)
        if t > 0:
            d.line([(left, y), (right, y)], fill=(*GRID, 200), width=1)
        lab = _fmt(t)
        tw = d.textlength(lab, font=_mono(fs(10)))
        d.text((left - tw - 6 * s, y - 6 * s), lab, fill=MUTED, font=_mono(fs(10)))
    for w in (400, 700, 1100, 1500, 1900, 2300):
        x = x_of(w)
        lab = str(w)
        tw = d.textlength(lab, font=_mono(fs(10)))
        d.text((x - tw / 2, bot1 + 5 * s), lab, fill=MUTED, font=_mono(fs(10)))
    d.rectangle([left, top1, right, bot1], outline=(44, 52, 72), width=1)
    xl = "wavelength (nm)"
    d.text((right - d.textlength(xl, font=_font(fs(10))), bot1 + 18 * s), xl, fill=MUTED, font=_font(fs(10)))
    # y label
    yl = f"spectral irradiance ({unit})"
    tmp = Image.new("RGBA", (int(220 * s), int(16 * s)), (0, 0, 0, 0))
    ImageDraw.Draw(tmp).text((0, 0), yl, fill=MUTED, font=_font(fs(10)))
    tmp = tmp.rotate(90, expand=True)
    img.paste(tmp, (int(8 * s), int((top1 + bot1) / 2 - tmp.height / 2)), tmp)

    # spectral curve coloured by wavelength
    pts = [(x_of(w), y_of(v)) for w, v in zip(wl, irr_p, strict=True)]
    for k in range(len(pts) - 1):
        d.line([pts[k], pts[k + 1]], fill=_wavelength_rgb(float(wl[k])), width=max(1, int(round(2 * s))))

    # bandgap markers
    for i, eg in enumerate(gaps_sorted):
        lg = HC_EV_NM / eg
        if lg > 2500:
            continue
        x = x_of(lg)
        col = SUBCELL_COLORS[i % len(SUBCELL_COLORS)]
        _dashed_vline(d, x, top1 + 2, bot1 - 1, (*col, 230), max(1, int(round(s))), max(3, int(4 * s)))
        lab = f"{p.materials[i] if i < len(p.materials) else 'Eg'} {eg:.2f} eV"
        lf = _mono(fs(10))
        tw = d.textlength(lab, font=lf)
        # label to the left of the line if it fits, otherwise right
        lx = x - tw - 5 * s
        if lx < left + 2:
            lx = x + 5 * s
        ly = top1 + 5 * s + i * 15 * s
        d.rectangle([lx - 2 * s, ly - 1 * s, lx + tw + 2 * s, ly + 12 * s], fill=(7, 9, 14, 190))
        d.text((lx, ly), lab, fill=col, font=lf)

    # panel title + legend
    compact = width < 640
    title = "ABSORPTION" if compact else "SOLAR SPECTRUM & ABSORPTION"
    d.text((left, top1 - 20 * s), title, fill=TEXT, font=_font(fs(12), bold=True))
    legend = []
    for i in range(len(gaps_sorted)):
        nm = p.materials[i] if i < len(p.materials) else f"J{i + 1}"
        legend.append((SUBCELL_COLORS[i % 3], nm if compact else f"{nm} absorbed"))
    legend += [(THERM, "thermalization"), (TRANS, "sub-bandgap transmitted")]
    lf = _font(fs(10))
    total = sum(d.textlength(t, font=lf) + 20 * s for _, t in legend)
    lx = right - total
    for col, t in legend:
        d.rectangle([lx, top1 - 17 * s, lx + 10 * s, top1 - 8 * s], fill=(*col, 220))
        d.text((lx + 14 * s, top1 - 19 * s), t, fill=MUTED, font=lf)
        lx += d.textlength(t, font=lf) + 20 * s

    # SQ inset
    if sq_inset is not None:
        egs, effs = sq_inset
        iw, ih = int(190 * s), int(78 * s)
        ix1, iy0 = right - int(12 * s), top1 + int(12 * s)
        ix0, iy1 = ix1 - iw, iy0 + ih
        d.rectangle([ix0, iy0, ix1, iy1], fill=(7, 9, 14, 225), outline=(50, 58, 80))
        e0, e1 = float(egs[0]), float(egs[-1])
        m0, m1 = 0.0, float(effs.max()) * 1.15
        ipts = [
            (ix0 + 6 * s + (e - e0) / (e1 - e0) * (iw - 12 * s), iy1 - 6 * s - (v - m0) / (m1 - m0) * (ih - 22 * s))
            for e, v in zip(egs, effs, strict=True)
        ]
        d.line(ipts, fill=AMBER, width=max(1, int(round(1.5 * s))))
        eg_now = res.bandgaps[0]
        if e0 <= eg_now <= e1:
            xx = ix0 + 6 * s + (eg_now - e0) / (e1 - e0) * (iw - 12 * s)
            yy = iy1 - 6 * s - res.sq_efficiency / (m1 - m0) * (ih - 22 * s)
            r_ = 4 * s
            d.ellipse([xx - r_, yy - r_, xx + r_, yy + r_], fill=CYAN, outline=(255, 255, 255))
        d.text((ix0 + 6 * s, iy0 + 2 * s), "SQ limit vs Eg (eV)", fill=MUTED, font=_font(fs(9)))

    # ===== bottom panel: I-V & P-V =====
    d.rectangle([left, top2, right, bot2], fill=PANEL)
    vmax = res.voc * 1.06
    jmax = float(res.current.max()) * 1.15
    pmax = float(res.power.max()) * 1.35
    pscale, punit = (1e-3, "W/cm²") if pmax > 1000 else (1.0, "mW/cm²")
    vx = lambda v: left + v / vmax * (right - left)  # noqa: E731
    jy = lambda j: bot2 - j / jmax * (bot2 - top2)  # noqa: E731
    py = lambda pw: bot2 - pw / pmax * (bot2 - top2)  # noqa: E731

    for t in _nice_ticks(jmax * jscale, 4):
        y = jy(t / jscale)
        if y < top2 + 4 * s:
            continue
        if t > 0:
            d.line([(left, y), (right, y)], fill=(*GRID, 200), width=1)
        lab = _fmt(t)
        tw = d.textlength(lab, font=_mono(fs(10)))
        d.text((left - tw - 6 * s, y - 6 * s), lab, fill=CYAN, font=_mono(fs(10)))
    for t in _nice_ticks(pmax * pscale, 4):
        y = py(t / pscale)
        if y < top2 + 4 * s:
            continue
        lab = _fmt(t)
        d.text((right + 6 * s, y - 6 * s), lab, fill=AMBER, font=_mono(fs(10)))
    for t in _nice_ticks(vmax, 6):
        if t > vmax:
            continue
        x = vx(t)
        lab = _fmt(t)
        tw = d.textlength(lab, font=_mono(fs(10)))
        d.text((x - tw / 2, bot2 + 5 * s), lab, fill=MUTED, font=_mono(fs(10)))
    d.rectangle([left, top2, right, bot2], outline=(44, 52, 72), width=1)
    xl = "voltage (V)"
    d.text((right - d.textlength(xl, font=_font(fs(10))), bot2 + 18 * s), xl, fill=MUTED, font=_font(fs(10)))
    for label, col, xpos, anchor_right in ((f"current ({junit})", CYAN, int(8 * s), False),
                                           (f"power ({punit})", AMBER, width - int(8 * s), True)):
        tmp = Image.new("RGBA", (int(160 * s), int(16 * s)), (0, 0, 0, 0))
        ImageDraw.Draw(tmp).text((0, 0), label, fill=col, font=_font(fs(10)))
        tmp = tmp.rotate(90, expand=True)
        img.paste(tmp, (xpos if not anchor_right else xpos - tmp.width, int((top2 + bot2) / 2 - tmp.height / 2)), tmp)

    order = np.argsort(res.voltage)
    vv, jj, pp = res.voltage[order], res.current[order], res.power[order]
    # power fill
    poly = [(vx(0), bot2)] + [(vx(v), py(pw)) for v, pw in zip(vv, pp, strict=True)] + [(vx(vv[-1]), bot2)]
    d.polygon(poly, fill=(*AMBER, 38))
    lw = max(2, int(round(2.2 * s)))
    d.line([(vx(v), jy(j)) for v, j in zip(vv, jj, strict=True)], fill=CYAN, width=lw)
    d.line([(vx(v), py(pw)) for v, pw in zip(vv, pp, strict=True)], fill=AMBER, width=lw)

    # MPP rectangle guides
    xm, ym = vx(res.vmp), jy(res.jmp)
    _dashed_vline(d, xm, ym, bot2, (*TEXT, 90), 1, max(3, int(4 * s)))
    x = left
    while x < xm:
        d.line([(x, ym), (min(x + 4 * s, xm), ym)], fill=(*TEXT, 90), width=1)
        x += 8 * s

    # glowing MPPT star
    sx, sy = vx(res.vmp), py(res.vmp * res.jmp)
    for rr, a in ((16, 30), (11, 60), (7, 110)):
        d.ellipse([sx - rr * s, sy - rr * s, sx + rr * s, sy + rr * s], fill=(*AMBER, a))
    star = []
    for k in range(10):
        ang = -np.pi / 2 + k * np.pi / 5
        rad = (7.5 if k % 2 == 0 else 3.2) * s
        star.append((sx + rad * np.cos(ang), sy + rad * np.sin(ang)))
    d.polygon(star, fill=(255, 236, 180), outline=AMBER)
    lab = f"MPP {res.vmp:.2f} V · {res.pmp:.2f} mW/cm²" if res.pmp < 1000 else f"MPP {res.vmp:.2f} V · {res.pmp / 1000:.2f} W/cm²"
    lf = _mono(fs(11))
    tw = d.textlength(lab, font=lf)
    # fixed slot in the empty band between the I-V plateau and the rising P-V ramp
    tx = left + 0.30 * (right - left)
    ty = top2 + 0.28 * (bot2 - top2)
    d.rectangle([tx - 3 * s, ty - 2 * s, tx + tw + 3 * s, ty + 14 * s], fill=(7, 9, 14, 200))
    d.text((tx, ty), lab, fill=(255, 226, 160), font=lf)

    d.text((left, top2 - 20 * s), "I-V & P-V CHARACTERISTICS", fill=TEXT, font=_font(fs(12), bold=True))
    legend = [(CYAN, "I-V"), (AMBER, "P-V"), ((255, 236, 180), "MPPT")]
    if len(res.subcells) > 1:
        values = " / ".join(f"{c.jsc * jscale:.1f}" for c in res.subcells)
        legend.append((MUTED, f"subcell Jsc {values} {junit}"))
    lf = _font(fs(10))
    total = sum(d.textlength(t, font=lf) + 20 * s for _, t in legend)
    lx = right - total
    for col, t in legend:
        d.rectangle([lx, top2 - 17 * s, lx + 10 * s, top2 - 8 * s], fill=col)
        d.text((lx + 14 * s, top2 - 19 * s), t, fill=MUTED, font=lf)
        lx += d.textlength(t, font=lf) + 20 * s
    return img


def render_preset(key: str, width: int = 960, height: int = 600, **overrides) -> Image.Image:
    p, res = simulate(key, **overrides)
    return render_frame(p, res, width, height)


def render_proof_sheet(output: str | Path = "docs/proof-sheet.png") -> Path:
    out = Path(output)
    with staged_output(out, ".png") as staged:
        _proof_sheet().save(staged, format="PNG")
    return out


def _proof_sheet() -> Image.Image:
    tw, th = 800, 500
    cols, rows = 3, 2
    pad, header = 18, 76
    W = cols * tw + (cols + 1) * pad
    H = header + rows * th + (rows + 1) * pad
    sheet = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(sheet)
    d.text((pad + 4, 14), "photovolt v1.0.0 — Solar Cell Physics · Shockley-Queisser Limit · Tandem I-V / P-V",
           fill=TEXT, font=_font(26, bold=True))
    d.text((pad + 4, 48), "AM1.5G / AM0 / Mars spectra · detailed-balance radiative limit · series multi-junction current matching · MIT license",
           fill=MUTED, font=_font(15))
    for i, p in enumerate(PRESET_LIST):
        pr, res = simulate(p.key)
        tile = render_frame(pr, res, tw, th)
        r, c = divmod(i, cols)
        x = pad + c * (tw + pad)
        y = header + pad + r * (th + pad)
        sheet.paste(tile, (x, y))
        ImageDraw.Draw(sheet).rectangle([x, y, x + tw - 1, y + th - 1], outline=(44, 52, 72), width=1)
    return sheet


def demo_frames(n_single: int = 30, n_tandem: int = 30) -> list[Image.Image]:
    """Bandgap sweep across the SQ peak, then tandem top-bandgap current-matching sweep."""
    from dataclasses import replace

    frames: list[Image.Image] = []
    egs, effs = sq_curve("am15g")
    base = PRESET_LIST[0]
    sweep = np.concatenate([np.linspace(0.75, 2.1, n_single), np.linspace(2.1, 0.75, n_single // 3)])
    for eg in sweep:
        p = replace(base, key="sq-sweep", title="Shockley-Queisser Sweep", nonradiative=1.0,
                    tagline="Single-junction bandgap sweep at the radiative limit",
                    bandgaps=(float(eg),), materials=("Eg",))
        _, res = simulate(p)
        frames.append(render_frame(p, res, 480, 270, banner=f"Eg = {eg:.2f} eV", sq_inset=(egs, effs)))
    tb = PRESET_LIST[1]
    sweep2 = np.concatenate([np.linspace(1.30, 2.20, n_tandem), np.linspace(2.20, 1.30, n_tandem // 3)])
    for top in sweep2:
        p = replace(tb, key="tandem-sweep", title="Tandem Current Matching", nonradiative=1.0,
                    tagline="Perovskite top bandgap tuned for series current matching on silicon",
                    bandgaps=(float(top), 1.12), materials=("Top", "Si"))
        _, res = simulate(p)
        frames.append(render_frame(p, res, 480, 270, banner=f"top Eg = {top:.2f} eV"))
    return frames


def render_demo_gif(output: str | Path = "docs/demo.gif") -> Path:
    out = Path(output)
    with staged_output(out, ".gif") as staged:
        imgs = demo_frames()
        pal = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE) for im in imgs]
        pal[0].save(staged, save_all=True, append_images=pal[1:], duration=100, loop=0, optimize=True)
    return out


__all__ = ["demo_frames", "render_demo_gif", "render_frame", "render_preset", "render_proof_sheet", "telemetry"]
