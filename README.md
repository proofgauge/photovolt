# photovolt

CPU-only solar cell semiconductor physics simulator: AM1.5G / AM0 / Mars-surface solar spectra, the **Shockley-Queisser detailed-balance efficiency limit**, and series-connected **multi-junction tandem** I-V / P-V curves. Pure Python + NumPy, dark semiconductor-lab renderer, MIT license.

![photovolt demo](docs/demo.gif)

![photovolt proof sheet](docs/proof-sheet.png)

## Features

- **Spectra**: Planck 5772 K blackbody scaled to the AM0 solar constant (1366.1 W/m²), a parametric AM1.5G clear-sky spectrum normalised to 1000 W/m² (Rayleigh, aerosol, ozone and H₂O/O₂ bands), and a Mars surface spectrum at 1.524 AU (~590 W/m² clear) reddened and attenuated by dust optical depth τ.
- **Detailed balance**: radiative recombination from the hemispherical blackbody photon flux above the bandgap, `Jsc`, `Voc`, fill factor, maximum power point `(Vmp, Jmp)`, and an energy-loss breakdown (sub-bandgap transmission, thermalization, junction + fill-factor loss, converted power).
- **Tandems**: series-connected multi-junction stacks with spectral splitting between sub-cells; the stack current is limited by the weakest sub-cell and sub-cell voltages add. `optimize_tandem` searches bandgaps for current matching.
- **Operating conditions**: cell temperature (K), concentration (suns, `Voc` rises as `kT/q·ln C`), bifacial rear-side albedo gain, and a non-radiative recombination multiplier for practical cell estimates alongside the radiative SQ limit.
- **Dark lab renderer**: spectral irradiance with colour-coded sub-cell absorption bands, thermalization loss and sub-bandgap transmission on top; I-V and P-V curves with a glowing MPPT star below; HUD with efficiency, SQ limit, Voc, Jsc, fill factor, bandgaps and temperature.
- **Local web studio** with sliders and one-click PNG / JSON export.

## Presets

| Preset | Spectrum | Bandgaps (eV) | Notes |
| --- | --- | --- | --- |
| `silicon-perc` | AM1.5G | 1.12 | Single-junction c-Si PERC, ~33% SQ limit / ~26% practical |
| `perovskite-si-tandem` | AM1.5G | 1.68 / 1.12 | 2-junction tandem above the single-junction limit (~43.5% SQ / ~41% practical) |
| `triple-junction-space` | AM0 | 1.88 / 1.42 / 0.67 | GaInP / GaAs / Ge for satellites and deep-space arrays |
| `martian-dust-array` | Mars | 1.88 / 1.42 / 0.67 | Red-shifted, dust-attenuated Mars surface spectrum |
| `concentrator-cpv` | AM1.5G, 500x | 1.88 / 1.42 / 0.67 | Concentrator triple-junction, ~50% SQ / ~48% practical, hot cell at 338 K |
| `bifacial-utility` | AM1.5G | 1.12 | Bifacial Si with +21% rear albedo gain and hot-desert derating at 338 K |

## Quick start

```bash
pip install -e .

photovolt list
photovolt render --preset perovskite-si-tandem -o tandem.png
photovolt analyze --preset silicon-perc --temp 330
photovolt analyze --preset concentrator-cpv --curves -o cpv.json
photovolt sheet -o docs/proof-sheet.png
photovolt demo -o docs/demo.gif
photovolt studio --port 8765
```

`render` and `analyze` accept `--top-eg`, `--bottom-eg` (eV), `--temp` (K), `--concentration` (suns), `--dust` (Mars τ) and `--albedo`.

## Python API

```python
from photovolt import simulate, simulate_cell, sq_curve, optimize_tandem, telemetry

p, res = simulate("triple-junction-space")
print(telemetry(p, res))

sq = simulate_cell((1.34,))                  # radiative limit
print(sq.efficiency, sq.voc, sq.ff)

eg, eff = sq_curve("am15g")
print(optimize_tandem(2, bottom=1.12))      # ((1.67, 1.12), 0.435)
```

## Model notes

The spectra are parametric reconstructions, not the tabulated ASTM G-173 / ASTM E-490 standards, so absolute efficiencies can differ from reference SQ tables by about a percentage point. Cells are modelled with ideal diodes (n = 1), EQE = 1 and no series/shunt resistance; "practical" preset values add a non-radiative recombination multiplier chosen to match typical record-cell levels.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

## License

MIT © 2026 proofgauge
