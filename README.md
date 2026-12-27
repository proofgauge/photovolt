# photovolt

CPU-only solar cell semiconductor physics simulator: AM1.5G / AM0 / Mars-surface solar spectra, the **Shockley-Queisser detailed-balance efficiency limit**, and series-connected **multi-junction tandem** I-V / P-V curves. Pure Python + NumPy, dark semiconductor-lab renderer, MIT license.

[日本語の実習ガイド](docs/measurements-ja.md) · [Reproduce the power balance](#reproduce-the-power-balance)

![photovolt demo](docs/demo.gif)

![photovolt proof sheet](docs/proof-sheet.png)

## Features

- **Spectra**: Planck 5772 K blackbody scaled to the AM0 solar constant (1366.1 W/m²), a parametric AM1.5G clear-sky spectrum normalised to 1000 W/m² (Rayleigh, aerosol, ozone and H₂O/O₂ bands), and a Mars surface spectrum at 1.524 AU (~590 W/m² clear) reddened and attenuated by dust optical depth τ.
- **Detailed balance**: radiative recombination from the hemispherical blackbody photon flux above the bandgap, `Jsc`, `Voc`, fill factor, maximum power point `(Vmp, Jmp)`, and an energy-loss breakdown (sub-bandgap transmission, thermalization, junction + fill-factor loss, converted power).
- **Tandems**: series-connected multi-junction stacks with spectral splitting between sub-cells; the stack current is limited by the weakest sub-cell and sub-cell voltages add. `optimize_tandem` searches illuminated bandgaps for radiative efficiency at the common current.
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
photovolt analyze --preset concentrator-cpv --curves --points 401 -o cpv.json
photovolt sheet -o docs/proof-sheet.png
photovolt demo -o docs/demo.gif
photovolt studio --port 8765
```

`render` and `analyze` accept `--top-eg`, `--bottom-eg` (eV), `--temp` (K), `--concentration` (suns), `--dust` (Mars τ), `--albedo`, `--bifaciality`, `--nonradiative` and `--points`. Set the nonradiative multiplier to 1 for the radiative limit. Larger factors increase the diode dark current.

Each junction must receive light within the model's spectral range. Preset bandgaps must decrease from the top material to the bottom. A single junction has no bottom override. For rear illumination, choose positive albedo and bifaciality values up to 1. The bifacial preset already supplies both. Invalid conditions exit with status 2 before export.

## Match Studio to a chart or data file

Select **Concentrator CPV 500x**. Studio starts at 1.88 / 1.42 / 0.67 eV,
338.15 K and exactly 500 suns. One step to the right on the logarithmic
concentration slider gives 512.861 suns. Stepping back restores 500 suns.
Use these commands to reproduce that first step and a Mars dust experiment.

```bash
photovolt render --preset concentrator-cpv --concentration 512.861 -o cpv-step.png
photovolt analyze --preset martian-dust-array --dust 0.51 --curves -o mars.json
photovolt analyze --preset silicon-perc --albedo 0.30 --bifaciality 0.70
```

The Mars slider shows optical depth τ directly, from 0 to 3. Increasing
τ from 0.50 to 0.51 reduces modeled irradiance from about 404.25 to
401.57 W/m². Local API requests accept `dust=0.51`. Older Mars URLs using
`env` still map 0–1 to τ of 0–3. Supply only one of the two parameters.

For other spectra the slider controls rear albedo. A positive setting on
a single-sided preset assumes 0.70 bifaciality in Studio. The readings
show that assumption and the resulting rear gain. Returning to zero
restores the original cell. The bifacial preset keeps its two-sided
response at zero albedo.

Use `.png` for charts and sheets, `.gif` for the demo and `.json` for
data. Plain filenames without an extension also work. A mismatched
extension, symbolic link or multiply linked file is rejected. Exports
replace regular files only after a successful write in the same directory.
The writer checks for changes to the destination before replacing it and
keeps existing permission bits. Use a separate path for each writer.
The final check and replacement are separate operations.
For readable labels, use at least 960 × 600 pixels. Smaller thumbnails
use a scaled chart and canvases wider than 16:9 add side margins.

## Reproduce the power balance

Run the `cpv.json` example above. The 500-sun preset delivers about **23.984 W/cm²** at maximum power for 500,000 W/m² of incident irradiance, giving **47.97%** efficiency in this model. The JSON uses mA/cm² for current density and mW/cm² for power density. Multiplying either by 10 converts it to A/m² or W/m² respectively.

```python
import json
import math
from pathlib import Path

data = json.loads(Path("cpv.json").read_text(encoding="utf-8"))
iv = data["iv_curve"]
i = data["iv_mpp_index"]
pmp = 10 * iv["voltage_v"][i] * iv["current_ma_cm2"][i]
incident = data["incident_irradiance_w_m2"]
assert math.isclose(pmp / incident, data["efficiency"])
assert math.isclose(sum(data["power_balance_w_m2"].values()), incident)
print(f"{pmp:.1f} W/m² at {100 * data['efficiency']:.2f}% efficiency")
```

- `--curves` includes every I-V and P-V sample in descending voltage order. The first sample is open circuit, the last is short circuit, and `iv_mpp_index` identifies the maximum power point. The default is 400 samples. Any count of at least three preserves those three operating points. Use `-o -` to write JSON to stdout.
- `spectrum_curve` includes all 1,111 irradiance samples from 280 to 2,500 nm at 2 nm spacing, including concentration and rear gain. Trapezoidal integration with respect to wavelength in nm recovers incident W/m².
- `power_balance_w_m2` partitions incident power into transmission, thermalization, junction and fill-factor losses, and electrical output. The separate `losses` fields are fractions. The `absorbed` fraction is a subtotal.
- The legacy `waste_heat_w_m2` field now gives an **upper bound** on heat from absorbed energy. Transmitted light is excluded. Radiative losses are included, so this value alone cannot predict cell temperature.

## Search radiative efficiency

Compare a single junction, a two-junction stack with a fixed bottom gap
and a stack where both gaps can vary. These examples use the same AM1.5G
model at 298.15 K and one sun.

```bash
photovolt optimize --junctions 1
photovolt optimize --bottom-eg 1.12 --curves --points 401 -o candidate.json
photovolt optimize --junctions 2
```

| Constraint | Bandgaps, top first (eV) | Radiative efficiency |
| --- | --- | ---: |
| Single junction | 1.1462 | 33.26% |
| Fixed bottom gap | 1.6743 / 1.1200 | 43.54% |
| Both gaps free | 1.5517 / 0.9427 | 45.06% |

The command accepts `--spectrum am15g|am0|mars`, `--temp` and
`--concentration`. For Mars, set `--dust` to the desired optical depth.
A supplied `--bottom-eg` stays fixed and requires two junctions. The top
gap must exceed it. The report uses the same units as `analyze`, sets
`preset` to `null` and records the search in `optimization`. The reported
efficiency comes from a fresh simulation of the selected gaps. Changing
`--points` changes the exported curve resolution only.

The search uses the illuminated wavelength range, skipping the extreme UV
tail if the dark-current ratio would overflow at low temperature. It
samples gaps at most 0.02 eV apart for a single junction or 0.05 eV apart
per dimension for a tandem. It then refines each sampled peak by
golden-section search to a bracket width of 0.000001 eV. Very narrow peaks
between samples can be missed. This is a numerical comparison of ideal
junctions. Real material choices need measured spectra and device data.

## Python API

```python
from photovolt import simulate, simulate_cell, sq_curve, optimize_tandem, telemetry

p, res = simulate("triple-junction-space")
print(telemetry(p, res))

sq = simulate_cell((1.34,))                  # radiative limit
print(sq.efficiency, sq.voc, sq.ff)

eg, eff = sq_curve("am15g")
print(optimize_tandem(2, bottom=1.12))      # top ≈ 1.6743 eV, efficiency ≈ 0.4354
```

## Model notes

The spectra are parametric teaching models normalized over the sampled wavelength range. For comparison with experiments, use measured spectra and device parameters. These presets assume ideal diodes (n = 1), EQE = 1 and zero resistive loss. The “practical” presets add illustrative nonradiative recombination.

Within each wavelength interval, irradiance varies linearly. The solver splits intervals at the band edges and integrates both power and photon flux. Dark current uses the hemispherical Planck integral from the bandgap to infinity. For a series stack, the junction voltages add at common current. The current is capped at the weakest photocurrent, with no additional reverse-bias or breakdown current. The solver finds the peak of J × V before sampling the curve, so plot resolution does not set the reported efficiency.

## Development

```bash
pip install -e ".[dev]"
pytest
ruff check .
```

`tests/test_numerics.py` checks analytic integrals on a synthetic spectrum, independent thermal photon-flux reference values, diode equations, curve endpoints, power units and CLI validation.
`tests/test_bandgap_search.py` checks the optimum on a uniform spectrum,
the order of fixed-bottom tandems, agreement with direct power
maximization and reproducibility of the CLI export.

## License

MIT © 2026 proofgauge

### Checking the Studio preview

Run `photovolt studio` and open the local URL printed by the command.
The preview, readings and downloads update together. During an update the
links are unavailable, so a slow response for an earlier slider position
cannot export the wrong result. **Retry preview** keeps the current
conditions after an error. **Reset to Preset** restores all original values.
Both export links request a download in the browser, keeping the Studio
open. For example, the Martian preset exports `martian-dust-array.png`
and `martian-dust-array-analysis.json`. On narrow screens, the preview
follows the controls.

Run `python -m pytest -q tests/test_studio_page.py tests/test_studio_conditions.py`
with Node.js on PATH to check the served script, preset controls,
CLI agreement and export safety.

To check the layout locally, start `photovolt studio` on the loopback address.
With Node.js, Playwright and the chosen browser installed, set `STUDIO_URL`
to the local URL printed by Studio. Run a command below in a second terminal.
The test checks eight widths from 320 to 1280 pixels, retries a failed request,
verifies the JSON downloads and compares the PNG file with the preview bytes.
Chromium is the default. Set `CHROMIUM_PATH` to use a local Chromium executable.
Playwright is only needed for this test.

```sh
node tests/check-studio.cjs "$STUDIO_URL"
STUDIO_BROWSER=webkit node tests/check-studio.cjs "$STUDIO_URL"
STUDIO_BROWSER=firefox node tests/check-studio.cjs "$STUDIO_URL"
```
