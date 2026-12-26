"""Command-line interface for photovolt."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .presets import PRESET_KEYS, analysis_json, list_presets, simulate, telemetry
from .renderer import render_demo_gif, render_frame, render_proof_sheet
from .studio import run_studio


def _sim_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", default="silicon-perc", choices=PRESET_KEYS, help="Scenario preset")
    p.add_argument("--top-eg", type=float, default=None, help="Top-cell bandgap override (eV)")
    p.add_argument("--bottom-eg", type=float, default=None, help="Bottom-cell bandgap override (eV, tandems)")
    p.add_argument("--temp", type=float, default=None, help="Cell temperature override (K)")
    p.add_argument("--concentration", type=float, default=None, help="Solar concentration override (suns)")
    p.add_argument("--dust", type=float, default=None, help="Mars dust optical depth tau override")
    p.add_argument("--albedo", type=float, default=None, help="Rear ground albedo override (0..1)")
    p.add_argument("--bifaciality", type=float, help="Rear-side response relative to front (0..1)")
    p.add_argument("--nonradiative", type=float, help="Dark-current multiplier (1 = radiative limit)")
    p.add_argument("--points", type=int, default=400, help="I-V samples including the MPP (minimum 3)")


def _kw(args: argparse.Namespace) -> dict:
    return {
        "top_eg": args.top_eg,
        "bottom_eg": args.bottom_eg,
        "temp": args.temp,
        "concentration": args.concentration,
        "dust_tau": args.dust,
        "albedo": args.albedo,
        "bifaciality": args.bifaciality,
        "nonradiative": args.nonradiative,
        "points": args.points,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="photovolt",
        description="Solar cell detailed-balance, Shockley-Queisser and tandem I-V / P-V simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="List the six scenario presets")

    p_ren = sub.add_parser("render", help="Render a preset to PNG")
    _sim_args(p_ren)
    p_ren.add_argument("--width", type=int, default=960)
    p_ren.add_argument("--height", type=int, default=600)
    p_ren.add_argument("-o", "--output", required=True, help="Output PNG path")

    p_an = sub.add_parser("analyze", help="Print or export detailed-balance telemetry as JSON")
    _sim_args(p_an)
    p_an.add_argument("--curves", action="store_true", help="Include full I-V, P-V and spectrum arrays")
    p_an.add_argument("-o", "--output", default=None, help="Output JSON path (default: stdout)")

    p_sheet = sub.add_parser("sheet", help="Render the 3x2 proof sheet of all presets")
    p_sheet.add_argument("-o", "--output", default="docs/proof-sheet.png")

    p_demo = sub.add_parser("demo", help="Render the animated demo GIF (480x270, 10 fps)")
    p_demo.add_argument("-o", "--output", default="docs/demo.gif")

    p_studio = sub.add_parser("studio", help="Launch the dark-mode local web studio")
    p_studio.add_argument("--host", default="127.0.0.1")
    p_studio.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))


def _run(args: argparse.Namespace) -> int:
    if args.command == "list":
        for p in list_presets():
            gaps = "/".join(f"{g:.2f}" for g in p.bandgaps)
            print(f"{p.key:22s} | {p.spectrum:5s} | {gaps:16s} eV | {p.title} — {p.tagline}")
        return 0
    if args.command in ("render", "analyze"):
        p, res = simulate(args.preset, **_kw(args))
    if args.command == "render":
        img = render_frame(p, res, args.width, args.height)
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        img.save(out, format="PNG")
        print(f"Rendered PNG: {out} ({args.width}x{args.height}) {json.dumps(telemetry(p, res))}")
        return 0
    if args.command == "analyze":
        data = analysis_json(p, res) if args.curves else telemetry(p, res)
        text = json.dumps(data, indent=1, allow_nan=False)
        if args.output and args.output != "-":
            out = Path(args.output)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(text, encoding="utf-8")
            print(f"Exported analysis JSON: {out}")
        else:
            print(text)
        return 0
    if args.command == "sheet":
        print(f"Rendered proof sheet: {render_proof_sheet(args.output)}")
        return 0
    if args.command == "demo":
        out = render_demo_gif(args.output)
        print(f"Rendered demo GIF: {out} ({out.stat().st_size:,} bytes)")
        return 0
    if args.command == "studio":
        run_studio(host=args.host, port=args.port)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
