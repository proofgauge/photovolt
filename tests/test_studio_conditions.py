"""Check preset changes and exported charts without a server or network."""

import json
import re
import shutil
import subprocess
from pathlib import Path
from urllib.parse import parse_qs

import pytest
from PIL import Image

from photovolt import analysis_json, studio
from photovolt.cli import main


def _analysis(query):
    return analysis_json(*studio._simulate(studio.parse_params(parse_qs(query))))


def _run_studio(checks):
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required to exercise the Studio controls")
    page = studio.studio_html()
    options = {
        key: dict(re.findall(r'data-(\w+)="([^"]+)"', attrs))
        for key, attrs in re.findall(r'<option value="([^"]+)" ([^>]+)>', page)
    }
    script = page.split("<script>", 1)[1].split("</script>", 1)[0]
    mock = """
const assert = require("node:assert/strict");
const fields = {};
const document = {getElementById(id) {
  return fields[id] ??= {setAttribute(key, value) { this[key] = value; },
                         removeAttribute(key) { delete this[key]; }, addEventListener(){}};
}};
function setTimeout() {} // inspect requests before the debounced fetch
function choose(key) {
  const preset = document.getElementById("preset");
  preset.value = key;
  preset.selectedOptions = [{dataset: options[key]}];
}
choose("concentrator-cpv");
"""
    js = "const options = " + json.dumps(options) + ";\n" + mock + script + checks
    subprocess.run([node, "-"], input=js.encode(), check=True)


def test_slider_start_and_round_trip():
    checks = """
assert.equal(fields.v_top.textContent, "1.88 eV");
assert.equal(fields.v_bottom.textContent, "0.67 eV");
assert.equal(fields.v_temp.textContent, "338.15 K");
assert.equal(fields.v_conc.textContent, "500 suns");
assert.equal(Number(el.conc.value), 2.70);
el.conc.value = "2.71";
assert.equal(q(), "preset=concentrator-cpv&conc=512.861");
el.conc.value = "2.70";
assert.equal(q(), "preset=concentrator-cpv");
choose("martian-dust-array");
resetControls();
assert.equal(fields.v_env.textContent, "0.50");
assert.equal(el.env.max, "3");
el.env.value = "0.51";
assert.equal(q(), "preset=martian-dust-array&dust=0.51");
choose("silicon-perc");
resetControls();
assert.equal(el.bottom.disabled, true);
assert.equal(q(), "preset=silicon-perc");
"""
    _run_studio(checks)


def test_download_names_follow_the_last_rendered_preset():
    checks = """
class Image { async decode() {} }
async function fetch() { return {ok: true, json: async () => ({})}; }
showResults = () => {};
async function check() {
  await loadResult(q(), revision);
  assert.equal(png.download, "concentrator-cpv.png");
  assert.equal(jsonLink.download, "concentrator-cpv-analysis.json");
  const stale = loadResult(q(), revision);
  choose("martian-dust-array");
  resetControls();
  await stale;
  for (const link of [png, jsonLink]) {
    assert.equal(link.href, undefined);
    assert.equal(link.download, undefined);
    assert.equal(link["aria-disabled"], "true");
  }
  await loadResult(q(), revision);
  assert.equal(png.download, "martian-dust-array.png");
  assert.equal(jsonLink.download, "martian-dust-array-analysis.json");
  assert.equal(jsonLink.href, "/api/analysis.json?preset=martian-dust-array");
  assert.equal(png["aria-disabled"], undefined);
}
check().catch(error => { console.error(error); process.exitCode = 1; });
"""
    _run_studio(checks)


def test_mars_export_matches_cli_and_normalized_links(capsys):
    preset = "martian-dust-array"
    assert main(["analyze", "--preset", preset, "--dust", ".51", "--curves"]) == 0
    exported = json.loads(capsys.readouterr().out)
    assert _analysis(f"preset={preset}&dust=0.51") == exported
    assert _analysis(f"preset={preset}&env=0.5") == _analysis(f"preset={preset}&dust=1.5")


@pytest.mark.parametrize("query", ["dust=1", "preset=martian-dust-array&dust=.5&env=.5", "preset=martian-dust-array&dust=3.1"])
def test_invalid_dust_is_never_silently_reinterpreted(query):
    with pytest.raises(ValueError, match="dust"):
        _analysis(query)


def test_zero_reflection_restores_the_original_cell():
    assert _analysis("env=0") == _analysis("")
    assert _analysis("env=.3")["rear_gain"] == pytest.approx(.21)
    assert _analysis("preset=bifacial-utility&env=0")["bifaciality"] == .7


def test_report_survives_interrupted_write(tmp_path, monkeypatch):
    out = tmp_path / "analysis.json"
    out.write_bytes(b"previous")

    def interrupt(path, text, **kw):
        path.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", interrupt)
    with pytest.raises(SystemExit) as exc:
        main(["analyze", "-o", str(out)])
    assert exc.value.code == 2 and out.read_bytes() == b"previous"
    assert list(tmp_path.iterdir()) == [out]


def test_chart_cannot_overwrite_report_by_mistake(tmp_path):
    report = tmp_path / "prior.json"
    report.write_bytes(b"previous")
    link = tmp_path / "chart.png"
    try:
        link.symlink_to(report)
    except OSError:
        pytest.skip("Symbolic links unavailable")
    for target in (report, link):
        with pytest.raises(SystemExit) as exc:
            main(["render", "-o", str(target)])
        assert exc.value.code == 2 and report.read_bytes() == b"previous"


def test_wide_thumbnail_keeps_both_panels(tmp_path):
    out = tmp_path / "thumb.PNG"
    assert main(["render", "--width", "640", "--height", "150", "-o", str(out)]) == 0
    with Image.open(out) as chart:
        assert chart.size == (640, 150)
        assert chart.getpixel((0, 0)) == chart.getpixel((0, 149))
        assert chart.getpixel((320, 0)) != chart.getpixel((0, 0))
        assert chart.getpixel((320, 149)) != chart.getpixel((0, 149))


def test_report_will_not_break_a_hard_link(tmp_path):
    report = tmp_path / "shared.json"
    alias = tmp_path / "other.json"
    report.write_bytes(b"keep")
    try:
        alias.hardlink_to(report)
    except OSError:
        pytest.skip("Hard links unavailable")
    with pytest.raises(SystemExit) as exc:
        main(["analyze", "-o", str(report)])
    assert exc.value.code == 2
    assert report.samefile(alias) and alias.read_bytes() == b"keep"


def test_report_keeps_an_intervening_edit(tmp_path):
    from photovolt._output import staged_output

    path = tmp_path / "chart.png"
    path.write_bytes(b"old")
    with (
        pytest.raises(OSError, match="changed during export"),
        staged_output(path, ".png") as staged,
    ):
        staged.write_bytes(b"render")
        path.write_bytes(b"newer content")
    assert path.read_bytes() == b"newer content"
    assert list(tmp_path.iterdir()) == [path]
