"""Test the actual script after the Python HTML string is evaluated."""

import re
import shutil
import subprocess

import pytest

from photovolt.studio import parse_params, studio_html


def test_javascript_keeps_line_break_escapes():
    page = studio_html()
    script = page.split("<script>", 1)[1].split("</script>", 1)[0]
    assert r"\n" in script
    assert "__OPTIONS__" not in page
    assert 'role="status"' in page
    assert len(re.findall('id="stats"', page)) == 1


def test_served_script_parses_in_javascript():
    node = shutil.which("node")
    if not node:
        pytest.skip("Node.js is required for the JavaScript syntax check")
    script = studio_html().split("<script>", 1)[1].split("</script>", 1)[0]
    subprocess.run([node, "--check", "-"], input=script.encode(), check=True)


@pytest.mark.parametrize("value", ["nan", "inf", "-inf"])
def test_nonfinite_slider_is_rejected_before_render(value):
    with pytest.raises(ValueError, match="finite"):
        parse_params({"temp": [value]})
