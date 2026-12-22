"""Build the technical paper (PDF). Every result is read from the results folder.

Needs Chrome or Edge to print the page; set the BROWSER variable to override.
"""
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from latex2mathml.converter import convert

from autopilot import design_lqr
from monte_carlo import RESULTS, bootstrap, column, load, wilson
from pilots import DT

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "report" / "gnc_technical_paper.pdf"
BROWSERS = [os.environ.get("BROWSER", ""),
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]


def rate(rows, label):
    ok = column(rows, label, "success")
    low, high = wilson(ok.sum(), len(ok))
    return f"{ok.sum()}/{len(ok)}", f"{100 * ok.mean():.1f}", f"{100 * low:.1f}–{100 * high:.1f}"


def loop_margins():
    K, A, B = design_lqr(DT)
    w = np.linspace(1e-3, np.pi, 100_000)
    z = np.exp(1j * w)
    L = K[0] * DT**2 / 2 * (z + 1) / (z - 1)**2 + K[1] * DT / (z - 1)
    i = np.flatnonzero((abs(L[:-1]) > 1) & (abs(L[1:]) <= 1))[0]
    poles = np.sort(np.linalg.eigvals(A - B @ K[None]).real)
    return {"K1": f"{K[0]:.3f}", "K2": f"{K[1]:.3f}", "pole1": f"{poles[0]:.3f}",
            "pole2": f"{poles[1]:.3f}", "tau1": f"{-DT / np.log(poles[0]):.2f}",
            "tau2": f"{-DT / np.log(poles[1]):.2f}", "wc": f"{w[i] / DT:.1f}",
            "PM": f"{180 + np.degrees(np.angle(L[i])):.0f}",
            "GM": f"{-20 * np.log10(abs(L[-1])):.0f}"}


def collect():
    v = loop_margins()
    for tag, name in (("n", "phase5_nominal"), ("s", "phase5_stress")):
        rows = load(name)
        for p in ("rigid", "adaptive", "oracle"):
            v[f"{tag}_{p}_n"], v[f"{tag}_{p}_p"], v[f"{tag}_{p}_ci"] = rate(rows, p)
            v[f"{tag}_{p}_vh"] = f"{np.abs(column(rows, p, 'vh')).max():.2f}"
        a, b, c = (column(rows, p, "success") for p in ("rigid", "adaptive", "oracle"))
        extra = (column(rows, "oracle", "fuel") - column(rows, "adaptive", "fuel"))[b & c]
        low, high = bootstrap(extra)
        v[f"{tag}_extra"] = f"{np.median(extra):.1f}"
        v[f"{tag}_extra_ci"] = f"{low:.1f}–{high:.1f}"
        v[f"{tag}_p5"], v[f"{tag}_p95"] = (f"{q:.1f}".replace("-", "−")
                                           for q in np.percentile(extra, [5, 95]))
        v[f"{tag}_ratio"] = f"{b.sum() / c.sum():.3f}"
        v[f"{tag}_discord"] = str(int(np.sum(b != c)))
        v[f"{tag}_nees"] = f"{np.median(column(rows, 'adaptive', 'nees')):.2f}"
        v[f"{tag}_inside"] = f"{100 * np.mean(column(rows, 'adaptive', 'nees_inside')):.1f}"
        v[f"{tag}_gerr"] = f"{np.abs(column(rows, 'adaptive', 'g_error')).max():.4f}"
        v[f"{tag}_vxmax"] = f"{np.abs(column(rows, 'adaptive', 'vx')).max():.2f}"
        v[f"{tag}_minfuel"] = f"{column(rows, 'adaptive', 'fuel').min():.0f}"
        warned = column(rows, "adaptive", "warned")
        fuel = column(rows, "adaptive", "fuel")
        g = np.array([r["planet"]["g"] for r in rows])
        v[f"{tag}_fail"], v[f"{tag}_warn"] = str(np.sum(~b)), str(np.sum(warned & ~b))
        v[f"{tag}_false"], v[f"{tag}_empty"] = str(np.sum(warned & b)), str(np.sum(~b & (fuel <= 1)))
        v[f"{tag}_gfail"] = f"{g[~b].min():.1f}" if (~b).any() else "n/a"
        v[f"{tag}_rigid_gmin"] = f"{g[~a].min():.1f}"
        v[f"{tag}_rigid_fuel"] = f"{np.median((column(rows, 'oracle', 'fuel') - column(rows, 'rigid', 'fuel'))[a]):.0f}"
    for tag in ("bias", "wind", "both"):
        rows = load(f"phase6_{tag}")
        for p, q in (("basic filter", "b"), ("extended filter", "e"), ("oracle", "o")):
            _, v[f"{tag}_{q}"], v[f"{tag}_{q}_ci"] = rate(rows, p)
        for p, q in (("basic filter", "b"), ("extended filter", "e")):
            med = np.median(column(rows, p, "nees"))
            v[f"{tag}_{q}_nees"] = f"{med:.1f}" if med < 1e4 else "{} × 10<sup>{}</sup>".format(*f"{med:.1e}".replace("e+0", "e").split("e"))
            v[f"{tag}_{q}_inside"] = f"{100 * np.mean(column(rows, p, 'nees_inside')):.1f}"
        e, o = column(rows, "extended filter", "success"), column(rows, "oracle", "success")
        v[f"{tag}_only_o"], v[f"{tag}_only_e"] = str(np.sum(o & ~e)), str(np.sum(e & ~o))
        v[f"{tag}_ofail"] = str(np.sum(~o))
        # Lateral wind force at touchdown against the tilt-limited force in a hover
        over = 0
        for r in rows:
            if not r["oracle"]["success"]:
                p = r["planet"]
                mass = 6000 + r["oracle"]["fuel"]
                wind = 0.5 * p["rho0"] * 30 * p["wind"]**2
                over += wind > mass * p["g"] * np.tan(np.radians(30))
        v[f"{tag}_over"] = str(over)
    v["ext_discord"] = str(sum(int(v[f"{t}_only_{p}"]) for t in ("bias", "wind", "both")
                               for p in "oe"))
    for tag, name in (("h", "phase7_all"), ("t", "phase7_stress")):
        rows = load(name)
        for p in ("rigid", "adaptive", "oracle"):
            v[f"{tag}_{p}_n"], v[f"{tag}_{p}_p"], v[f"{tag}_{p}_ci"] = rate(rows, p)
        b, c = (column(rows, p, "success") for p in ("adaptive", "oracle"))
        v[f"{tag}_only_a"], v[f"{tag}_only_o"] = str(np.sum(b & ~c)), str(np.sum(c & ~b))
        v[f"{tag}_both"], v[f"{tag}_fail"] = str(np.sum(~b & ~c)), str(np.sum(~b))
        v[f"{tag}_nees"] = f"{np.median(column(rows, 'adaptive', 'nees')):.2f}"
        v[f"{tag}_inside"] = f"{100 * np.mean(column(rows, 'adaptive', 'nees_inside')):.1f}"
        v[f"{tag}_minfuel"] = f"{column(rows, 'adaptive', 'fuel')[b].min():.0f}"
        for key in ("tilt", "slope"):
            v[f"{tag}_{key}"] = f"{np.percentile(column(rows, 'adaptive', key)[b], 95):.1f}"
        extra = (column(rows, "oracle", "fuel") - column(rows, "adaptive", "fuel"))[b & c]
        low, high = bootstrap(extra)
        v[f"{tag}_extra"] = f"{np.median(extra) + 0.0:.0f}".replace("-0", "0")
        v[f"{tag}_extra_ci"] = f"{low:.0f} to {high:.0f}".replace("-", "−")
        w = json.loads((RESULTS / "phase7_warnings.json").read_text())[{"h": "all", "t": "stress"}[tag]]
        v |= {f"{tag}_w_{k}": f"{x:.0f}" for k, x in w.items()}
    for case in ("none", "terrain", "wind", "model", "sensors"):
        rows = load(f"phase7_{case}")
        v[f"c_{case}"], _, v[f"c_{case}_ci"] = rate(rows, "adaptive")
        v[f"c_{case}_o"] = rate(rows, "oracle")[0]
        v[f"c_{case}_nees"] = f"{np.median(column(rows, 'adaptive', 'nees')):.2f}"
        v[f"c_{case}_in"] = f"{100 * np.mean(column(rows, 'adaptive', 'nees_inside')):.1f}"
    c = json.loads((RESULTS / "scale_height_comparison.json").read_text())
    v["inv_med"], v["inv_in"] = f"{c['1/H']['median']:.1f}", f"{100 * c['1/H']['inside']:.1f}"
    v["log_med"], v["log_in"] = f"{c['ln(H)']['median']:.0f}", f"{100 * c['ln(H)']['inside']:.1f}"
    return v


def render(text, values):
    text = re.sub(r"\{\{(\w+)\}\}", lambda m: values[m.group(1)], text)
    count = [0]

    def equation(m):
        count[0] += 1
        return (f'<div class="eq"><span>{convert(m.group(1).strip(), display="block")}</span>'
                f"<b>({count[0]})</b></div>")
    text = re.sub(r"\$\$(.+?)\$\$", equation, text, flags=re.S)
    return re.sub(r"\$(.+?)\$", lambda m: convert(m.group(1)), text, flags=re.S)


def print_pdf(html):
    browser = next((b for b in BROWSERS if b and Path(b).exists()), None)
    if browser is None:
        raise SystemExit("Chrome or Edge not found: set the BROWSER variable.")
    page = ROOT / "report" / "paper.html"
    page.write_text(html, encoding="utf-8")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        subprocess.run([browser, "--headless=new", "--disable-gpu", f"--user-data-dir={profile}",
                        "--no-pdf-header-footer", f"--print-to-pdf={OUTPUT}", page.as_uri()],
                       check=True, capture_output=True, timeout=120)
    page.unlink()


if __name__ == "__main__":
    source = (Path(__file__).parent / "report_template.html").read_text(encoding="utf-8")
    OUTPUT.parent.mkdir(exist_ok=True)
    print_pdf(render(source, collect()))
    print(f"Written {OUTPUT}")
