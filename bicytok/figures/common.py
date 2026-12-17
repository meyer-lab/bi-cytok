"""
Figure build entry point, cache and layout helpers.

Each figure is a module in this package exposing `makeFigure()`: manuscript
figures are `figure<N>.py` and `figureS_<name>.py`, and analyses outside the
manuscript live under `exploratory/`. Panels are axes named in a mosaic layout
(`panel_figure`), drawn by functions, and lettered in reading order by
`label_panels`.

`fbuild 2` saves figure2.py's figure to output/figure2.<ext> and records its
panel letters in output/_panels.yml, read by the manuscript's `panel`/`fig`
shortcodes. `fbuild scan_synergy` finds and builds the exploratory module
exploratory/scanning_analyses/scan_synergy.py, whose `makeFigure()` may return
a dict of named figures, saved as
output/exploratory/scanning_analyses/scan_synergy/<name>.<ext>. Slow
computations are cached (`cache`) per build in output/cache/<build>/. With
--tmp, all of this goes to output/tmp/ instead, leaving output/ untouched.
Caches do not see changes to code a cached function calls, but reading an
entry warns if a bicytok module loaded when it was computed has since changed.
`fprune <figure or function>` then deletes the stale entries and figure files
(`fprune` alone, all; --cache or --figure, only those).
"""

import argparse
import functools
import hashlib
import importlib
import inspect
import pickle
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from string import ascii_lowercase

import joblib
import matplotlib
import yaml
from matplotlib import pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.text import Text

from . import style

matplotlib.use("AGG")

FIGURES_DIR = Path(__file__).parent
REPO_DIR = FIGURES_DIR.parents[1]
OUTPUT_DIR = REPO_DIR / "output"
TMP_SUBDIR = "tmp"
OUTPUT_ROOTS = (OUTPUT_DIR, OUTPUT_DIR / TMP_SUBDIR)
CACHE_ROOTS = tuple(r / "cache" for r in OUTPUT_ROOTS)
EXPLORATORY_DIR = "exploratory"
FORMATS = ("png", "svg", "pdf")
UNLETTERED_PREFIX = "_"  # mosaic names starting with this get no letter (legends)
PROVENANCE_PACKAGES = ["numpy", "pandas", "scipy", "jax", "jaxopt", "pot", "matplotlib"]

# The build in progress: its name, where it writes, and the cache entries it used
_BUILD = {"name": "", "output": OUTPUT_DIR, "used": set()}


def main():
    """Build a figure: `fbuild 2`, `fbuild S_scan_outliers --svg`,
    `fbuild scan_synergy --tmp`."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "figure", help="figure ID (2 builds figure2.py) or exploratory module name"
    )
    parser.add_argument(
        "--tmp", action="store_true", help="build into output/tmp/ with its own cache"
    )
    fmt = parser.add_mutually_exclusive_group()
    for ext in FORMATS:
        fmt.add_argument(f"--{ext}", dest="ext", action="store_const", const=ext)
    args = parser.parse_args()
    ext = args.ext or FORMATS[0]

    start = time.time()
    name = figure_module(args.figure) or parser.error(f"no figure {args.figure!r}")
    manuscript = "/" not in name
    output = OUTPUT_DIR / TMP_SUBDIR if args.tmp else OUTPUT_DIR
    _BUILD.update(name=name, output=output)
    style.apply_style()
    module = importlib.import_module(f"{__package__}.{name.replace('/', '.')}")
    figs = module.makeFigure()
    if isinstance(figs, Figure):
        path = output / f"{name}.{ext}"
        path.parent.mkdir(parents=True, exist_ok=True)
        figs.savefig(path)
    else:  # named figures, replacing the last build's
        path = output / name
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True)
        for fig_name, fig in figs.items():
            fig.savefig(path / f"{fig_name}.{ext}")
    if manuscript:
        record_panel_letters(output / "_panels.yml", name.removeprefix("figure"), figs)
    prune_cache()
    print(f"Saved {path} in {time.time() - start:.1f} s")


def prune():
    """Delete built figure files and cached results, main and tmp, so they are
    rebuilt: `fprune` all of them, `fprune 2` or `fprune scan_synergy` a
    figure's (with identical cache entries other builds hold, which would
    otherwise be copied back), `fprune bootstrap_metrics` a cached function's
    entries in every build."""
    parser = argparse.ArgumentParser(description=prune.__doc__)
    parser.add_argument(
        "target", nargs="?", help="figure ID, exploratory module or function name"
    )
    only = parser.add_mutually_exclusive_group()
    only.add_argument("--cache", action="store_true", help="only cached results")
    only.add_argument("--figure", action="store_true", help="only figure files")
    args = parser.parse_args()
    name = args.target and figure_module(args.target)
    doomed = []
    if not args.figure:
        doomed += _cache_folders(args.target, name)
    if not args.cache and (name or not args.target):
        doomed += _figure_files(name)
    if args.target and not name and not doomed:
        parser.error(f"nothing matches {args.target!r}")
    for path in doomed:
        if path.exists():
            shutil.rmtree(path) if path.is_dir() else path.unlink()
            print(f"Deleted {path.relative_to(REPO_DIR)}")


def _cache_folders(target: str | None, name: str | None) -> list[Path]:
    """Cache folders of all builds, of figure module `name`, or of cached
    function `target`."""
    if target is None:
        return list(CACHE_ROOTS)
    if name:
        entries = {
            e.relative_to(r / name) for r in CACHE_ROOTS for e in (r / name).glob("*/*")
        }
        shared = [d for r in CACHE_ROOTS for e in entries for d in r.glob(f"**/{e}")]
        return [r / name for r in CACHE_ROOTS] + shared
    return [
        d
        for r in CACHE_ROOTS
        for d in r.glob(f"**/{target}")
        if any(d.glob("*/result.pkl"))
    ]


def _figure_files(name: str | None) -> list[Path]:
    """Built figure files of all figures, or of figure module `name`."""
    if name is None:
        return [
            path
            for r in OUTPUT_ROOTS
            for ext in FORMATS
            for path in r.glob(f"figure*.{ext}")
        ] + [r / EXPLORATORY_DIR for r in OUTPUT_ROOTS]
    suffixes = ("", *(f".{ext}" for ext in FORMATS))  # "": a dict build's folder
    return [r / f"{name}{s}" for r in OUTPUT_ROOTS for s in suffixes]


def figure_module(figure: str) -> str | None:
    """Module path in this package of a figure ID (`2` is figure2) or
    exploratory module name, if there is one."""
    figure = figure.removesuffix(".py")
    if (FIGURES_DIR / f"figure{figure}.py").exists():
        return f"figure{figure}"
    matches = list((FIGURES_DIR / EXPLORATORY_DIR).rglob(f"{figure}.py"))
    if len(matches) > 1:
        raise SystemExit(f"{len(matches)} exploratory modules are named {figure!r}")
    return (
        matches[0].relative_to(FIGURES_DIR).with_suffix("").as_posix()
        if matches
        else None
    )


def cache(func):
    """Cache `func`'s result in the build's cache folder, one entry per call
    (function, code and arguments, defaults included), recomputed when any of
    them change. An entry another build already computed (or, with --tmp, the
    main output's) is copied rather than recomputed. A provenance record is
    saved beside each new entry. Pass module constants as default arguments,
    so that changing one is seen. Reading an entry warns of changes since to
    the other bicytok code then loaded (`_upstream_sources`)."""

    source = inspect.getsource(func)  # as imported, even if edited mid-build

    @functools.wraps(func)
    def cached(*args, **kwargs):
        bound = inspect.signature(func).bind(*args, **kwargs)
        bound.apply_defaults()
        key = joblib.hash((source, bound.arguments))
        entry = Path(func.__name__) / key
        folder = _build_cache() / entry
        _BUILD["used"].add(folder)
        if not folder.exists():
            roots = {_BUILD["output"] / "cache", OUTPUT_DIR / "cache"}
            found = [e for r in roots for e in r.glob(f"**/{entry}") if e.is_dir()]
            if found:
                shutil.copytree(found[0], folder)
        if folder.exists():
            _warn_if_upstream_changed(func.__name__, folder)
            return pickle.loads((folder / "result.pkl").read_bytes())
        start = time.time()
        result = func(*args, **kwargs)
        folder.mkdir(parents=True)
        (folder / "result.pkl").write_bytes(pickle.dumps(result))
        provenance = _provenance(func, bound.arguments, time.time() - start)
        (folder / "provenance.yaml").write_text(
            yaml.safe_dump(provenance, sort_keys=False)
        )
        return result

    return cached


def prune_cache() -> None:
    """Delete the build's cache entries that it did not use."""
    for entry in _build_cache().glob("*/*"):
        if entry not in _BUILD["used"]:
            shutil.rmtree(entry)
    for func_dir in _build_cache().glob("*"):
        if not any(func_dir.iterdir()):
            func_dir.rmdir()


def _build_cache() -> Path:
    return _BUILD["output"] / "cache" / _BUILD["name"]


def _warn_if_upstream_changed(func_name: str, folder: Path) -> None:
    provenance = yaml.safe_load((folder / "provenance.yaml").read_text())
    recorded = provenance.get("upstream_sources", {})
    changed = [f for f, h in recorded.items() if _file_hash(REPO_DIR / f) != h]
    if changed:
        print(
            f"Warning: {', '.join(changed)} changed since {func_name}'s cached "
            f"result was computed; `fprune {func_name}` recomputes it if affected"
        )


def _upstream_sources(func) -> dict[str, str | None]:
    """Source hash of each loaded bicytok module other than `func`'s own (its
    code is in the cache key) and the build machinery: code `func` may use."""
    package = __name__.split(".")[0]
    ignored = {func.__module__, __name__, style.__name__}
    files = {
        Path(m.__file__)
        for n, m in list(sys.modules.items())
        if n.split(".")[0] == package
        and n not in ignored
        and getattr(m, "__file__", None)
    }
    return {str(f.relative_to(REPO_DIR)): _file_hash(f) for f in sorted(files)}


def _file_hash(path: Path) -> str | None:
    return hashlib.sha1(path.read_bytes()).hexdigest() if path.exists() else None


def _provenance(func, arguments: dict, duration: float) -> dict:
    """What a cache entry was computed from: arguments, code version (the
    commit and any uncommitted changes), package versions, and when."""

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=REPO_DIR, capture_output=True, text=True
        ).stdout.rstrip()

    return {
        "function": f"{func.__module__}.{func.__name__}",
        "arguments": {
            k: v if isinstance(v, str | int | float | bool) else repr(v)
            for k, v in arguments.items()
        },
        "computed": datetime.now().isoformat(timespec="seconds"),
        "duration_s": round(duration, 1),
        "commit": git("rev-parse", "HEAD"),
        "uncommitted_changes": git("status", "--porcelain").splitlines(),
        "upstream_sources": _upstream_sources(func),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in PROVENANCE_PACKAGES},
    }


def panel_figure(
    layout: list[list[str]],
    height: float,
    width: float = style.FIGURE_WIDTH_DOUBLE,
    **kwargs,
) -> tuple[Figure, dict[str, Axes]]:
    """A figure at print size with one axes per panel named in `layout` (a
    `subplot_mosaic` grid; "." leaves a cell empty)."""
    return plt.subplot_mosaic(
        layout, figsize=(width, height), layout="constrained", **kwargs
    )


def label_panels(fig: Figure, axd: dict[str, Axes]) -> None:
    """Letter each panel a, b, c, ... in reading order, aligned with the left
    edge of its labels. Call after drawing, as it measures the drawn panels."""
    fig.draw_without_rendering()
    panels = {n: ax for n, ax in axd.items() if not n.startswith(UNLETTERED_PREFIX)}
    reading = sorted(
        panels.items(),
        key=lambda item: (
            -round(item[1].get_position().y1, 2),
            item[1].get_position().x0,
        ),
    )
    for letter, (name, ax) in zip(ascii_lowercase, reading, strict=False):
        tight, box = ax.get_tightbbox(), ax.bbox
        ax.set_title(
            letter,
            loc="left",
            x=(tight.x0 - box.x0) / box.width,
            fontsize=style.FONT_SIZE_PANEL_LABEL,
            fontweight="bold",
            gid=name,
        )


def record_panel_letters(path: Path, figure: str, fig: Figure) -> None:
    """Store `fig`'s panel letters under `fig<figure>` in `path`."""
    letters = {t.get_gid(): t.get_text() for t in fig.findobj(Text) if t.get_gid()}
    panels = (yaml.safe_load(path.read_text()) if path.exists() else None) or {}
    panels[f"fig{figure}"] = letters
    path.write_text(yaml.safe_dump(panels, sort_keys=False))
