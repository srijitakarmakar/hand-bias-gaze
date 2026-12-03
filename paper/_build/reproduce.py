"""Re-run an unmodified figure script against a notes item's data/ folder.

Usage (from the item folder): python ../../_build/reproduce.py . code/<script>.py [args]

The scripts chdir to the repository root and read project-relative paths (plus a few absolute paths under /home/...). This launcher
maps the repository root to <item>/data and absolute paths to <item>/data/_external/<path>; outputs are written under <item>/output/.
If a mapped file is missing (e.g. a large archive listed in data/LARGE_INPUTS_NOT_COPIED.txt), the original project path is
used instead and a note is printed.
"""
import builtins, io, os, sys, runpy

ITEM = os.path.abspath(sys.argv[1]); SCRIPT = os.path.abspath(sys.argv[2]); ARGS = sys.argv[3:]
# repository root = repository root (the data release unpacks here); override with HANDBIAS_ROOT
PROJECT = os.path.abspath(os.environ.get('HANDBIAS_ROOT', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..')))
DATA, EXT, OUT = f'{ITEM}/data', f'{ITEM}/data/_external', f'{ITEM}/output'
fallbacks = set()
_real_exists = os.path.exists


def _map_read(p):
    if not isinstance(p, (str, os.PathLike)): return p
    a = os.path.abspath(os.fspath(p))
    if a.startswith(DATA + '/'):                      # relative path resolved inside data/ (cwd = data/)
        if _real_exists(a): return a
        a = f'{PROJECT}/{os.path.relpath(a, DATA)}'   # not copied -> project file
    elif a.startswith(ITEM):
        return a
    else:
        m = f'{DATA}/{os.path.relpath(a, PROJECT)}' if a.startswith(PROJECT + '/') else f'{EXT}{a}'
        if _real_exists(m): return m
    # fall back to the original file; only report data inputs (not Python/library files opened by imports)
    if a.startswith((PROJECT + '/', os.path.join(PROJECT, 'data') + '/')) and not a.startswith(PROJECT + '/notes/') and _real_exists(a) and a not in fallbacks:
        fallbacks.add(a); print(f'[reproduce] not in data/, using project file: {a}', file=sys.stderr)
    return a


def _map_write(p):
    a = os.path.abspath(os.fspath(p))
    if a.startswith(OUT): return a
    rel = os.path.relpath(a, DATA) if a.startswith(DATA) else (os.path.relpath(a, PROJECT) if a.startswith(PROJECT) else a.lstrip('/'))
    n = f'{OUT}/{os.path.basename(rel)}'; os.makedirs(OUT, exist_ok=True); return n


_open = builtins.open
def m_open(file, mode='r', *a, **k):
    if isinstance(file, (str, bytes, os.PathLike)) and not isinstance(file, bytes):
        file = _map_write(file) if any(c in mode for c in 'wax+') else _map_read(file)
    return _open(file, mode, *a, **k)
builtins.open = m_open; io.open = m_open

_chdir = os.chdir
os.chdir = lambda p: _chdir(DATA if os.path.abspath(p) == PROJECT else p)
os.path.exists = lambda p: _real_exists(_map_read(p)) if isinstance(p, (str, os.PathLike)) else _real_exists(p)
_makedirs = os.makedirs
os.makedirs = lambda p, *a, **k: None if not os.path.abspath(p).startswith(OUT) else _makedirs(p, *a, **k)

import numpy as np, pandas as pd
_load = np.load; np.load = lambda f, *a, **k: _load(_map_read(f), *a, **k)
_rc = pd.read_csv; pd.read_csv = lambda f, *a, **k: _rc(_map_read(f), *a, **k)
_tc = pd.DataFrame.to_csv
pd.DataFrame.to_csv = lambda self, f=None, *a, **k: _tc(self, _map_write(f) if isinstance(f, (str, os.PathLike)) else f, *a, **k)
try:
    import cv2
    _ir = cv2.imread; cv2.imread = lambda p, *a, **k: _ir(_map_read(p), *a, **k)
except ImportError:
    pass
import matplotlib; matplotlib.use('Agg'); import matplotlib.figure
_sf = matplotlib.figure.Figure.savefig
matplotlib.figure.Figure.savefig = lambda self, f, *a, **k: _sf(self, _map_write(f) if isinstance(f, (str, os.PathLike)) else f, *a, **k)


class _SysPath(list):   # map sys.path entries the script adds (code imported from outside the project)
    def insert(self, i, p): super().insert(i, _map_read(p) if isinstance(p, str) else p)
sys.path = _SysPath(sys.path)

sys.argv = [SCRIPT] + ARGS
_chdir(DATA)
runpy.run_path(SCRIPT, run_name='__main__')
print(f'[reproduce] outputs in {OUT}' + (f'; {len(fallbacks)} input(s) read from the project' if fallbacks else '; all inputs from data/'))
