#!/usr/bin/env bash
# Rebuild the lisa-mbhb-ew Python environment: exact commits of the LISA Analysis Tools stack,
# editable installs, every other package pinned to the versions in the lock list at the bottom.
#
# Usage:   ./env.sh                 # clones into ./src, venv at ./src/venv
#          SRC_DIR=/path ./env.sh   # somewhere else
#          PYTHON=/path/python3.12 ./env.sh
#          MARCH=x86-64-v2 ./env.sh   # portable native code (default: -march=native)
# Then:    source <SRC_DIR>/venv/bin/activate
#
# Needs: git, Python 3.12, a C++ compiler, gfortran, LAPACKE.
#   macOS: Homebrew; the script runs `brew install gcc lapack` if they are missing.
#   Linux: gfortran on PATH (e.g. `module load gcc`); LAPACKE is found, or GPUBackendTools builds it.
# Conda/Anaconda is taken off PATH for the build (its old ld breaks linking on recent macOS).
# Existing clones are reused only if they sit exactly at the pinned commit; otherwise the script stops.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC_DIR="${SRC_DIR:-$ROOT/src}"
VENV="$SRC_DIR/venv"

# repo dir | URL | upstream branch | pinned commit | local branch
REPOS=(
  "GPUBackendTools|https://github.com/lisa-analysis-tools/GPUBackendTools.git|spline|7221c7d46c374e1412d022d1cd258c6d11f576c0|spline"
  "Eryn|https://github.com/lisa-analysis-tools/Eryn.git|main|9d91ecf9bfe164ff6720c8de8be3396334e208d5|main"
  "lisa-analysis-tools|https://github.com/mikekatz04/LISAanalysistools.git|dev|e25ff72f1cc1cb3cdaa4828300070af6c0bcc56b|dev_mbhb"
  "BBHx|https://github.com/Pratyusava/BBHx.git|dev_mbhb|8b6d8f91214500d6fb40fff65476de28f16431c1|dev_mbhb"
)
# BBHx comes from Prat's fork: upstream dev (3673c2c) plus two FD-response fixes in Response.cu: the
# LISA-SSB orbital delay applied once (ecaf8fc) and the arm unit vectors along links 32, 13, 21 (8b6d8f9).
# With both, BBHx matches lisatools pyResponseTDI to 1 - match <= 2e-7 (phase0/v1_delay_check.py).

# ---- build PATH and toolchain ----
PATH="$(echo "$PATH" | tr ':' '\n' | grep -viE 'anaconda|miniconda|miniforge|mambaforge|/conda' | paste -sd: -)"
export PATH

if [ "$(uname)" = "Darwin" ]; then
  command -v brew >/dev/null || { echo "ERROR: Homebrew is needed on macOS" >&2; exit 1; }
  BREW="$(brew --prefix)"
  for f in gcc lapack; do brew list --versions "$f" >/dev/null || brew install "$f"; done
  export CC=/usr/bin/clang CXX=/usr/bin/clang++ FC="$BREW/bin/gfortran"
  export CMAKE_PREFIX_PATH="$BREW/opt/lapack${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
else
  command -v gfortran >/dev/null || { echo "ERROR: gfortran not on PATH (try: module load gcc)" >&2; exit 1; }
  export FC="${FC:-$(command -v gfortran)}"
fi

PYTHON="${PYTHON:-$(command -v python3.12 || true)}"
[ -n "$PYTHON" ] && "$PYTHON" -c 'import sys; assert sys.version_info[:2] == (3, 12)' 2>/dev/null \
  || { echo "ERROR: Python 3.12 not found; set PYTHON=/path/to/python3.12" >&2; exit 1; }

# ---- sources at the pinned commits ----
mkdir -p "$SRC_DIR"
for entry in "${REPOS[@]}"; do
  IFS='|' read -r dir url branch sha local <<< "$entry"
  path="$SRC_DIR/$dir"
  if [ -d "$path/.git" ]; then
    if [ "$(git -C "$path" rev-parse HEAD)" != "$sha" ] || [ -n "$(git -C "$path" status --porcelain --untracked-files=no)" ]; then
      echo "ERROR: $path exists but is not a clean checkout of $sha; move it or check out that commit." >&2
      exit 1
    fi
    echo "==> reusing $dir at ${sha:0:9}"
  else
    echo "==> cloning $dir ($branch) at ${sha:0:9}"
    git clone -q --branch "$branch" "$url" "$path"
    git -C "$path" switch -q -c "$local" "$sha" 2>/dev/null || git -C "$path" checkout -q "$sha"
  fi
done

# ---- venv + pinned third-party packages ----
[ -d "$VENV" ] || "$PYTHON" -m venv "$VENV"
# shellcheck disable=SC1091
source "$VENV/bin/activate"   # Eryn's uv_build backend finds uv-build through PATH
python -m pip install -q pip==26.3
export PIP_CONSTRAINT="$SRC_DIR/lisa-analysis-tools/constraints/sprint.txt"   # nanobind/pybind11 pins
python -m pip install -q -r /dev/stdin <<'LOCK'
annotated-types==0.8.0
astropy==8.0.3
astropy-iers-data==0.2026.11.30.0.36.9
attrs==26.1.0
cattrs==26.2.1
certifi==2026.11.20
charset-normalizer==3.5.3
cloudpickle==3.1.3
cmake==4.4.5
contourpy==1.4.0
corner==2.3.0
cudakima==0.2.3
cycler==0.12.1
Cython==3.3.2
fonttools==4.69.1
h5py==3.16.0
healpy==1.20.1
idna==3.20
Jinja2==3.1.6
joblib==1.6.0
jsonschema==4.26.0
jsonschema-specifications==2025.9.1
kiwisolver==1.5.1
lisaconstants==2.0.2
llvmlite==0.50.0
markdown-it-py==4.3.0
MarkupSafe==3.0.4
matplotlib==3.11.2
mdurl==0.1.2
mojito==0.5.0
mojito-processor==0.6.3
multispline==0.9.1
nanobind==2.12.0
narwhals==2.29.0
ninja==1.13.2
numba==0.68.1
numpy==2.5.5
nvidia-ml-py==13.615.71
packaging==26.4
pandas==3.1.1
pathspec==1.1.1
pillow==13.0.0
platformdirs==4.14.9
pooch==1.9.0
pybind11==3.0.4
pydantic==2.14.4
pydantic_core==2.50.5
pyerfa==2.0.1.5
Pygments==2.21.0
pyparsing==3.3.3
python-dateutil==4.0.0
PyYAML==6.0.4
referencing==0.37.0
requests==2.34.2
rich==15.0.0
rpds-py==2026.9.1
scikit-learn==1.9.1
scikit_build_core==1.1.2
scipy==1.18.1
seaborn==0.13.2
setuptools==84.2.1
setuptools-scm==10.3.4
threadpoolctl==3.8.0
tqdm==4.70.1
typing-inspection==0.4.5
typing_extensions==4.16.0
tzdata==2026.6
urllib3==2.8.0
uv-build==0.8.24
vcs-versioning==2.6.0
wrapt==2.5.2
LOCK

# ---- editable stack, in dependency order (no deps: everything is pinned above) ----
# MARCH: -march for the native code (the packages default to "native"). Set a portable target, e.g.
# MARCH=x86-64-v2, when the build machine is not the run machine (cluster images: lisa.def).
CS=(--config-settings=cmake.define.GBT_LAPACKE_DETECT_WITH=AUTO)
if [ -n "${MARCH:-}" ]; then
  for v in GBT_MARCH LISATOOLS_MARCH BBHX_MARCH; do CS+=("--config-settings=cmake.define.$v=$MARCH"); done
fi
for dir in GPUBackendTools Eryn lisa-analysis-tools BBHx; do
  echo "==> building $dir (editable)"
  python -m pip install -q --no-build-isolation --no-deps -e "$SRC_DIR/$dir" "${CS[@]}"
done

# ---- check ----
python -W ignore - <<'EOF'
import numpy as np, lisatools, bbhx, eryn, gpubackendtools
from bbhx.waveformbuild import BBHWaveformFD
from lisatools.detector import EqualArmlengthOrbits
wf = BBHWaveformFD(amp_phase_kwargs=dict(run_phenomd=True),
                   response_kwargs=dict(TDItag="AET", orbits=EqualArmlengthOrbits()))
h = np.asarray(wf(1e6, 5e5, 0.2, 0.1, 3e26, 0.5, 0.0, 0.7, 1.0, 0.3, 0.4, 1e7,
                  freqs=np.logspace(-4, -1, 4096), modes=[(2, 2)], direct=True,
                  fill=True, squeeze=True, length=1024))
assert h.shape == (3, 4096) and np.isfinite(h).all()
print(f"OK: lisatools {lisatools.__version__}, bbhx {bbhx.__version__}, eryn {eryn.__version__}; "
      f"waveform max|A| = {np.abs(h[0]).max():.3e}")
EOF
echo "Activate with: source $VENV/bin/activate"
