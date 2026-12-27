#!/usr/bin/env bash
# HF Spaces (Docker SDK) injects "Repository secrets" as plain OS environment
# variables — it does NOT write a .streamlit/secrets.toml the way the native
# streamlit SDK does. Without this step, st.secrets.get(...) silently returns
# "" for every secret in production, even when configured in the Space
# settings, and every secret-gated feature (contact form, reCAPTCHA) degrades
# to its "unconfigured" state with no visible error.
set -euo pipefail

mkdir -p .streamlit
: > .streamlit/secrets.toml

for key in resend_api_key contact_to recaptcha_site_key recaptcha_secret_key; do
    val="${!key:-}"
    if [ -n "$val" ]; then
        esc=$(printf '%s' "$val" | sed 's/\\/\\\\/g; s/"/\\"/g')
        echo "${key} = \"${esc}\"" >> .streamlit/secrets.toml
    fi
done

# The nvidia-*-cu12 pip packages (nvidia-cublas-cu12, nvidia-cudnn-cu12,
# etc.) that back onnxruntime-gpu's CUDA execution provider do NOT
# self-register their lib/ directories anywhere the dynamic linker looks —
# their __init__.py files are empty stubs (confirmed by inspecting the
# actual wheel contents). onnxruntime's own pip package can preload some of
# these at import time via a build-time-generated capi/_ld_preload.py, but
# only for the packages its own [cuda]/[cudnn] extras declare -
# nvidia-cublas-cu12 isn't one of them (confirmed via its METADATA), so
# nothing ever preloads libcublasLt.so.12 without this. Building
# LD_LIBRARY_PATH explicitly from whatever nvidia-*/lib directories are
# actually installed makes this independent of that internal, undocumented
# mechanism entirely.
NVIDIA_LIB_DIRS="$(python -c "
import glob, os, site
bases = list(site.getsitepackages())
try:
    bases.append(site.getusersitepackages())
except AttributeError:
    pass
dirs = []
for base in bases:
    dirs.extend(glob.glob(os.path.join(base, 'nvidia', '*', 'lib')))
print(':'.join(dirs))
")"
if [ -n "$NVIDIA_LIB_DIRS" ]; then
    export LD_LIBRARY_PATH="${NVIDIA_LIB_DIRS}:${LD_LIBRARY_PATH:-}"
fi

# Which site to serve: website/ (Flask) when the Space variable STRIDEO_SITE is
# "website", otherwise the Streamlit app. Switching, and going back, therefore
# need no new build, only that variable and a restart.
if [ "${STRIDEO_SITE:-}" = "website" ]; then
    # One process with threads, because visits live in its memory. No access
    # log, so no visitor's IP address is written anywhere. Hugging Face's proxy
    # reuses idle connections. With gunicorn's default of 2 seconds it sometimes
    # picked one that was just closing, and visitors got its "500" page, so
    # they stay open longer than proxies usually keep them.
    exec gunicorn website.wsgi:app --bind "0.0.0.0:${PORT:-7860}" \
        --workers 1 --threads 32 --timeout 120 --keep-alive 620 \
        --worker-tmp-dir /dev/shm
fi

# Microsoft Clarity analytics: only when the Space variable is set. Written into
# Streamlit's own index.html, since a snippet anywhere else lands in an
# iframe Clarity cannot record. A failure logs and the app still starts.
if [ -n "${CLARITY_PROJECT_ID:-}" ]; then
    python app/utils/clarity.py "$CLARITY_PROJECT_ID" || echo "clarity: injection failed, app starts without it"
fi

exec streamlit run app/app.py --server.port=7860 --server.address=0.0.0.0
