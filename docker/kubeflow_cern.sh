#!/bin/bash
set -e

# Running as a Kubeflow notebook server (ml.cern.ch sets NB_PREFIX)
if [ -n "$NB_PREFIX" ]; then
  # ml.cern.ch sets JUPYTER_SERVER_ROOT (EOS home), Kubeflow default is /home/jovyan
  exec jupyter lab --ip=0.0.0.0 --port=8888 --no-browser --allow-root \
    --IdentityProvider.token='' --ServerApp.allow_origin='*' \
    --ServerApp.base_url="$NB_PREFIX" --notebook-dir="${JUPYTER_SERVER_ROOT:-/home/jovyan}"
fi

# Anything else: same default as before
exec python
