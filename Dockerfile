FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

# build-essential: some deps (notably shap) ship C extensions that need
# compiling from source when no prebuilt wheel matches the target platform/
# architecture — python:3.11-slim has no compiler by default, so `pip
# install` can fail outright without this. Installed, used, and purged
# within this SINGLE RUN layer — splitting install/purge across separate
# RUN commands would not actually shrink the image, since Docker layers are
# cumulative and an earlier layer's data persists regardless of what a
# later layer deletes.
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && pip install --no-cache-dir -r requirements.txt \
    && apt-get purge -y --auto-remove build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY . .

# Default: run the full pipeline (centralized -> federated -> realtime demo).
# Override at `docker run` time, e.g.:
#   docker run <image> python main.py --mode federated
CMD ["python", "main.py", "--mode", "all"]
