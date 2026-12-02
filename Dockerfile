# LONO test image.  The core library only needs NumPy, so the default build
# installs the package plus the test tooling and runs the full suite.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Copy the manifest first so the dependency layer is cached between builds.
COPY pyproject.toml README.md ./
COPY requirements-dev.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements-dev.txt

COPY . .

# Install the project itself (dependencies are already in the cached layer).
RUN python -m pip install --no-deps -e .

# Run as an unprivileged user; tests never need to write outside /app.
RUN useradd --create-home --uid 1000 lono \
    && chown -R lono:lono /app
USER lono

ENTRYPOINT ["python", "-m"]
CMD ["pytest", "-q"]
