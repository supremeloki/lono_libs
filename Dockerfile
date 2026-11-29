# The suite runs with the pinned dependencies, nothing else installed.
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt ./
RUN python -m pip install --no-cache-dir -r requirements.txt pytest

COPY . .
CMD ["python", "-m", "pytest", "-q"]
