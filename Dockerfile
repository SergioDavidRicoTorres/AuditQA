# ── Stage 1: build ────────────────────────────────────────────────────────────
# Installs all Python dependencies and pre-downloads the embedding model.
# pip, setuptools, and build tools stay in this stage and never reach runtime.
FROM python:3.11-slim AS builder

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --no-cache-dir --upgrade pip

# Dependencies layer — cached unless pyproject.toml changes.
# Installed before copying source so a code-only change skips this step.
COPY pyproject.toml .
RUN pip install --no-cache-dir \
    "anthropic>=0.25" \
    "chromadb>=0.5" \
    "fastapi>=0.111" \
    "pdfplumber>=0.11" \
    "python-dotenv>=1.0" \
    "sentence-transformers>=3.0" \
    "typer>=0.12" \
    "uvicorn[standard]>=0.29"

# Install the auditqa package itself (deps already present, --no-deps is safe).
COPY auditqa/ ./auditqa/
RUN pip install --no-cache-dir --no-deps .

# Pre-download the embedding model so the first API request has no cold-start.
# The cache is written to /opt/models and copied to the runtime image.
ENV SENTENCE_TRANSFORMERS_HOME=/opt/models
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"


# ── Stage 2: runtime ──────────────────────────────────────────────────────────
# Minimal image: venv + model cache + source. No pip, no build tools.
FROM python:3.11-slim AS runtime

# Non-root user — created before any files are written so chown is cheap.
RUN addgroup --system auditqa \
 && adduser --system --ingroup auditqa auditqa

# Bring in the venv and pre-downloaded model from the builder.
COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /opt/models /opt/models

ENV PATH="/opt/venv/bin:$PATH"
ENV SENTENCE_TRANSFORMERS_HOME=/opt/models

WORKDIR /app

# Placeholder for the PDF volume mount (docker-compose.yml mounts ./docs here).
RUN mkdir docs && chown -R auditqa:auditqa /app

USER auditqa

EXPOSE 8000

CMD ["uvicorn", "auditqa.api:app", "--host", "0.0.0.0", "--port", "8000"]
