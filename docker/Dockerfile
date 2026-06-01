# Tibet Router - Smart LLM Router
# Usage: docker run -p 8000:8000 -e OLLAMA_URL=http://host.docker.internal:11434 jtmeent/tibet-router

FROM python:3.12-slim

LABEL maintainer="Humotica <info@humotica.com>"
LABEL description="Tibet Router - Smart LLM routing with TIBET provenance"
LABEL version="0.1.0"

WORKDIR /app

# Install tibet-router with full dependencies
RUN pip install --no-cache-dir tibet-router[full] fastapi uvicorn

# Copy the server
COPY server.py /app/server.py

# Environment defaults
ENV OLLAMA_URL=http://localhost:11434
ENV DEFAULT_MODEL=qwen2.5:7b
ENV AUTO_ROUTE=true
ENV PORT=8000

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]
