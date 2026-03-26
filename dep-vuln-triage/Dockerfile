FROM python:3.11-slim

# HF Spaces runs as non-root user 1000
RUN useradd -m -u 1000 appuser

WORKDIR /app

# Install dependencies first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Ensure server package is importable
RUN touch server/__init__.py

USER appuser

EXPOSE 8000

ENV HOST=0.0.0.0
ENV PORT=8000
ENV WORKERS=1

CMD ["python", "-m", "uvicorn", "server.app:app", \
     "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
