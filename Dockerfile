
FROM python:3.11-slim

WORKDIR /app

# Install system dependency required by XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY docker-requirements.txt .

RUN pip install --no-cache-dir -r docker-requirements.txt

# Copy application and trained model
COPY app/ ./app/
COPY models/ ./models/

# Expose API port
EXPOSE 8000

# Start FastAPI application
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
