# Base Python Image (Slim to reduce cold start times on Cloud Run)
FROM python:3.13-slim

# Set environment variables for PyTorch threading limits in the container
ENV OMP_NUM_THREADS=4
ENV MKL_NUM_THREADS=4
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Install system dependencies required by PyTorch and compiling
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
# Using --extra-index-url to fetch CPU-only torch builds to save massive container space
RUN pip install --no-cache-dir torch --extra-index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Copy the entire EriduTuner ecosystem
COPY . .

# Expose port 8080 as expected by Google Cloud Run
EXPOSE 8080

# Start the FastAPI MCP Server and Web Dashboard
CMD ["uvicorn", "eridutuner.api.server:app", "--host", "0.0.0.0", "--port", "8080"]
