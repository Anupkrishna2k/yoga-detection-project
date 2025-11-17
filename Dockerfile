# -----------------------------
# Base image
# -----------------------------
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Prevent Python from writing .pyc files
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# -----------------------------
# Install system dependencies
# -----------------------------
RUN apt-get update && apt-get install -y \
    ffmpeg \
    libsm6 \
    libxext6 \
    && rm -rf /var/lib/apt/lists/*

# -----------------------------
# Install Python dependencies
# -----------------------------
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# -----------------------------
# Copy application files
# -----------------------------
COPY . .

# -----------------------------
# Expose port
# -----------------------------
EXPOSE 5000

# -----------------------------
# Start server using gunicorn
# -----------------------------
CMD ["gunicorn", "-w", "4", "-k", "gthread", "-t", "0", "-b", "0.0.0.0:5000", "main:app"]

