FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements file
COPY requirements.txt .

# Upgrade pip first
RUN pip install --upgrade pip

# Install Python dependencies with compatible versions
# Note: scikit-learn 1.1.2 has compilation issues with Python 3.11
# Installing a more recent compatible version
RUN pip install --no-cache-dir numpy==1.26.4 pandas==2.2.0 plotly==5.18.0 scikit-learn==1.3.2

# Install streamlit (not in requirements.txt but needed by the app)
RUN pip install --no-cache-dir streamlit

# Copy all application files
COPY . .

# Default to bash shell for development
CMD ["/bin/bash"]