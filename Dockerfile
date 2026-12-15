FROM banana-ripeness:latest

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Replace base app files with AmroodCheck (CPU-only PyTorch 2.2.2+cpu already installed)
RUN rm -rf /app/*

COPY app.py predict.py server.py README.md requirements.txt ./
COPY src ./src
COPY data ./data
COPY outputs ./outputs

EXPOSE 8501

CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0", "--server.port", "8501", "--server.headless", "true"]
