FROM python:3.11-slim

WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir scikit-learn==1.6.1

COPY models/ models/
COPY src/ src/

ENV PYTHONPATH=/app/src
ENV MODELS_DIR=/app/models

CMD ["uvicorn", "ml_worker:app", "--host", "0.0.0.0", "--port", "8000"]
