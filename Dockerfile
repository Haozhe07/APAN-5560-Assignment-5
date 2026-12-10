FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false HF_HOME=/tmp/hf
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY policy.py train.py ./
RUN python train.py && rm -rf /tmp/hf
ENV HF_HUB_OFFLINE=1
COPY api.py verify.py ./
RUN python verify.py
EXPOSE 8000
CMD ["uvicorn","api:app","--host","0.0.0.0","--port","8000"]
