FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HOST=0.0.0.0 \
    PORT=7860

WORKDIR /app

# Install CPU-only PyTorch first to keep the image smaller and faster to build.
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Hugging Face Spaces runs containers as uid 1000.
RUN useradd -m -u 1000 user

COPY --chown=user:user src ./src
COPY --chown=user:user cli.py web_server.py ./
COPY --chown=user:user web ./web
COPY --chown=user:user checkpoints ./checkpoints

USER user

EXPOSE 7860

CMD ["sh", "-c", "python web_server.py --host 0.0.0.0 --port ${PORT:-7860} --device cpu"]
