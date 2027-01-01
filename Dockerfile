# RoomFit in a container (Render's free plan builds and runs this).
# The host sets PORT; 8080 is the fallback for running it yourself.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    DATA_DIR=/home/user/data
WORKDIR /home/user/app

COPY --chown=user . .
RUN pip install --no-cache-dir --user .

EXPOSE 8080
CMD uvicorn roomfit.web.app:app --host 0.0.0.0 --port ${PORT:-8080} \
    --proxy-headers --forwarded-allow-ips='*'
