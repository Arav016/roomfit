# RoomFit on Hugging Face Spaces (Docker SDK). Spaces route traffic to port 7860
# and run the container as user 1000.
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

EXPOSE 7860
CMD ["uvicorn", "roomfit.web.app:app", "--host", "0.0.0.0", "--port", "7860", \
     "--proxy-headers", "--forwarded-allow-ips=*"]
