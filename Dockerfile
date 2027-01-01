FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --create-home repro
WORKDIR /repro

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# e41 looks four folders up when it starts, so the package does not sit right below the root.
WORKDIR /home/repro/benchmark-first
COPY --chown=repro:repro . .
USER repro
ENTRYPOINT ["./run.sh"]
CMD ["all"]
