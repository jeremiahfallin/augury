FROM rust:1.86-slim-bookworm AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-venv python3.11-dev make build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY poke-engine-doubles /src/poke-engine-doubles
COPY foul-play-doubles/requirements.txt /src/requirements.txt

ARG GEN=mega
RUN mkdir /packages && \
    python3.11 -m venv /venv && \
    /venv/bin/pip install --upgrade pip==24.2 && \
    grep -v '^poke-engine-doubles' /src/requirements.txt > /src/reqs-py.txt && \
    /venv/bin/pip install --target /packages -r /src/reqs-py.txt && \
    /venv/bin/pip install -v --target /packages /src/poke-engine-doubles/poke-engine-py \
        --config-settings="build-args=--features poke-engine/${GEN} --no-default-features"

FROM python:3.11-slim-bookworm

WORKDIR /foul-play
COPY foul-play-doubles/config.py /foul-play/config.py
COPY foul-play-doubles/constants.py /foul-play/constants.py
COPY foul-play-doubles/data /foul-play/data
COPY foul-play-doubles/run.py /foul-play/run.py
COPY foul-play-doubles/fp /foul-play/fp
COPY foul-play-doubles/teams /foul-play/teams
COPY --from=build /packages/ /usr/local/lib/python3.11/site-packages/

ENV PYTHONIOENCODING=utf-8
CMD ["python3", "run.py"]
