FROM ubuntu:24.04

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake libopencv-dev nlohmann-json3-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /demo
