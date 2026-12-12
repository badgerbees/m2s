# Copyright 2026 Vyrgi Rapabel Fevalend
# SPDX-License-Identifier: Apache-2.0

FROM ubuntu:24.04
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates g++ make python3 python3-venv libgomp1 && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/m2s-venv && /opt/m2s-venv/bin/pip install --no-cache-dir torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
ENV PATH=/opt/m2s-venv/bin:$PATH
ARG ROBOTICS=0
RUN if [ "$ROBOTICS" = 1 ]; then python3 -m pip install --no-cache-dir numpy==2.5.5 gymnasium==1.2.3; fi
