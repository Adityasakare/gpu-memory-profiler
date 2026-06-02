FROM nvidia/cuda:12.2.0-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y \
	cmake \
	ninja-build \
	g++ \
	python3 \
	python3-pip \
	python3-dev \
	git \
	curl \
	vim \
	&& rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir torch torchvision \
	--index-url https://download.pytorch.org/whl/cu121

ENV CUPTI_DIR=/usr/local/cuda-12.2/targets/x86_64-linux

WORKDIR /workspace

CMD ["/bin/bash"]
