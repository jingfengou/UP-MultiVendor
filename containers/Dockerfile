ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG PLATFORM
ARG PYTHON_PREFIX
ENV PLATFORM=${PLATFORM} PATH=${PYTHON_PREFIX}/bin:$PATH MPLBACKEND=Agg \
    PYTHONDONTWRITEBYTECODE=1 YOLO_AUTOINSTALL=false REPO=/opt/up
RUN case "$PLATFORM" in \
      metax_cuda) sed -i 's|http://mirrors.aliyun.com|https://mirrors.aliyun.com|g' /etc/apt/sources.list.d/ubuntu.sources \
        && apt-get update -o APT::Update::Error-Mode=any \
        && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git libgl1 \
        && rm -rf /var/lib/apt/lists/* ;; \
      cambricon_mlu) sed -i 's|^source /torch/venv3/pytorch_infer/bin/activate$|source /torch/venv3/pytorch/bin/activate|' /root/.bashrc ;; \
      *) exit 2 ;; \
    esac
WORKDIR /opt/up
COPY requirements/ requirements/
RUN python -m pip install --no-cache-dir -r requirements/runtime.txt 'setuptools>=64,<81' ninja wheel \
    && python -m pip install --no-cache-dir --no-deps -r requirements/yolo26.txt
COPY setup.py LICENSE ./
COPY up/ up/
COPY configs/ configs/
RUN if [ "$PLATFORM" = metax_cuda ]; then export CUDA_HOME=/opt/maca/tools/cu-bridge; fi \
    && UP_BUILD_PLATFORM=auto MAX_JOBS=4 python -m pip install --no-cache-dir --no-deps --no-build-isolation . \
    && rm -rf build
WORKDIR /workspace
ENTRYPOINT []
CMD ["bash"]
