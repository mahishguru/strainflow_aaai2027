# CUDA 12.4 / PyTorch 2.5.1 base, the tested environment.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

# offscreen rendering for the pyvista figure scripts
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libxrender1 xvfb \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/strainflow
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN pip install --no-cache-dir -e .

# data is mounted at runtime: -v /path/to/data:/workspace/strainflow/data
ENV STRAINFLOW_DATA=/workspace/strainflow/data
CMD ["bash"]
