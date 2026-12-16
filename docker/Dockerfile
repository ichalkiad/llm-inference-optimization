# Two images with the versions the tutorial was measured with. The repository itself is mounted, not copied.
#   docker build -f docker/Dockerfile --target serve -t llmopt-serve .
#   docker build -f docker/Dockerfile --target quant -t llmopt-quant .

# vLLM 0.29.0, PyTorch 2.13.0 and FlashInfer 0.6.18 on CUDA 12.9
FROM vllm/vllm-openai:v0.29.0-cu129 AS serve
USER root
# Constrained to the base image's own versions: adding a package must not change the kernels that are measured. The one
# exception is fsspec (file access only): the base image's version is newer than datasets accepts.
RUN python3 -m pip freeze | grep -v -E ' @ |^fsspec==' > /opt/versions.txt \
 && python3 -m pip install --no-cache-dir --only-binary :all: -c /opt/versions.txt \
        httpx huggingface_hub pyyaml safetensors pillow pytest \
        datasets==5.0.1 pyarrow==25.0.1 scipy==1.18.1 matplotlib==3.11.2
ENV PYTHONPATH=/work/src LLMOPT_HOME=/work HF_HOME=/cache/huggingface VLLM_CACHE_ROOT=/cache/vllm HOME=/cache/home
WORKDIR /work
ENTRYPOINT []
CMD ["bash"]

# The same versions plus llm-compressor and the fast kernels of the recurrent layers. The base image has another NCCL
# (communication between GPUs) than its PyTorch asks for, which pip refuses: here it takes PyTorch's.
FROM serve AS quant
RUN grep -v -i -E '^(compressed-tensors|accelerate|nvidia-nccl-cu12)==' /opt/versions.txt > /opt/constraints.txt \
 && python3 -m pip install --no-cache-dir -c /opt/constraints.txt \
        llmcompressor==0.14.0 compressed-tensors==0.19.0 accelerate==1.15.0 flash-linear-attention==0.5.2 \
 && CAUSAL_CONV1D_FORCE_BUILD=TRUE python3 -m pip install --no-cache-dir --no-build-isolation \
        -c /opt/constraints.txt causal-conv1d==1.7.0
