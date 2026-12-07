# Thin arm64 image for Aleph Alpha Bienenelfe-1.1: stock vLLM 0.33 + the vendor
# plugin (model class Bienenelfe1_1ForCausalLM, also registered under the old
# Kolibri1_1ForCausalLM name, plus the bienenelfe1 reasoning/tool parsers; the
# kolibri1 names stay registered as aliases).
#
# Unlike Bienenelfe-1 (pure-Python plugin 1.x, --no-deps), v1.1 needs the
# plugin's full dependency set: vLLM 0.33.x, flash-attn-4==4.0.0b34,
# nvidia-cutlass-dsl[cu13], quack-kernels, flashinfer. All ship as
# arch-independent wheels that JIT-compile their CUDA on first use, so the same
# thin-image recipe works on arm64 - the published vendor image is amd64-only:
#   ghcr.io/aleph-alpha/aleph-alpha-inference:3.0.0-vllm0.33.0   (amd64)
#
# On the Spark, build with:
#   docker build -t easyvllm/aleph-alpha-inference:3.0.0-vllm0.33.0-arm64 images/aleph-alpha-inference-1.1/
#
# First-use JIT builds need nvcc + headers the base image's toolkit lacks
# (see vendor README "Requirements"), hence the apt layer below. Compiled
# extensions land in /root/.cache/torch_extensions - keep it if you mount one,
# otherwise every recreated container recompiles once.
ARG BASE_VLLM_IMAGE=vllm/vllm-openai:v0.33.0-aarch64

FROM ${BASE_VLLM_IMAGE}

# Headers torch's CUDA headers include but the base toolkit lacks (cusparse.h,
# cusolver.h, cccl) - required by the plugin's and FlashInfer's JIT builds.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        cuda-cccl-13-0 libcusparse-dev-13-0 libcusolver-dev-13-0 \
    && rm -rf /var/lib/apt/lists/*

# Plugin WITH its dependency set (vendor README: install with deps for 1.1).
# The base image's vLLM/torch satisfy the version pins; if pip tries to
# upgrade torch or vLLM inside this layer, pin the base first and rebuild.
RUN pip install aleph-alpha-inference==3.0.0
