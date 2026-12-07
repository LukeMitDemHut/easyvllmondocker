# EasyVllmOnDocker

**An easy way to set up a vLLM-based inference server on a single machine**, complete with:

- Multi-model configuration and deployment
- Unified API gateway with access control (LiteLLM)
- Full monitoring stack (Prometheus + Grafana)
- Redis-backed shared gateway state across LiteLLM workers
- Simple YAML configuration and CLI management

Perfect for teams that need a **production-grade inference setup without the complexity** of Kubernetes or multi-node orchestration.

## 🎯 What This Is

This project provides a **batteries-included, single-machine LLM inference solution** that gets you from zero to production in minutes:

- **Single-machine deployment**: All components run on one GPU server via Docker Compose
- **vLLM-powered**: High-performance inference engine optimized for throughput
- **Multi-model support**: Run multiple models simultaneously with independent GPU allocation
- **Production features**: API gateway with authentication, request routing, and comprehensive monitoring
- **Simple management**: YAML config + CLI tool for all operations
- **Pre-configured monitoring**: Grafana dashboards for GPU, system, and inference metrics

**Use this if**: You have a powerful GPU server and want a simple, complete inference stack without DevOps overhead.

**Don't use this if**: You need multi-node, HA, auto-scaling, or have existing Kubernetes infrastructure.

## 📋 Prerequisites

### Hardware

- NVIDIA GPU(s) with sufficient memory
  - x86 servers: H200, H100, A100, or similar datacenter GPUs
  - DGX Spark: NVIDIA Grace Blackwell / ARM64 system with unified memory
- NVIDIA drivers installed
  - x86 servers: install the normal NVIDIA driver stack; Fabric Manager may be required on HGX/DGX systems with NVSwitch
  - DGX Spark: use the bundled DGX OS driver/runtime stack

### Software

- Docker Engine 20.10+ ([Installation Guide](https://docs.docker.com/engine/install/))
- Docker Compose 2.0+ ([Installation Guide](https://docs.docker.com/compose/install/))
- NVIDIA Container Toolkit ([Installation Guide](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html))
  - x86 servers: after installing NVIDIA Container Toolkit, configure and restart Docker:
    ```bash
    sudo nvidia-ctk runtime configure --runtime=docker
    sudo systemctl restart docker
    ```
  - DGX Spark: NVIDIA Container Runtime for Docker is included with DGX OS and should work out of the box
- Python 3.8+ with pip and venv (for CLI tool)

### Accounts

- HuggingFace account with API token (for model downloads)
- NGC account/API key if you need to pull `nvcr.io` images such as the DCGM exporter

## ⚡ Quick Start

### 1. Clone and Install Dependencies

```bash
git clone https://github.com/LukeMitDemHut/easyvllmondocker.git
cd easyvllmondocker

# Install Python dependencies for CLI tool
# On Ubuntu 24.04+ and similar systems, use a virtual environment:
python3 -m venv .venv
source .venv/bin/activate
pip3 install -r requirements.txt

# OR install system-wide (not recommended):
# pip3 install -r requirements.txt --break-system-packages

# Create environment configuration
cp .env.example .env
```

### 2. Configure Environment Variables

Edit `.env` with your credentials:

```bash
# Required: HuggingFace token for model downloads
HF_TOKEN=hf_your_token_here

# Required: Strong passwords and keys
POSTGRES_PASSWORD=your_secure_password
LITELLM_MASTER_KEY=sk-your_secure_key
LITELLM_SALT_KEY=your_random_salt
GRAFANA_ADMIN_PASSWORD=your_secure_password
```

See [Environment Variables Reference](#environment-variables-reference) for all options.

#### DGX Spark Notes

DGX Spark is an ARM64 Grace Blackwell system. Docker normally selects ARM64 images automatically, but if it does not, set:

```bash
VLLM_PLATFORM=linux/arm64
```

The monitoring stack uses NVIDIA's NGC DCGM exporter image by default. If your DGX Spark is already running host `nv-hostengine`, you can have the exporter connect to that host service instead of starting its embedded engine:

```bash
DCGM_REMOTE_HOSTENGINE_INFO=host.docker.internal:5555
```

Leave `DCGM_REMOTE_HOSTENGINE_INFO` empty for embedded exporter mode. The compose file unsets blank values before starting dcgm-exporter because dcgm-exporter treats a present-but-empty remote hostengine value as remote mode with an invalid empty address. When using hostengine passthrough, check `nv-hostengine --version` on the host and keep `DCGM_EXPORTER_IMAGE` at a DCGM version greater than or equal to the host version.

### 3. Configure Models

Edit `model_config/models.yaml`:

```yaml
models:
  - qwen-vl-4b-instruct:
      model: Qwen/Qwen3-VL-4B-Instruct
      gpus: [0]
      tensor-parallel-size: 1
      gpu-memory-utilization: 0.90
```

See [Model Configuration Reference](#model-configuration-reference) for all parameters.

Suggested configs are available in `model_config/suggested-*.yaml`. You can run one directly without replacing the default file:

```bash
./serve --model-config model_config/suggested-gemma4-31b-spark.yaml
```

Included suggestions:

- `model_config/suggested-gemma4-31b-spark.yaml`: DGX Spark starter for Gemma 4 31B IT with reasoning/tools enabled
- `model_config/suggested-qwen-vl-4b.yaml`: small single-GPU multimodal starter
- `model_config/suggested-deepseek-r1-distill-32b.yaml`: single-GPU reasoning starter
- `model_config/suggested-llama-70b-tp2.yaml`: two-GPU tensor-parallel x86 starter

### 4. Start Services

```bash
# Start infrastructure (gateway, database, redis, monitoring)
docker compose up -d

# Deploy models
./serve
```

### 5. Access Services

- **API Gateway**: http://localhost:8000/ui
- **Grafana Dashboards**: http://localhost:3000 (admin/your-password)
- **Prometheus**: http://localhost:9090
- **Redis**: internal only (no exposed port; shared gateway state)

## 📖 Usage

### API Usage

The server exposes an OpenAI-compatible API:

```python
import openai

client = openai.OpenAI(
    api_key="your-litellm-master-key",
    base_url="http://localhost:8000"
)

response = client.chat.completions.create(
    model="qwen-vl-4b-instruct",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello!"}
    ]
)

print(response.choices[0].message.content)
```

Using cURL:

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your-litellm-master-key" \
  -d '{
    "model": "qwen-vl-4b-instruct",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'
```

### CLI Commands

```bash
# Deploy all models
./serve

# Deploy specific models
./serve model1 model2

# Stop models (keeps containers)
./serve stop
./serve stop model1

# Remove models (deletes containers)
./serve down
./serve down model1

# Force reload existing containers
./serve --force-reload
```

See [CLI Reference](#cli-reference) for detailed usage.

---

## 🔧 Configuration Reference

### Environment Variables Reference

#### Required Variables

| Variable                 | Description                               | Example         |
| ------------------------ | ----------------------------------------- | --------------- |
| `HF_TOKEN`               | HuggingFace API token for model downloads | `hf_...`        |
| `POSTGRES_PASSWORD`      | PostgreSQL database password              | Strong password |
| `LITELLM_MASTER_KEY`     | LiteLLM gateway API key                   | `sk-...`        |
| `LITELLM_SALT_KEY`       | LiteLLM encryption salt                   | Random string   |
| `GRAFANA_ADMIN_PASSWORD` | Grafana admin password                    | Strong password |

#### Optional Variables

| Variable               | Description                                    | Default                |
| ---------------------- | ---------------------------------------------- | ---------------------- |
| `GATEWAY_PORT`         | LiteLLM gateway port                           | `8000`                 |
| `HUGGINGFACE_CACHE`    | Model cache directory                          | `~/.cache/huggingface` |
| `LITELLM_NUM_WORKERS`  | Number of LiteLLM worker threads               | `4`                    |
| `VLLM_IMAGE`           | vLLM OpenAI-compatible server image            | `vllm/vllm-openai:v0.22.0-cu129` |
| `VLLM_PLATFORM`        | Optional Docker platform for vLLM containers   | Empty                  |

#### Image and Platform Configuration

All infrastructure images are configurable through `.env` so x86 and DGX Spark deployments can use explicit, tested tags.

| Variable                 | Description                       | Default |
| ------------------------ | --------------------------------- | ------- |
| `LITELLM_IMAGE`          | LiteLLM gateway image             | `ghcr.io/berriai/litellm:litellm_stable_v1_82_3-v1.82.3` |
| `POSTGRES_IMAGE`         | PostgreSQL image                  | `postgres:16-alpine` |
| `PROMETHEUS_IMAGE`       | Prometheus image                  | `prom/prometheus:v3.12.0` |
| `NODE_EXPORTER_IMAGE`    | Node Exporter image               | `quay.io/prometheus/node-exporter:v1.11.1` |
| `DCGM_EXPORTER_IMAGE`    | NVIDIA DCGM Exporter image        | `nvcr.io/nvidia/k8s/dcgm-exporter:4.4.1-4.6.0-ubuntu22.04` |
| `GRAFANA_IMAGE`          | Grafana image                     | `grafana/grafana:13.0.1` |
| `DCGM_REMOTE_HOSTENGINE_INFO` | Optional remote `nv-hostengine` endpoint | Empty |
| `DCGM_EXPORTER_DEVICES_STR` | DCGM device selector           | `f` |
| `DCGM_EXPORTER_INTERVAL` | DCGM scrape interval in milliseconds | `30000` |

For DGX Spark, log in to NGC before starting services if Docker cannot pull `nvcr.io` images:

```bash
docker login nvcr.io
# Username: $oauthtoken
# Password: <your-ngc-api-key>
```

### Model Configuration Reference

Models are defined in `model_config/models.yaml` by default. Suggested configs live in `model_config/suggested-*.yaml` and can be passed with `--model-config`.

#### File Structure

```yaml
models:
  - model-identifier:
      model: "huggingface/model-path" # Required
      gpus: [0, 1] # Optional: specific GPUs
      tensor-parallel-size: 2 # Optional: GPUs for sharding
      gpu-memory-utilization: 0.90 # Optional: memory fraction
      # Additional vLLM parameters...
```

#### Required Parameters

| Parameter | Description                       | Example                     |
| --------- | --------------------------------- | --------------------------- |
| `model`   | HuggingFace model repository path | `Qwen/Qwen3-VL-4B-Instruct` |

#### Common Parameters

| Parameter                | Description                          | Default  | Notes                              |
| ------------------------ | ------------------------------------ | -------- | ---------------------------------- |
| `gpus`                   | List of GPU IDs to use               | All GPUs | `[0]` or `[0, 1]`                  |
| `cpuset-cpus`            | CPU cores to pin container to        | None     | `"0-3"` or `[0, 1, 2, 3]`         |
| `shm-size`               | Shared memory size for container     | 64m      | `"8g"`, `"512m"` (needed for TP)  |
| `tensor-parallel-size`   | Number of GPUs to shard model across | `1`      | Must match GPU count               |
| `gpu-memory-utilization` | Fraction of GPU memory to use        | `0.9`    | Reduce for multiple models         |
| `max-model-len`          | Maximum sequence length              | Auto     | Override context window            |
| `dtype`                  | Data type for model weights          | `auto`   | `float16`, `bfloat16`, `float32`   |
| `quantization`           | Quantization method                  | `None`   | `awq`, `gptq`, `squeezellm`, `fp8` |
| `max-num-seqs`           | Maximum sequences per iteration      | `256`    | Reduce for lower memory            |
| `enable-prefix-caching`  | Enable prefix caching                | `true`   | Improves repeated prompts          |
| `additional_flags`       | List of extra CLI flags              | None     | See example below                  |
| `env`                    | Container environment variables      | None     | Map of `KEY: VALUE`; see below     |

All vLLM parameters supported. Use underscores (converted to hyphens automatically).

#### Using `additional_flags`

For flags that don't require values (boolean flags), use `additional_flags`:

```yaml
models:
  - custom-model:
      model: org/model-name
      additional_flags:
        - --trust-remote-code
        - --disable-log-stats
```

#### Setting container environment variables (`env`)

Some models or vLLM features need environment variables *inside the
container* — for example `VLLM_USE_RUST_FRONTEND=1`, used by the
[vLLM recipes](https://recipes.vllm.ai) to enable the Rust CLI frontend.
Set them per model with an `env:` map; every entry is passed to
`docker run` as `-e KEY=VALUE`, for that model's container only:

```yaml
models:
  - nvidia/Qwen3.8-27B-NVFP4:
      model: nvidia/Qwen3.8-27B-NVFP4
      vllm-image: vllm/vllm-openai:qwen38
      env:
        VLLM_USE_RUST_FRONTEND: "1"
      additional_flags:
        - --async-scheduling
```

Notes:

- `env:` is container configuration. Like `vllm-image:`, it is never
  forwarded to vLLM as a CLI flag; the aliases `vllm-env:` / `vllm_env:`
  work the same way.
- Values are passed as strings. Quote booleans if the variable expects
  lowercase — bare YAML `true` / `false` arrive as `True` / `False`.
- The map only affects this model's container; it does not modify `.env`,
  the host environment, or any other model container.

#### Multi-Model GPU Strategies

**Dedicated GPUs (Recommended):**

```yaml
models:
  - model-a:
      model: org/model-a
      gpus: [0]
      tensor-parallel-size: 1
      gpu-memory-utilization: 0.90
  - model-b:
      model: org/model-b
      gpus: [1]
      tensor-parallel-size: 1
      gpu-memory-utilization: 0.90
```

**Shared GPUs:**

```yaml
models:
  - model-a:
      model: org/model-a
      tensor-parallel-size: 2 # Use both GPUs
      gpu-memory-utilization: 0.25 # 25% of each
  - model-b:
      model: org/model-b
      tensor-parallel-size: 2
      gpu-memory-utilization: 0.50 # 50% of each
```

**Best Practices:**

- Use dedicated GPUs when possible to avoid memory conflicts
- Match `tensor-parallel-size` to GPU count in `gpus` list
- For shared GPUs, ensure sum of `gpu-memory-utilization` < 0.9 per GPU
- **Set `shm-size` for tensor-parallel models**: Use `8g` or higher for multi-GPU setups to avoid shared memory errors
- Monitor with `nvidia-smi`

#### Models Requiring Custom Images

Some models need a vLLM image other than the global `VLLM_IMAGE` from `.env`.
Set `vllm-image:` (and optionally `vllm-platform:`) **per model** in the YAML
config; it overrides `VLLM_IMAGE` only for that model container:

```yaml
models:
  - Aleph-Alpha/Bienenelfe-1:
      model: Aleph-Alpha/Bienenelfe-1
      vllm-image: easyvllm/aleph-alpha-inference:1.0.0-vllm0.29.0-arm64
```

Precedence: YAML `vllm-image` > `.env` `VLLM_IMAGE` > default
`vllm/vllm-openai:v0.22.0-cu129` (same precedence for `vllm-platform`).

`./serve` skips the registry pull when the image already exists locally, so
locally built images work out of the box and daily restarts stay pull-free.

**Example: Aleph Alpha Bienenelfe-1 (formerly Kolibri-1) on DGX Spark (arm64).** Bienenelfe requires the
vendor plugin package `aleph-alpha-inference` (model class `Kolibri1ForCausalLM`
plus the `kolibri1` reasoning/tool parsers). The published vendor image is
amd64-only, but the plugin is a tiny pure-Python wheel, so a stock vLLM arm64
image plus one pip layer is sufficient. The repository ships the recipe:

```bash
docker build -t easyvllm/aleph-alpha-inference:1.0.0-vllm0.29.0-arm64 images/aleph-alpha-inference/
```

On amd64 servers, use the official published image instead:

```yaml
vllm-image: ghcr.io/aleph-alpha/aleph-alpha-inference:1.0.0-vllm0.29.0
```

See `model_config/suggested-aleph-alpha-bienenelfe-1.yaml` for the full config,
including the `linear-backend: triton` override required on GB10 (SM12x)
hardware, where the default cutlass block-scale FP8 kernel is not supported.

Note: Hugging Face renamed the repo `Aleph-Alpha/Kolibri-1` to
`Aleph-Alpha/Bienenelfe-1` (old links redirect). The vendor plugin identifiers
are unchanged: model class `Kolibri1ForCausalLM`, parsers `kolibri1`.

**Example: Aleph Alpha Bienenelfe-1.1 on DGX Spark (arm64).** Bienenelfe 1.1 is the
sparse-attention successor of Bienenelfe 1 and requires vendor plugin
`aleph-alpha-inference>=3` on vLLM 0.33 (parsers `bienenelfe1`; the old
`kolibri1` parser names stay registered). Unlike Bienenelfe-1, the plugin's full
dependency set is needed (flash-attn-4, quack-kernels, nvidia-cutlass-dsl[cu13]),
but those ship as arch-independent wheels that JIT-compile their CUDA on first
use, so the thin arm64 recipe still applies:

```bash
docker build -t easyvllm/aleph-alpha-inference:3.0.0-vllm0.33.0-arm64 images/aleph-alpha-inference-1.1/
```

Caveats: the sparse kernels are vendor-tested only on SM90 (H100) and SM100/103
(datacenter Blackwell); on GB10 (SM12x) they compile against the local sm_121
arch but are officially unsupported - treat as experimental. The first container
start runs several nvcc JIT builds (several minutes); the compiled extensions
land in `/root/.cache/torch_extensions`, which is ephemeral unless a volume is
mounted, so every recreated container pays the compile cost once.

See `model_config/suggested-aleph-alpha-bienenelfe-1.1.yaml` for the full config.

---

## CLI Reference

### Commands

#### `./serve` (default)

Deploy models from configuration:

- Creates Docker containers for each model
- Starts stopped/exited model containers from the selected configuration
- Skips already running models
- Registers models with LiteLLM gateway
- Updates Prometheus monitoring
- Uses `model_config/models.yaml` unless `--model-config` is provided

**Examples:**

```bash
./serve                    # Deploy all models
./serve model1 model2      # Deploy specific models
./serve --force-reload     # Recreate containers to apply config changes
./serve --model-config model_config/suggested-gemma4-31b-spark.yaml
```

#### `./serve stop`

Stop running models without removing containers:

- Can restart later with `docker start`
- Preserves container state

**Examples:**

```bash
./serve stop              # Stop all models
./serve stop model1       # Stop specific model
```

#### `./serve down`

Stop and remove model containers:

- Completely removes containers
- Frees GPU memory

**Examples:**

```bash
./serve down              # Remove all models
./serve down model1       # Remove specific model
```

### How It Works

1. **Reads configuration** from `model_config/models.yaml` or the file passed with `--model-config`
2. **Creates containers** named `inference-<model-identifier>`
3. **Waits for startup** (monitors logs for "Application startup complete")
4. **Registers with LiteLLM** using retry logic with exponential backoff
5. **Updates Prometheus** targets for monitoring

### Restart Behavior

Docker Compose services and model containers created by `./serve` use `restart: unless-stopped`, so they come back after host reboot. During `./serve`, startup failures are monitored from the container logs; if a model fails before becoming ready, the script prints a diagnosis and then stops the container to prevent an infinite restart loop.

### Custom Models in LiteLLM

Add external API models (OpenAI, Anthropic, etc.) that won't be managed by the serve script:

```bash
curl -X POST -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model_name": "gpt-4",
    "litellm_params": {
      "model": "gpt-4",
      "api_key": "sk-your-openai-key"
    }
  }' http://localhost:8000/model/new
```

The serve script only manages models with `organization: inference-vllm` tag.

---

## 🔌 Extending Configurations

### Extending vLLM Configuration

All vLLM server arguments can be added to model configurations in `model_config/models.yaml`:

```yaml
models:
  - advanced-model:
      model: org/model-name
      tensor-parallel-size: 2
      pipeline-parallel-size: 1
      max-num-batched-tokens: 8192
      max-num-seqs: 128
      enable-chunked-prefill: true
      disable-log-stats: false
      trust-remote-code: true
      # Any vLLM parameter works here
```

See [vLLM documentation](https://docs.vllm.ai/) for all available parameters.

### Extending LiteLLM Configuration

Edit `model_config/litellm_config.yaml` for gateway-level settings:

```yaml
litellm_settings:
  callbacks: ["prometheus"] # Monitoring integrations
  success_callback: []
  failure_callback: []

  # Add custom settings
  drop_params: true
  add_function_to_prompt: false

  # Rate limiting
  rpm: 60
  tpm: 100000
```

Models are registered dynamically via API by the serve script.
You will want to configure LiteLLM with different user groups, API-Keys and rate limits depending on your use case under the litellm-address eg. http://localhost:8000 .

See [LiteLLM documentation](https://docs.litellm.ai/) for all configuration options.

#### Redis (shared gateway state)

The stack ships a `redis:7-alpine` service. With more than one LiteLLM worker
(`LITELLM_NUM_WORKERS`, default here: 10), almost all enforced state — deployment
cooldowns, rate limits, budgets, cache invalidation, the scheduled-job lock — is
otherwise kept per worker, so effects get multiplied by the worker count. The
connection is wired in two places (env vars alone are not enough, see
[What Needs Redis](https://docs.litellm.ai/docs/proxy/redis_requirements)):

- `docker-compose.yaml`: `redis` service + `REDIS_HOST`/`REDIS_PORT` on the `litellm`
  service, healthcheck-gated like postgres
- `model_config/litellm_config.yaml`: `router_settings.redis_host/redis_port`
  (shared router state) and `litellm_settings.cache: True` + `cache_params.type: redis`
  (proxy-wide coordination)

Response caching itself stays request-level opt-in: requests only get cached when
they send `"cache": true`.

### Extending Prometheus Configuration

Edit `prometheus_config/prometheus.yml` to add custom scrape targets:

```yaml
global:
  scrape_interval: 5s
  evaluation_interval: 5s

scrape_configs:
  # Existing targets...

  # Add custom scrape target
  - job_name: "my-custom-service"
    static_configs:
      - targets: ["my-service:9090"]
    metric_relabel_configs:
      - source_labels: [__name__]
        regex: "custom_.*"
        action: keep
```

vLLM targets are managed automatically in `/etc/prometheus/vllm_targets.json`.

### Extending Grafana Configuration

#### Add Custom Datasources

Create files in `grafana_config/datasources/`:

```yaml
# grafana_config/datasources/custom.yaml
apiVersion: 1

datasources:
  - name: CustomDB
    type: postgres
    url: postgres:5432
    database: mydb
    user: admin
    secureJsonData:
      password: ${POSTGRES_PASSWORD}
```

#### Add Custom Dashboards

1. Create dashboard JSON in `grafana_config/dashboards/`
2. Register in `grafana_config/dashboards.yaml`:

```yaml
apiVersion: 1

providers:
  - name: "Default"
    folder: "General"
    type: file
    options:
      path: /etc/grafana/provisioning/dashboards
```

3. Restart Grafana: `docker-compose restart grafana`

---

## 📊 Monitoring

Access Grafana at http://localhost:3000 or your configured port.

### Available Dashboards

- **Home Dashboard**: System overview, GPU utilization, gateway metrics
- **System Dashboard**: CPU, memory, disk, network, GPU temperature
- **LiteLLM Dashboard**: Request rates, latency, success/error rates
- **vLLM Dashboard**: Model queues, KV cache, generation throughput

### Prometheus Targets

Access Prometheus at http://localhost:9090/targets to verify all services are up:

- LiteLLM gateway (port 4000)
- vLLM models (auto-configured)
- Node Exporter (system metrics)
- DCGM Exporter (GPU metrics)

---

## 🐛 Troubleshooting

### Models Not Starting

**Check container logs:**

```bash
docker logs inference-model-name
```

**Verify GPU availability:**

```bash
nvidia-smi
```

**Common issues:**

- Out of GPU memory: Reduce `gpu-memory-utilization` in models.yaml
- Model download failed: Check `HF_TOKEN` is set correctly
- `openai_harmony.HarmonyError: error downloading or loading vocab file`: GPT-OSS needs tiktoken vocab cache files. Keep `TIKTOKEN_RS_CACHE_DIR` persistent (default `~/.cache/tiktoken-rs-cache`), run once online to seed cache, then retry with `./serve --force-reload` for offline use.
- Manual cache seeding: if you want to avoid loading Harmony just to populate the cache, download the vocab file directly and rename it to the expected SHA-1 filename:
  ```bash
  cache_dir="$HOME/.cache/tiktoken-rs-cache"
  file_url='https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken'
  file_hash=$(printf '%s' "$file_url" | sha1sum | awk '{print $1}')

  mkdir -p "$cache_dir"
  curl -fsSL "$file_url" -o "$cache_dir/o200k_base.tiktoken"
  mv -f "$cache_dir/o200k_base.tiktoken" "$cache_dir/$file_hash"
  ```
  Make sure `TIKTOKEN_RS_CACHE_DIR` points at the same directory inside and outside the container.
- Container exits immediately: Check logs for configuration errors
- No loading dots and no model container yet: the CLI is still pulling `VLLM_IMAGE`; wait for the visible `docker pull` progress to finish before readiness checks begin
- `no matching manifest for linux/arm64`: The selected image does not publish a native DGX Spark/ARM64 build. Use an ARM64-capable tag in `VLLM_IMAGE` or leave `VLLM_PLATFORM` empty if Docker is already selecting the correct host architecture.
- **KV cache memory error** (`ValueError: To serve at least one request...`): The model's default context length is too large for available GPU memory. Add `max-model-len` to your model config to reduce context window:
  ```yaml
  models:
    - your-model:
        model: org/model-name
        max-model-len: 51216 # Use the suggested value from error message
        gpu-memory-utilization: 0.90
  ```
- **Shared memory error** (`RuntimeError: cancelled` in multiprocessing, `EngineDeadError`): The container's shared memory (`/dev/shm`) is exhausted, especially common with tensor-parallel models. Add `shm-size` to your model config:
  ```yaml
  models:
    - your-model:
        model: org/model-name
        shm-size: 8g  # 8GB recommended for tensor-parallel models
        tensor-parallel-size: 2
  ```
  **Why this happens**: vLLM uses shared memory for inter-process communication between GPU workers. The default Docker shared memory size (64MB) is insufficient for multi-GPU setups. Use 8GB or higher for tensor-parallel deployments.

### Air-Gapped / Offline Environments

When the device has no internet access (air-gapped), vLLM crashes during model loading because it tries to contact the HuggingFace Hub to list repository files (e.g. `is_mistral_model_repo` → `hf_list_repo_files`). The serve script detects this automatically and sets `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` so vLLM uses only the local model cache.

**Prerequisites for offline use:**

1. **Pre-download models** while online:
   ```bash
   # Download the model to the persistent HuggingFace cache
   huggingface-cli download google/gemma-4-26B-A4B-it
   ```
   The cache lives at `~/.cache/huggingface` (or `$HUGGINGFACE_CACHE`) and is mounted into every vLLM container.

2. **Pre-pull the vLLM Docker image** while online:
   ```bash
   docker pull vllm/vllm-openai:v0.22.0-cu129
   ```
   The serve script skips `docker pull` when offline, so the image must already be present locally.

3. **Seed the tiktoken cache** for GPT-OSS models (see the troubleshooting entry above).

**Running offline:**

The script auto-detects offline mode by attempting a TCP connection to `huggingface.co:443`. If you want to force offline mode (e.g. behind a restrictive proxy that causes hangs), use the `--offline` flag:

```bash
./serve --offline
```

Or set the environment variable:

```bash
export SERVE_OFFLINE=1
./serve
```

Both methods skip `docker pull` and inject `HF_HUB_OFFLINE=1` / `TRANSFORMERS_OFFLINE=1` into the vLLM container, preventing all network requests during model loading.

### LiteLLM Connection Issues

**Verify service is running:**

```bash
docker ps | grep litellm
docker logs litellm
```

**Test model registration:**

```bash
curl -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
     http://localhost:8000/model/info
```

**Common issues:**

- "LiteLLM not ready yet": Normal during startup, CLI will retry automatically
- "LITELLM_MASTER_KEY not found": Set in `.env` and restart services
- Models not registered: Check container logs and network connectivity
- NGC auth failures: Run `docker login nvcr.io` if Docker cannot pull `nvcr.io` images such as the DCGM exporter
- Prisma/httpx connection errors during LiteLLM startup usually mean Postgres was not ready yet. The compose file waits for Postgres health before starting LiteLLM; recreate both services if you updated from an older compose file:
  ```bash
  docker compose up -d --force-recreate postgres litellm
  ```
- If you changed database env vars such as `POSTGRES_PASSWORD`, the existing Postgres volume may still contain a database initialized with the old credentials. If you can discard the LiteLLM database state, remove the stack with volumes and recreate it:
  ```bash
  docker compose down -v
  docker compose up -d
  ```

### Prometheus/Grafana Issues

**Restart monitoring stack:**

```bash
docker-compose restart prometheus grafana
```

**Verify targets are up:**

- Visit http://localhost:9090/targets
- All targets should show status "UP"

**Dashboard not showing data:**

- Check Prometheus is scraping targets successfully
- Verify datasource configuration in Grafana
- Check time range in dashboard (default: last 5 minutes)

**DCGM/GPU metrics missing:**

```bash
docker logs dcgm_exporter
curl http://localhost:9400/metrics
```

- If the DCGM exporter image cannot be pulled, run `docker login nvcr.io` and retry `docker compose up -d dcgm_exporter`
- On DGX Spark with host `nv-hostengine`, set `DCGM_REMOTE_HOSTENGINE_INFO=host.docker.internal:5555`
- If using hostengine passthrough, compare `nv-hostengine --version` on the host with `DCGM_EXPORTER_IMAGE`; the exporter DCGM version should be greater than or equal to the host version
- If `DCGM_REMOTE_HOSTENGINE_INFO` is empty, the compose startup wrapper unsets it and the exporter uses embedded mode
- Check http://localhost:9090/targets and verify the `dcgm_exporter` target is `UP`

### Performance Issues

**High GPU memory usage:**

- Reduce `gpu-memory-utilization` in models.yaml
- Use dedicated GPU assignment instead of shared

**Slow inference:**

- Check GPU utilization with `nvidia-smi`
- Increase `max-num-seqs` for higher throughput
- Enable `enable-prefix-caching` for repeated prompts
- Monitor KV cache usage in vLLM dashboard

**Network connectivity:**

```bash
# Check Docker network
docker network inspect inference_default

# Test container connectivity
docker exec inference-model-name curl localhost:8000/health
```

---

## 🙏 Acknowledgments

- [vLLM](https://github.com/vllm-project/vllm) - High-performance LLM inference
- [LiteLLM](https://github.com/BerriAI/litellm) - Unified LLM gateway
- [Prometheus](https://prometheus.io/) - Monitoring and alerting
- [Grafana](https://grafana.com/) - Metrics visualization

## ⚖️ License

This project is licensed under the [Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](LICENSE) License.

**Note on Scope:** This license applies **only** to the original code, CLI tools (`./serve`), and configuration files within this repository. It does **not** apply to the third-party software this project orchestrates—including but not limited to **vLLM**, **LiteLLM**, **Prometheus**, and **Grafana**—which are governed by their own respective licenses.
