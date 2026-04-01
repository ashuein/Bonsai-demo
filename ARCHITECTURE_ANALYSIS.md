# Bonsai-Demo: Architecture Analysis & Local Home Agent Guide

## 1. Repository Purpose

**Bonsai-demo** by PrismML is a turnkey demo for running **1-bit quantized LLMs locally** on consumer hardware. It is NOT a model training repo — it's a deployment/inference scaffold that downloads pre-trained Bonsai models from HuggingFace and runs them via custom forks of llama.cpp and MLX.

**Models available:** 8B, 4B, and 1.7B parameter sizes, each in GGUF (all platforms) and MLX (macOS) formats.

---

## 2. How 1-Bit Quantization Works Technically

The core innovation is **1-bit weight quantization** — compressing model weights to ~1 bit per parameter (ternary: {-1, 0, +1}) while maintaining competitive accuracy.

### Technical Details

1. **Training-aware quantization**: Bonsai models are trained with quantization-aware training (QAT), not post-training quantization. Weights are constrained to ternary values during training so the model learns to compensate for the information loss.

2. **Custom inference kernels**: Standard llama.cpp and MLX don't support 1-bit weight formats. PrismML forked both:
   - [PrismML-Eng/llama.cpp](https://github.com/PrismML-Eng/llama.cpp) — adds GGUF-based 1-bit GEMM/GEMV kernels for Metal and CUDA
   - [PrismML-Eng/mlx](https://github.com/PrismML-Eng/mlx) — adds 1-bit kernels for Apple Silicon

3. **Memory compression**: An 8B model at 1-bit needs only ~2.5GB RAM (vs ~16GB at FP16), enabling it to run on phones, laptops, and edge devices.

4. **Custom GGUF format**: Models use a 1-bit quantization type in GGUF that the forked llama.cpp understands.

---

## 3. Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────────┐
│                        BONSAI-DEMO ARCHITECTURE                     │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────┐     ┌──────────────┐     ┌─────────────────────────┐
│   User CLI  │     │  Browser UI  │     │   External Apps (curl)  │
│  (terminal) │     │ (Open WebUI) │     │   OpenAI-compatible     │
└──────┬──────┘     └──────┬───────┘     └───────────┬─────────────┘
       │                   │                         │
       │ stdin/stdout      │ HTTP :9090              │ HTTP :8080/8081
       │                   │                         │
┌──────▼──────────────────▼─────────────────────────▼─────────────────┐
│                      INTERACTION LAYER                               │
│  ┌────────────────┐  ┌───────────────────┐  ┌───────────────────┐   │
│  │ run_llama.sh   │  │ start_llama_      │  │ start_mlx_        │   │
│  │ run_mlx.sh     │  │ server.sh (:8080) │  │ server.sh (:8081) │   │
│  │ (CLI mode)     │  │ (REST API server) │  │ (REST API server) │   │
│  └───────┬────────┘  └────────┬──────────┘  └────────┬──────────┘   │
│          │                    │                       │              │
│          │       ┌────────────▼───────────────────────▼──────────┐   │
│          │       │      start_openwebui.sh                      │   │
│          │       │  (orchestrates servers + Open WebUI on :9090) │   │
│          │       └──────────────────────────────────────────────┘   │
└──────────┼──────────────────────────────────────────────────────────┘
           │
┌──────────▼──────────────────────────────────────────────────────────┐
│                      INFERENCE ENGINE LAYER                          │
│                                                                      │
│  ┌─────────────────────────────┐  ┌─────────────────────────────┐   │
│  │     llama.cpp (C/C++)       │  │     MLX (Python)            │   │
│  │   PrismML fork with         │  │   PrismML fork with         │   │
│  │   1-bit GGUF kernels        │  │   1-bit kernels             │   │
│  │                             │  │                             │   │
│  │  ┌───────┐ ┌────────────┐  │  │  ┌──────────────────────┐   │   │
│  │  │ Metal │ │ CUDA 12/13 │  │  │  │ Apple Silicon (Metal)│   │   │
│  │  │(macOS)│ │ (Linux/Win)│  │  │  │    via mlx_lm         │   │   │
│  │  └───────┘ └────────────┘  │  │  └──────────────────────┘   │   │
│  └─────────────────────────────┘  └─────────────────────────────┘   │
│                                                                      │
│  Binaries: bin/mac/ or bin/cuda/    Script: mlx_generate.py          │
└──────────────────────────────────────────────────────────────────────┘
           │
┌──────────▼──────────────────────────────────────────────────────────┐
│                         MODEL LAYER                                  │
│                                                                      │
│  models/gguf/{8B,4B,1.7B}/*.gguf     (1-bit quantized GGUF)        │
│  models/Bonsai-{8B,4B,1.7B}-mlx/     (1-bit MLX format)            │
│                                                                      │
│  Source: HuggingFace (prism-ml/Bonsai-*-gguf, *-mlx-1bit)          │
└──────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                      SETUP / BUILD LAYER                             │
│                                                                      │
│  setup.sh / setup.ps1                                                │
│    ├── download_models.sh    (HuggingFace → models/)                │
│    ├── download_binaries.sh  (GitHub Release → bin/)                │
│    └── build_*.sh            (compile from source → bin/)           │
│                                                                      │
│  common.sh  (shared config: model paths, context size, utilities)   │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 4. Core Files Breakdown

This repo contains **zero model code or inference code**. It is entirely orchestration scripts.

| File | Role | Nature |
|------|------|--------|
| `scripts/common.sh` | Shared config & utilities | Glue — defines paths, validates models |
| `scripts/run_llama.sh` | CLI inference wrapper | Glue — invokes `bin/*/llama-cli` |
| `scripts/run_mlx.sh` | MLX inference wrapper | Glue — invokes `mlx_generate.py` |
| `scripts/mlx_generate.py` | MLX Python inference | **Only actual code file** (70 lines) |
| `scripts/start_llama_server.sh` | API server launcher | Glue — invokes `bin/*/llama-server` |
| `scripts/start_mlx_server.sh` | MLX API server launcher | Glue — invokes `python -m mlx_lm.server` |
| `scripts/start_openwebui.sh` | UI orchestrator | Glue — starts backends + Open WebUI |
| `setup.sh` / `setup.ps1` | One-click setup | Glue — installs deps, downloads models |
| `scripts/build_*.sh` | Build from source | Glue — cmake invocations |

**The real core code** lives externally:
- **PrismML-Eng/llama.cpp** — custom 1-bit GEMM kernels
- **PrismML-Eng/mlx** — custom 1-bit Metal shaders
- **prism-ml/Bonsai-\*-gguf** on HuggingFace — trained model weights

---

## 5. Local Home Agent Without Internet

### Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                    HOME WIFI NETWORK (LAN)                    │
│                    No Internet Required                       │
│                                                              │
│  ┌──────────────────────────────────────┐                    │
│  │   HOST MACHINE (RPi 5 / Mini PC /   │                    │
│  │   old laptop with 8GB+ RAM)         │                    │
│  │                                      │                    │
│  │  ┌────────────────────────────────┐  │                    │
│  │  │  Bonsai 4B or 1.7B model      │  │                    │
│  │  │  via llama-server on :8080     │  │                    │
│  │  │  (OpenAI-compatible API)       │  │                    │
│  │  └──────────────┬─────────────────┘  │                    │
│  │                 │                     │                    │
│  │  ┌──────────────▼─────────────────┐  │                    │
│  │  │  Agent Framework               │  │                    │
│  │  │  (Python: LangChain / custom)  │  │                    │
│  │  │                                │  │                    │
│  │  │  Tools:                        │  │                    │
│  │  │  ├─ HTTP client (for REST)     │  │                    │
│  │  │  ├─ MQTT client (for IoT)     │  │                    │
│  │  │  ├─ Home Assistant API ────────┼──┼──── :8123 ────┐   │
│  │  │  └─ Custom device drivers      │  │               │   │
│  │  └────────────────────────────────┘  │               │   │
│  └──────────────────────────────────────┘               │   │
│                                                          │   │
│  ┌──────────────────────────────┐  ┌─────────────────┐  │   │
│  │ Smart Lights (Hue/WLED)     │  │ Home Assistant   │◄─┘   │
│  │ Smart Plugs (Tasmota/Tuya)  │  │ on :8123         │      │
│  │ Sensors (ESP32/Zigbee)      │  │ (device registry)│      │
│  │ Cameras (RTSP)              │  └─────────────────┘      │
│  │ Thermostats                 │                            │
│  └──────────────────────────────┘                            │
└──────────────────────────────────────────────────────────────┘
```

### Step-by-Step Setup

#### Step 1: Initial Setup (Requires Internet Once)

```bash
git clone https://github.com/PrismML-Eng/Bonsai-demo.git
cd Bonsai-demo
export BONSAI_MODEL=4B    # 4B balances quality vs resources
./setup.sh

# Start server bound to all interfaces for LAN access
./scripts/start_llama_server.sh --host 0.0.0.0
# Accessible at http://<your-local-ip>:8080
```

After setup, disconnect from internet. Everything runs locally.

#### Step 2: Build Agent Framework

```python
# home_agent.py
import requests, json

BONSAI_URL = "http://localhost:8080/v1/chat/completions"

TOOLS = {
    "turn_on_light": lambda room: requests.post(
        f"http://homeassistant.local:8123/api/services/light/turn_on",
        headers={"Authorization": "Bearer <token>"},
        json={"entity_id": f"light.{room}"}
    ),
    "set_thermostat": lambda temp: requests.post(
        f"http://homeassistant.local:8123/api/services/climate/set_temperature",
        headers={"Authorization": "Bearer <token>"},
        json={"entity_id": "climate.main", "temperature": temp}
    ),
}

def ask_agent(user_command):
    response = requests.post(BONSAI_URL, json={
        "model": "bonsai",
        "messages": [
            {"role": "system", "content": f"You are a home automation agent. "
             f"Available tools: {list(TOOLS.keys())}. "
             f"Respond with JSON: {{\"tool\": \"<name>\", \"args\": [<args>]}}"},
            {"role": "user", "content": user_command}
        ],
        "temperature": 0.1
    })
    action = json.loads(response.json()["choices"][0]["message"]["content"])
    return TOOLS[action["tool"]](*action["args"])
```

#### Step 3: Hardware Requirements

| Model | RAM Needed | Recommended Hardware |
|-------|-----------|---------------------|
| Bonsai-1.7B | ~2 GB | Raspberry Pi 5 (8GB) |
| Bonsai-4B | ~3 GB | Mini PC / old laptop |
| Bonsai-8B | ~2.5-10.5 GB | Desktop with GPU |

### What This Repo Provides vs What You Must Build

| Component | Provided? | Source |
|-----------|-----------|--------|
| LLM inference server | Yes | llama-server (OpenAI-compatible API) |
| Agent framework | No | Build with LangChain or custom Python |
| Device drivers | No | Use Home Assistant or MQTT |
| Voice interface | No | Add Whisper.cpp separately |
| Fine-tuning for home commands | No | Model is general-purpose |
