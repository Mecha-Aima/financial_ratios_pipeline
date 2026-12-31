import socket
import subprocess
import time
import requests
import modal


MODEL_NAME  = "datalab-to/chandra-ocr-2"
SERVED_NAME = "chandra"
VLLM_PORT   = 8000
N_GPU       = 1
MINUTES     = 60

def download_weights():
    from huggingface_hub import snapshot_download
    snapshot_download(MODEL_NAME)


vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12"
    )
    .entrypoint([])
    .apt_install(
        "poppler-utils",
        "libgl1",
        "libglib2.0-0",
    )
    .uv_pip_install(
        "vllm",
        "huggingface_hub[hf_transfer]",
        "pillow",
        "pymupdf",
        "fastapi",
        "uvicorn",
        "requests",
    )
    .env({
        "HF_XET_HIGH_PERFORMANCE": "1",
        "VLLM_LOG_STATS_INTERVAL": "5",
        "VLLM_SERVER_DEV_MODE": "1",   # required to register /sleep and /wake_up routes
        "VLLM_HOST_IP": "127.0.0.1",
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
        "HF_HOME": "/root/.cache/huggingface",
        "TRITON_CACHE_DIR": "/root/.cache/triton",
    })
    .run_function(download_weights, secrets=[modal.Secret.from_name("huggingface-secret")])
)


app = modal.App("pdf-ocr-server", image=vllm_image)

@app.cls(
    gpu="A100-40GB",
    secrets=[modal.Secret.from_name("huggingface-secret")],
    scaledown_window=1 * MINUTES,
    timeout=15 * MINUTES,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
@modal.concurrent(max_inputs=16)

class VLLMServer:
    @modal.enter(snap=True)
    def load(self):
        """Start vLLM, wait for readiness, run warmup, then sleep for snapshot."""
        cmd = [
            "vllm", "serve",
            MODEL_NAME,
            "--served-model-name", SERVED_NAME,
            "--max-model-len", "16384",
            "--host", "0.0.0.0",
            "--port", str(VLLM_PORT),
            "--tensor-parallel-size", str(N_GPU),
            "--enable-chunked-prefill",
            "--max-num-batched-tokens", "8192",
            "--max-num-seqs", "16",
            "--max-cudagraph-capture-size", "16",
            "--gpu-memory-utilization", "0.92",
            "--enable-sleep-mode",
            "--enable-prefix-caching",

        ]
        self.process = subprocess.Popen(cmd)
        self._wait_for_ready()
        self._warmup()
        self._sleep()

    @modal.enter(snap=False)
    def wake_up(self):
        """Restore vLLM from sleep after snapshot is loaded — runs on every cold start."""
        resp = requests.post(f"http://localhost:{VLLM_PORT}/wake_up", timeout=60)
        resp.raise_for_status()

    @modal.web_server(port=VLLM_PORT, startup_timeout=15 * MINUTES)
    def serve(self):
        pass

    @modal.exit()
    def stop_server(self):
        self.process.terminate()

    def _wait_for_ready(self, timeout: int = 9 * MINUTES):
        deadline = time.time() + timeout
        while True:
            if time.time() >= deadline:
                raise RuntimeError("vLLM did not open its port in time.")
            if self.process.poll() is not None:
                raise RuntimeError(f"vLLM exited (returncode={self.process.returncode})")
            try:
                socket.create_connection(("localhost", VLLM_PORT), timeout=1).close()
                break
            except OSError:
                pass
        while True:
            if time.time() >= deadline:
                raise RuntimeError("vLLM did not pass health check in time.")
            if self.process.poll() is not None:
                raise RuntimeError(f"vLLM exited (returncode={self.process.returncode})")
            try:
                if requests.get(f"http://localhost:{VLLM_PORT}/health", timeout=5).status_code == 200:
                    return
            except requests.exceptions.RequestException:
                pass

    def _warmup(self):
        """Send small requests to trigger CUDA graph capture before snapshotting."""
        payload = {
            "model": SERVED_NAME,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
        }
        for _ in range(3):
            requests.post(
                f"http://localhost:{VLLM_PORT}/v1/chat/completions",
                json=payload,
                timeout=60,
            )

    def _sleep(self):
        """Put vLLM into sleep mode (level 1: weights offloaded to CPU RAM)."""
        resp = requests.post(
            f"http://localhost:{VLLM_PORT}/sleep",
            json={"level": 1},
            timeout=60,
        )
        resp.raise_for_status()


@app.local_entrypoint()
def main():
    print("Run `modal deploy app.py` to create a persistent endpoint.")