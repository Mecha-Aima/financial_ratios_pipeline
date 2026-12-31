import sys
from pathlib import Path
from PIL import Image
import time
import fitz
import json
import base64
import io
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
import requests


MODAL_ENDPOINT = "https://mecha-aima--pdf-ocr-server-vllmserver-serve.modal.run"
SERVED_MODEL_NAME = "chandra"
PDF_PATH = "pdfs/Apple_Q2_earnings.pdf"
METRICS_DIR = Path("metrics")
MAX_CONCURRENT_REQUESTS = 16          # matches --max-num-seqs in app.py
MAX_COMPLETION_TOKENS = 4096
OCR_PROMPT = "Extract the text and layout from this document page as Markdown, keeping all tables formatted."


class MetricsCollector:
    def __init__(self):
        self.metrics = {
            "timestamp": datetime.now().isoformat(),
            "cold_start_time_seconds": 0.0,
            "pages": [],
            "summary": {},
        }
        self.cold_start_time = 0.0
        self.total_inference_time = 0
        self.total_pages = 0
        self.total_tokens_generated = 0

    def record_cold_start(self, duration: float):
        self.cold_start_time = duration
        self.metrics["cold_start_time_seconds"] = duration

    def record_run(self, num_pages: int, duration: float, total_tokens: int):
        self.total_pages = num_pages
        self.total_inference_time = duration
        self.total_tokens_generated = total_tokens
        self.metrics["pages"] = {
            "count": num_pages,
            "inference_time_seconds": duration,
            "pages_per_second": num_pages / duration if duration > 0 else 0,
            "tokens_generated": total_tokens,
            "tokens_per_second": total_tokens / duration if duration > 0 else 0,
        }

    def finalize(self):
        total_time = self.cold_start_time + self.total_inference_time
        self.metrics["summary"] = {
            "cold_start_time_seconds": self.cold_start_time,
            "total_pages": self.total_pages,
            "total_inference_time_seconds": self.total_inference_time,
            "total_time_seconds": total_time,
            "throughput": {
                "pages_per_second": self.total_pages / self.total_inference_time if self.total_inference_time > 0 else 0,
                "tokens_per_second": self.total_tokens_generated / self.total_inference_time if self.total_inference_time > 0 else 0,
            },
            "estimated_tokens": self.total_tokens_generated,
            "cost_estimate": {
                "compute_minutes": total_time / 60,
                "usd": (total_time / 60) * 0.50,
            },
        }

    def save(self):
        METRICS_DIR.mkdir(parents=True, exist_ok=True)
        filepath = METRICS_DIR / f"pass_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(filepath, "w") as f:
            json.dump(self.metrics, f, indent=2)
        print(f"Metrics saved to {filepath}")


def pdf_page_to_pil(doc, page_num: int) -> Image.Image:
    page = doc[page_num - 1]
    mat = fitz.Matrix(200 / 72, 200 / 72)
    pix = page.get_pixmap(matrix=mat)
    return Image.frombytes("RGB", [pix.width, pix.height], pix.samples)


def encode_image_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def transcribe_page(image: Image.Image) -> tuple[str, int]:
    payload = {
        "model": SERVED_MODEL_NAME,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": OCR_PROMPT},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/png;base64,{encode_image_base64(image)}"},
                },
            ],
        }],
        "max_completion_tokens": MAX_COMPLETION_TOKENS,
    }
    response = requests.post(
        f"{MODAL_ENDPOINT}/v1/chat/completions",
        json=payload,
        timeout=300,
    )
    response.raise_for_status()
    data = response.json()
    return data["choices"][0]["message"]["content"], data["usage"]["completion_tokens"]


def wait_for_server() -> float:
    """
    Block until /health returns 200. Returns cold start duration in seconds
    (0.0 if the server was already warm).
    Retries indefinitely — Modal cold starts can exceed a single 300s timeout.
    """
    print("Waiting for Modal endpoint to be ready...")
    t_start = time.perf_counter()

    while True:
        try:
            response = requests.get(f"{MODAL_ENDPOINT}/health", timeout=300)
            response.raise_for_status()
            duration = time.perf_counter() - t_start
            if duration >= 2.0:
                print(f"Cold start complete in {duration:.2f}s.")
                return duration
            else:
                print(f"Server already warm (responded in {duration:.2f}s).")
                return 0.0
        except requests.exceptions.Timeout:
            print("Health check timed out, container still starting — retrying...")
        except requests.exceptions.RequestException as e:
            print(f"Health check failed ({e}), retrying in 5s...")
            time.sleep(5)


def extract_pdf_to_markdown(pdf_path: str) -> str:
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    print(f"Total pages: {total_pages}")

    collector = MetricsCollector()
    images = [pdf_page_to_pil(doc, i) for i in range(1, total_pages + 1)]
    doc.close()

    collector.record_cold_start(wait_for_server())

    print(f"Sending {total_pages} pages concurrently to vLLM ...")
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=min(total_pages, MAX_CONCURRENT_REQUESTS)) as executor:
        results = list(executor.map(transcribe_page, images))
    elapsed = time.perf_counter() - t0
    print(f"Inference complete in {elapsed:.2f}s ({total_pages / elapsed:.2f} pages/s)")

    total_tokens = sum(tokens for _, tokens in results)
    collector.record_run(total_pages, elapsed, total_tokens)
    collector.finalize()
    collector.save()

    return "\n".join(
        f"\n\n---\n<!-- Page {i + 1} -->\n\n{markdown}"
        for i, (markdown, _) in enumerate(results)
    )


if __name__ == "__main__":
    output = extract_pdf_to_markdown(sys.argv[1] if len(sys.argv) > 1 else PDF_PATH)
    with open("output.md", "w", encoding="utf-8") as f:
        f.write(output)