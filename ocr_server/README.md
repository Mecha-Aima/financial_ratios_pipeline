# Chandra OCR server on Modal

The OCR step of the pipeline: [Chandra OCR 2](https://huggingface.co/datalab-to/chandra-ocr-2)
served with vLLM on Modal, behind an OpenAI-compatible `/v1/chat/completions` endpoint.
`ocr/parse.py` calls it page by page; `inference.py` here is the standalone batch client.

## `app.py`: the server

- Modal app `pdf-ocr-server`, class `VLLMServer`, one A100-40GB, up to 16 requests at once.
- vLLM with chunked prefill, prefix caching and a 16k context; the model is served as `chandra`.
- Fast cold starts: the container starts vLLM, warms up the CUDA graphs, puts vLLM to sleep
  (weights offloaded to CPU) and is captured as a memory + GPU snapshot. Each cold start restores
  the snapshot and wakes vLLM instead of loading the model again.
- Scales to zero one minute after the last request.

Deploy:

```bash
modal secret create huggingface-secret HF_TOKEN=hf_...   # once
modal deploy ocr_server/app.py
```

The endpoint is `https://<workspace>--pdf-ocr-server-vllmserver-serve.modal.run`; put it in
`CHANDRA_MODAL_ENDPOINT` in `.env`.

## `inference.py`: batch client

Renders every page of a PDF at 200 DPI, waits for the server to be healthy (timing the cold
start), sends up to 16 pages concurrently, writes `output.md` and saves throughput metrics to
`metrics/`.

```bash
python ocr_server/inference.py path/to/report.pdf
```
