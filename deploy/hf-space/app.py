"""Hugging Face Space entry point for the CardioSense API (free tier, CPU-only work).

Free accounts host Gradio Spaces on ZeroGPU hardware, and ZeroGPU will not start without one @spaces.GPU function
wired to a Gradio event. CardioSense never needs a GPU (every model runs on ONNX Runtime on the CPU), so, as in
DocuMind's Space:

* the FastAPI app (api.main:app) is the host, served by uvicorn on the port Spaces expects;
* a small Gradio page at "/" lets a visitor read a demo ECG and links the API docs;
* `_zerogpu_placeholder` is the required GPU function, on a hidden button that is never clicked: no GPU quota used.

`import spaces` must come before gradio: on ZeroGPU it patches gr.mount_gradio_app. Off Spaces it is a no-op, so
`python app.py` also runs locally.
"""
import json
import logging
import os
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "ml"), str(ROOT)]
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("CARDIOSENSE_PROXY_HOPS", "1")

import spaces  # noqa: E402,I001  (must be imported before gradio)
import gradio as gr  # noqa: E402
import uvicorn  # noqa: E402

from api.main import SAMPLES, _sample_analysis, app as api, set_digitiser  # noqa: E402

# Photo reading (POST /v1/ecg/image): Open-ECG-Digitizer on the ZeroGPU GPU when assemble.py --digitiser added it.
# The model is put on "cuda" at start-up (ZeroGPU allows that outside a GPU function and moves it in on each call);
# a call that cannot get a GPU (quota used up) runs on the CPU instead, slower.
DIGITISER_DIR = ROOT / "digitiser" / "open-ecg-digitizer"
if DIGITISER_DIR.exists():
    from cardiosense_ml.vision import open_ecg_runner  # noqa: E402
    from cardiosense_ml.vision.photo import PhotoError  # noqa: E402

    RESAMPLE = int(os.environ.get("CARDIOSENSE_DIGITISER_RESAMPLE", "3000"))
    try:
        open_ecg_runner.load(DIGITISER_DIR, "cuda", RESAMPLE)
    except Exception:
        logging.exception("digitiser could not be loaded on cuda at start-up")

    @spaces.GPU(duration=60)
    def _digitise_gpu(rgb, layout_hint=None):
        return open_ecg_runner.run(rgb, DIGITISER_DIR, "cuda", RESAMPLE, layout_hint)

    def _digitise(rgb, layout_hint=None):
        try:
            return _digitise_gpu(rgb, layout_hint)
        except Exception:
            logging.exception("GPU digitisation failed; trying the CPU")
        try:
            return open_ecg_runner.run(rgb, DIGITISER_DIR, "cpu", RESAMPLE, layout_hint)
        except Exception as e:
            raise PhotoError("digitiser_failed", "The digitiser could not read this image.",
                             detail=f"{type(e).__name__}: {e}"[:300]) from None

    _digitise.name = f"open-ecg-digitizer (ZeroGPU, resample {RESAMPLE})"
    set_digitiser(_digitise)

PORT = int(os.getenv("PORT", "7860"))
BOOTED = time.time()
DEMOS = {f"{s['description']} ({s['name']})": s["name"] for s in json.loads((SAMPLES / "index.json").read_text())}


@spaces.GPU(duration=5)
def _zerogpu_placeholder() -> str:
    """Never called: ZeroGPU only requires a decorated function wired to an event."""
    return "ok"


def read_demo(choice: str):
    r = _sample_analysis(DEMOS[choice])
    d, m = r["diagnosis"], r["measurements"]
    rows = [[s["name"], s["code"], round(s["probability"], 3), s["call"] or "-"] for s in d.get("statements", [])[:10]]
    def v(key, unit):
        x = m.get(key)
        return f"{x:.0f} {unit}" if isinstance(x, (int, float)) and x == x else "not measurable"

    meas = (f"Heart rate {v('heart_rate_bpm', 'bpm')} · PR {v('pr_ms', 'ms')} · QRS {v('qrs_ms', 'ms')} · "
            f"QT {v('qt_ms', 'ms')}" if m.get("ok") else "Measurements not available for this recording.")
    head = f"**Model:** {d['model']['name']} · **status:** {d['status']}"
    notes = "\n".join(f"- {n}" for n in d.get("notes", []) + d.get("limitations", []))
    return f"{head}\n\n{meas}\n\n{notes}", rows


with gr.Blocks(title="CardioSense API") as demo:
    gr.Markdown(
        """
# CardioSense: the ECG reader that says when it can't tell
Research demonstration, **not a medical device**. Reads a 12-lead ECG (or a printout, or fewer leads), measures the
intervals with a learned wave-boundary model, and calls each of 71 PTB-XL statements *likely*, *unlikely* or
*can't tell*, with a stated per-class error guarantee, or declines with the reason.

**REST API docs:** [`/docs`](/docs) · **Model card:** [`/v1/models`](/v1/models) · **Health:** [`/health`](/health)
"""
    )
    pick = gr.Dropdown(list(DEMOS), value=next(iter(DEMOS)), label="Demo ECG (PTB-XL test fold, CC BY 4.0)")
    go = gr.Button("Read this ECG")
    summary = gr.Markdown()
    table = gr.Dataframe(headers=["Statement", "Code", "Probability", "Call"], interactive=False)
    go.click(read_demo, inputs=pick, outputs=[summary, table])
    hidden = gr.Button(visible=False)
    hidden.click(_zerogpu_placeholder, outputs=summary)

# FastAPI routes stay; the Gradio page takes "/". Spaces sets GRADIO_SSR_MODE=true, so Gradio starts a Node renderer;
# left on its default port it takes 7860 before uvicorn binds (Errno 98, every request 502), so it gets PORT + 1.
# Turning SSR off instead fails the ZeroGPU start check ("No @spaces.GPU function detected during startup").
api.router.routes = [r for r in api.router.routes if getattr(r, "path", None) != "/"]
app = gr.mount_gradio_app(api, demo, path="/", node_port=PORT + 1)

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=PORT, proxy_headers=True, forwarded_allow_ips="*", timeout_keep_alive=30)
