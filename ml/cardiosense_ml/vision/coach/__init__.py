"""Camera coach (feature 2, plan B3.2): predict from a small camera frame how well a photo of a paper ECG would be read.

- `layouts.py`: the page layouts, which lead sits where, and when each lead is printed.
- `page.py`: draws a page (known signal, known lead positions) in the look of several machines.
- `camera.py`: damages it the way paper, light, hands and phones do, with every amount recorded.
- `frames.py`: the model's two small inputs, defined once and repeated in the browser (src/lib/coach/frames.ts).
- `labels.py`: what the pinned digitiser really gets on an image, per lead (Challenge SNR).
- `net.py`: the network, its loss, its ONNX export. `study.py`: the pre-registered analysis.

The pre-registration is the docstring of `ml/kaggle/job_coach_train.py`.
"""
