"""The classical reader (gradient-boosted trees on our own measurements) and the council of readers.

features.py  the measurements, computed by the same code for training and for a visitor's upload
trees.py     the trees as plain arrays: ONNX export and exact Shapley contributions, numpy only
train.py     training (LightGBM), calibration, calls; runs on Kaggle, never on the server
reader.py    the served reader: a checked bundle, calls and reasons in words
council.py   how the three readers are compared, and what their agreement was worth on PTB-XL fold 10

Pre-registered rules: the docstring of kaggle/job_classical_reader.py.
"""
