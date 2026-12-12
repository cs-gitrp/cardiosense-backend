"""Learned wave delineation on the 12-lead median beat.

A small 1D U-Net marks P onset, QRS onset, QRS offset and T offset on the median beat the product already builds
(beat.py), trained against GE 12SL global fiducials from PTB-XL+ (labels.py, train.py) on PTB-XL folds 1-8, with
settings chosen on fold 9 and fold 10 read once. measure_learned.py turns the boundaries into PR, QRS and QT with the
same output keys as measure.measure(), and a hybrid rule falls back to the classical value when the model is unsure.
"""
BOUNDARIES = ("p_on", "qrs_on", "qrs_off", "t_off")
SEGMENTS = ("p", "qrs", "t")
