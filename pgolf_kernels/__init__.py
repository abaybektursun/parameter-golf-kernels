"""
parameter-golf-kernels: Custom H100-tuned kernels for Parameter Golf.

Drop-in replacements for the hot path of train_gpt.py.
All kernels tuned for: 8xH100 SXM, 11L/512d, BxT=98304 per GPU.
"""

__version__ = "0.1.0"
