"""Shared gimbal drivers available to Jetson and Raspberry Pi components."""

def __getattr__(name):
    if name in __all__:
        from importlib import import_module
        value = getattr(import_module('common.gimbal.mks_servo42_rs485'), name)
        globals()[name] = value
        return value
    raise AttributeError(name)

__all__ = [
    "GimbalInterface",
    "GimbalSample",
    "MksServo42Axis",
    "PitchAxisGroup",
    "RS485Bus",
]
