"""External training API; implementation stays in the source-hashed ziwago tree."""
from importlib import import_module
import sys

sys.modules[__name__] = import_module("ziwago.cortex.external_drive_trainer")
