#!/usr/bin/env python3
"""Actual native acquisition runner with read-only all-tick observation."""
import run_native as engine
import full_wave_physical as physical
if __name__=="__main__":
    engine.train_wave=physical.train_wave
    engine.main()
