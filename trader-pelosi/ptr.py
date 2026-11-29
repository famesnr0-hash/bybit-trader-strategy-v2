#!/usr/bin/env python3
"""Shim wrapper redirecting legacy trader-pelosi to Bybit Sentiment Tracker."""

import os
import sys

# Forward to sentiment.py
dir_path = os.path.dirname(os.path.abspath(__file__))
sentiment_script = os.path.join(dir_path, "sentiment.py")

if __name__ == "__main__":
    import runpy
    runpy.run_path(sentiment_script, run_name="__main__")
