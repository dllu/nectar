#!/usr/bin/env python
"""Compatibility entry point for scripts using the former preview name."""

import sys

import postprocess

if __name__ == "__main__":
    postprocess.main()
else:
    # Share globals (including diagnostic flags) with the canonical module.
    sys.modules[__name__] = postprocess
