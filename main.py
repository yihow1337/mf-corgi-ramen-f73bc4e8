#!/usr/bin/env python3
"""make.fun entry: "Corgi Astronaut Slurping Ramen in Zero Gravity".

The picture is a fully procedural painting baked ahead of time by
``tools/render.py`` (Pillow + numpy) and committed to the repository as
``entry.png``.  This entry point depends on the Python 3 standard library
only: it copies that pre-rendered PNG to the competition output directory,
so the output is byte-for-byte identical on every run.

Output: ``$MAKEFUN_OUTPUT_DIR/entry.png`` (falling back to ``/output``).
"""

import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "entry.png")

PNG_SIG = b"\x89PNG\r\n\x1a\n"
MAX_BYTES = 1024 * 1024  # gate ceiling: 1 MiB


def output_dir():
    d = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    return d


def validate(data):
    """Guard the gate's contract: whole PNG, 1024x1024, <= 1 MiB."""
    if data[:8] != PNG_SIG:
        raise SystemExit("entry.png is not a valid PNG")
    if len(data) > MAX_BYTES:
        raise SystemExit("entry.png is %d bytes, over the 1 MiB limit" % len(data))
    # width/height live in the IHDR chunk right after the signature
    width, height = struct.unpack(">II", data[16:24])
    if (width, height) != (1024, 1024):
        raise SystemExit("entry.png is %dx%d, expected 1024x1024" % (width, height))
    return width, height


def main():
    out_dir = output_dir()
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, "entry.png")

    with open(SRC, "rb") as f:
        data = f.read()
    width, height = validate(data)
    with open(dst, "wb") as f:
        f.write(data)

    print("wrote %s (%dx%d, %d bytes)" % (dst, width, height, len(data)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
