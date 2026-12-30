#!/usr/bin/env python3
"""NVDEC decode throughput for N simultaneous 1080p H.264 streams (runs inside the ForkSafe container).

Each stream is its own GStreamer pipeline
    filesrc ! qtdemux ! h264parse ! nvv4l2decoder [! nvvidconv ! RGBA WxH (NVMM)] ! fakesink
and a buffer probe on the sink counts decoded frames. Files loop (flushing seek on EOS) so long windows work.
Modes: --sync 0 (as fast as possible: capacity) or --sync 1 (paced at the stream frame rate: real-time load).
Prints one JSON line with per-stream and aggregate FPS measured after a warm-up period.
"""

from __future__ import annotations

import argparse
import json
import threading
import time

import gi

gi.require_version("Gst", "1.0")
from gi.repository import GLib, Gst  # noqa: E402

CAMERAS = ["Camera"] + [f"Camera_{i:02d}" for i in range(1, 13)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="/data/Warehouse_015/videos")
    ap.add_argument("--streams", type=int, default=1)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--warmup", type=float, default=5.0)
    ap.add_argument("--sync", type=int, default=0)
    ap.add_argument("--vic", default="", help="e.g. 960x544: add nvvidconv scaling to RGBA in NVMM")
    args = ap.parse_args()
    Gst.init(None)
    lock = threading.Lock()
    counts = [0] * args.streams
    loops = [0] * args.streams
    pipes = []
    for i in range(args.streams):
        cam = CAMERAS[i % len(CAMERAS)]
        conv = ""
        if args.vic:
            w, h = args.vic.split("x")
            conv = f"nvvidconv ! video/x-raw(memory:NVMM),format=RGBA,width={w},height={h} ! "
        desc = (
            f"filesrc location={args.videos}/{cam}.mp4 ! qtdemux ! h264parse ! nvv4l2decoder ! {conv}"
            f"fakesink name=sink sync={'true' if args.sync else 'false'} async=false"
        )
        p = Gst.parse_launch(desc)
        pad = p.get_by_name("sink").get_static_pad("sink")

        def probe(_pad, _info, k=i):
            with lock:
                counts[k] += 1
            return Gst.PadProbeReturn.OK

        pad.add_probe(Gst.PadProbeType.BUFFER, probe)
        bus = p.get_bus()
        bus.add_signal_watch()

        def on_msg(_bus, msg, pipe=p, k=i):
            if msg.type == Gst.MessageType.EOS:
                loops[k] += 1
                pipe.seek_simple(Gst.Format.TIME, Gst.SeekFlags.FLUSH | Gst.SeekFlags.KEY_UNIT, 0)
            elif msg.type == Gst.MessageType.ERROR:
                err, dbg = msg.parse_error()
                raise SystemExit(f"stream {k}: {err} {dbg}")

        bus.connect("message", on_msg)
        pipes.append(p)
    loop = GLib.MainLoop()
    snap = {}

    def take(name):
        with lock:
            snap[name] = (time.monotonic(), list(counts))
        return False

    def stop():
        take("end")
        loop.quit()
        return False

    for p in pipes:
        p.set_state(Gst.State.PLAYING)
    GLib.timeout_add(int(args.warmup * 1000), take, "start")
    GLib.timeout_add(int((args.warmup + args.seconds) * 1000), stop)
    loop.run()
    for p in pipes:
        p.set_state(Gst.State.NULL)
    (t0, c0), (t1, c1) = snap["start"], snap["end"]
    dt = t1 - t0
    fps = [(b - a) / dt for a, b in zip(c0, c1)]
    print(
        json.dumps(
            {
                "streams": args.streams,
                "sync": args.sync,
                "vic": args.vic,
                "window_s": round(dt, 3),
                "per_stream_fps": [round(f, 2) for f in fps],
                "aggregate_fps": round(sum(fps), 2),
                "min_stream_fps": round(min(fps), 2),
                "loops": loops,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
