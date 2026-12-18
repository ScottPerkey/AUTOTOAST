"""Measure a Linux mesh run and its subprocesses without changing pipeline settings."""
import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import time


SAMPLE_SECONDS = 0.05


def group_rss_bytes(group, page_size):
    rss = 0
    for process in Path("/proc").iterdir():
        if not process.name.isdecimal():
            continue
        try:
            fields = (process / "stat").read_text().rsplit(") ", 1)[1].split()
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if int(fields[2]) == group:
            rss += int(fields[21]) * page_size
    return rss


def system_used_bytes():
    values = {}
    with open("/proc/meminfo") as stream:
        for line in stream:
            name, value = line.split(":", 1)
            if name in ("MemTotal", "MemAvailable"):
                values[name] = int(value.split()[0]) * 1024
    return values["MemTotal"] - values["MemAvailable"]


def profile(command, vram_used, *, max_rss_bytes=None, max_vram_bytes=None,
            max_system_used_bytes=None):
    page_size = os.sysconf("SC_PAGE_SIZE")
    vram_baseline = int(vram_used.read_text())
    peak_vram = vram_baseline
    peak_group_rss = 0
    peak_system_used = system_used_bytes()
    exceeded = None
    start = time.monotonic()
    with subprocess.Popen(command, start_new_session=True) as process:
        while True:
            peak_group_rss = max(peak_group_rss, group_rss_bytes(process.pid, page_size))
            peak_vram = max(peak_vram, int(vram_used.read_text()))
            peak_system_used = max(peak_system_used, system_used_bytes())
            pid, status, usage = os.wait4(process.pid, os.WNOHANG)
            if pid:
                process.returncode = os.waitstatus_to_exitcode(status)
                break
            if exceeded is None:
                limits = (("RSS", peak_group_rss, max_rss_bytes),
                          ("VRAM", peak_vram, max_vram_bytes),
                          ("system RAM", peak_system_used, max_system_used_bytes))
                exceeded = next((dict(resource=name, bytes=actual, limit_bytes=limit)
                                 for name, actual, limit in limits
                                 if limit is not None and actual > limit), None)
                if exceeded is not None:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            time.sleep(SAMPLE_SECONDS)
    report = dict(
        exit_status=process.returncode, wall_seconds=time.monotonic() - start,
        sample_interval_seconds=SAMPLE_SECONDS,
        peak_process_group_rss_sampled_bytes=peak_group_rss,
        peak_single_process_rss_bytes=usage.ru_maxrss * 1024,
        peak_rss_bytes=max(peak_group_rss, usage.ru_maxrss * 1024),
        peak_system_used_sampled_bytes=peak_system_used,
        gpu_vram_baseline_bytes=vram_baseline,
        gpu_vram_peak_used_bytes=peak_vram,
        gpu_vram_peak_above_baseline_bytes=peak_vram - vram_baseline,
    )
    for name, key, limit in (("RSS", "peak_rss_bytes", max_rss_bytes),
                             ("VRAM", "gpu_vram_peak_used_bytes", max_vram_bytes),
                             ("system RAM", "peak_system_used_sampled_bytes", max_system_used_bytes)):
        if exceeded is None and limit is not None and report[key] > limit:
            exceeded = dict(resource=name, bytes=report[key], limit_bytes=limit)
    if exceeded is not None:
        report["memory_limit_exceeded"] = exceeded
        if report["exit_status"] == 0:
            report["exit_status"] = 1
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vram-used", type=Path, required=True, help="AMD DRM mem_info_vram_used")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--max-rss-bytes", type=int)
    parser.add_argument("--max-vram-bytes", type=int)
    parser.add_argument("--max-system-used-bytes", type=int)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command is required")
    report = profile(command, args.vram_used, max_rss_bytes=args.max_rss_bytes,
                     max_vram_bytes=args.max_vram_bytes,
                     max_system_used_bytes=args.max_system_used_bytes)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    raise SystemExit(report["exit_status"])


if __name__ == "__main__":
    main()
