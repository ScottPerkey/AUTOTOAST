"""Measure a Linux mesh run and its subprocesses without changing pipeline settings."""
import argparse
import json
import os
from pathlib import Path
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


def profile(command, vram_used):
    page_size = os.sysconf("SC_PAGE_SIZE")
    vram_baseline = int(vram_used.read_text())
    peak_vram = vram_baseline
    peak_group_rss = 0
    start = time.monotonic()
    with subprocess.Popen(command, start_new_session=True) as process:
        while True:
            peak_group_rss = max(peak_group_rss, group_rss_bytes(process.pid, page_size))
            peak_vram = max(peak_vram, int(vram_used.read_text()))
            pid, status, usage = os.wait4(process.pid, os.WNOHANG)
            if pid:
                process.returncode = os.waitstatus_to_exitcode(status)
                break
            time.sleep(SAMPLE_SECONDS)
    return dict(
        exit_status=process.returncode, wall_seconds=time.monotonic() - start,
        sample_interval_seconds=SAMPLE_SECONDS,
        peak_process_group_rss_sampled_bytes=peak_group_rss,
        peak_single_process_rss_bytes=usage.ru_maxrss * 1024,
        peak_rss_bytes=max(peak_group_rss, usage.ru_maxrss * 1024),
        gpu_vram_baseline_bytes=vram_baseline,
        gpu_vram_peak_used_bytes=peak_vram,
        gpu_vram_peak_above_baseline_bytes=peak_vram - vram_baseline,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vram-used", type=Path, required=True, help="AMD DRM mem_info_vram_used")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command is required")
    report = profile(command, args.vram_used)
    args.report.write_text(json.dumps(report, indent=2) + "\n")
    raise SystemExit(report["exit_status"])


if __name__ == "__main__":
    main()
