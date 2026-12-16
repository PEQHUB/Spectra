"""Logs the GPU's power draw, limits and SM clock once a second until killed, each line
flushed (nvidia-smi -f loses what it buffered when killed). bench.ps1 runs it
beside a bench: under the power limit a frame's cost is its energy, and a
pass's time moves with the clock.

usage: python tools/gpu-power-log.py <power.csv>
"""
import ctypes
import datetime
import sys
import time

NVML_CLOCK_SM = 1
SW_POWER_CAP = 0x4

nvml = ctypes.WinDLL("nvml.dll")
if nvml.nvmlInit_v2() != 0:
    sys.exit("nvmlInit failed")
device = ctypes.c_void_p()
if nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(device)) != 0:
    sys.exit("no GPU 0")

def limit_watts(query):
    # NVML Device Queries returns unsigned milliwatts. An unsupported
    # limiter must stay distinguishable from a measured zero.
    value = ctypes.c_uint()
    if query is None or query(device, ctypes.byref(value)) != 0:
        return ""
    return f"{value.value / 1000.0:.1f}"


requested = getattr(nvml, "nvmlDeviceGetPowerManagementLimit", None)
enforced = getattr(nvml, "nvmlDeviceGetEnforcedPowerLimit", None)

with open(sys.argv[1], "w", buffering=1, encoding="ascii", newline="\n") as out:
    out.write("timestamp,watts,smClockMHz,swPowerCap,requestedLimitWatts,enforcedLimitWatts\n")
    while True:
        milliwatts = ctypes.c_uint(0)
        clock = ctypes.c_uint(0)
        reasons = ctypes.c_ulonglong(0)
        nvml.nvmlDeviceGetPowerUsage(device, ctypes.byref(milliwatts))
        nvml.nvmlDeviceGetClockInfo(device, NVML_CLOCK_SM, ctypes.byref(clock))
        nvml.nvmlDeviceGetCurrentClocksThrottleReasons(device, ctypes.byref(reasons))
        now = datetime.datetime.now().strftime("%Y/%m/%d %H:%M:%S")
        capped = 1 if reasons.value & SW_POWER_CAP else 0
        out.write(f"{now},{milliwatts.value / 1000.0:.1f},{clock.value},{capped},"
                  f"{limit_watts(requested)},{limit_watts(enforced)}\n")
        time.sleep(1.0)
