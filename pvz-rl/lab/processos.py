"""Memória RAM (RSS) deste processo, em MB, sem dependências: Windows (ctypes), Linux e macOS."""
import sys

if sys.platform == "win32":
    import ctypes
    from ctypes import wintypes

    _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _psapi = ctypes.WinDLL("psapi", use_last_error=True)

    class _Memoria(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]

    _k32.GetCurrentProcess.restype = wintypes.HANDLE
    _psapi.GetProcessMemoryInfo.argtypes = (wintypes.HANDLE, ctypes.POINTER(_Memoria), wintypes.DWORD)

    def rss_mb(pico=False):
        """Working set (≈ RSS) em MB; pico=True dá o máximo até agora."""
        m = _Memoria()
        m.cb = ctypes.sizeof(m)
        if not _psapi.GetProcessMemoryInfo(_k32.GetCurrentProcess(), ctypes.byref(m), m.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return round((m.PeakWorkingSetSize if pico else m.WorkingSetSize) / 2 ** 20, 1)

else:
    import os
    import resource

    def rss_mb(pico=False):
        """RSS em MB; pico=True dá o máximo até agora. No macOS só há o pico, usado nos dois casos."""
        if not pico and sys.platform == "linux":
            with open("/proc/self/statm") as f:
                return round(int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2 ** 20, 1)
        maximo = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss      # bytes no macOS, KB no Linux
        return round(maximo / (2 ** 20 if sys.platform == "darwin" else 2 ** 10), 1)
