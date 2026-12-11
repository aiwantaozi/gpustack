"""Parent liveness checks for post-training subprocesses."""

import os


def parent_is_alive(parent_pid: int) -> bool:
    """Report whether the process that started this child is still alive."""
    if os.name != "nt":
        return os.getppid() == parent_pid

    # Windows does not change getppid() when the parent exits.
    from ctypes import WinDLL, wintypes

    kernel = WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel.OpenProcess.restype = wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel.WaitForSingleObject.restype = wintypes.DWORD
    kernel.CloseHandle.argtypes = (wintypes.HANDLE,)
    process = kernel.OpenProcess(0x00100000, False, parent_pid)  # SYNCHRONIZE
    if not process:
        return False
    try:
        return kernel.WaitForSingleObject(process, 0) == 0x102  # WAIT_TIMEOUT
    finally:
        kernel.CloseHandle(process)
