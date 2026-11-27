"""Hold an OS-backed lock on Unix or Windows; process exit releases it."""
import os

def acquire(path):
    handle = open(path, 'a+b')
    if os.name == 'nt':
        import msvcrt
        handle.seek(0)
        if not handle.read(1):
            handle.write(b'0'); handle.flush()
        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
    else:
        import fcntl
        fcntl.flock(handle, fcntl.LOCK_EX)
    return handle
