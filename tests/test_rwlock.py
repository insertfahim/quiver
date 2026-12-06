import threading
import time

from quiver.rwlock import RWLock


def test_readers_share_the_lock() -> None:
    lock = RWLock()
    inside = 0
    peak = 0
    guard = threading.Lock()
    barrier = threading.Barrier(4)

    def reader() -> None:
        nonlocal inside, peak
        with lock.read():
            with guard:
                inside += 1
                peak = max(peak, inside)
            barrier.wait(timeout=5)  # all four must be inside at once
            with guard:
                inside -= 1

    threads = [threading.Thread(target=reader) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert peak == 4


def test_writer_is_exclusive_and_preferred() -> None:
    lock = RWLock()
    events: list[str] = []
    reader_in = threading.Event()

    def long_reader() -> None:
        with lock.read():
            reader_in.set()
            time.sleep(0.1)
            events.append("r1-done")

    def writer() -> None:
        with lock.write():
            events.append("w")

    def late_reader() -> None:
        with lock.read():
            events.append("r2")

    t1 = threading.Thread(target=long_reader)
    t1.start()
    reader_in.wait(timeout=5)
    tw = threading.Thread(target=writer)
    tw.start()
    time.sleep(0.02)  # writer is now waiting
    t2 = threading.Thread(target=late_reader)
    t2.start()
    for t in (t1, tw, t2):
        t.join(timeout=5)
    assert events == ["r1-done", "w", "r2"]
