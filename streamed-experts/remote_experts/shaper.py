"""A shared network link between the client and nginx.

nginx's own limit_rate is per connection and lets short responses through
faster than the set rate (a 3.1 MB file at limit_rate 100 Mbit/s arrived at
37 MB/s, 3x the limit), so it cannot stand in for a phone's link. This proxy
does: every byte sent to any client passes through ONE byte budget of
--mbit megabits per second, so parallel downloads share the rate, and every
chunk in either direction is held for --delay-ms milliseconds (one way), so
a request costs one round trip of 2 x delay before its first byte arrives.

    .venv/bin/python remote_experts/shaper.py --mbit 100 --delay-ms 0
"""
import argparse
import asyncio
import time


class Link:
    """Downstream link: chunks are sent one after another at `rate` bytes/s."""

    def __init__(self, rate):
        self.rate = rate
        self.free_at = 0.0
        self.sent = 0

    def reserve(self, n):
        start = max(time.monotonic(), self.free_at)
        self.free_at = start + n / self.rate
        self.sent += n
        return self.free_at


async def deliver(queue, writer):
    """Write each chunk when it is due; None ends the stream."""
    while True:
        item = await queue.get()
        if item is None:
            break
        due, data = item
        wait = due - time.monotonic()
        if wait > 0:
            await asyncio.sleep(wait)
        writer.write(data)
        await writer.drain()
    writer.close()


async def pump(reader, queue, link, delay, chunk):
    """Read from one side and queue chunks for the other side.

    With a link (downstream), pacing happens here: a chunk occupies the link
    for n / rate seconds, so the next read waits until the link is free. The
    one-way delay is added on top, so it never slows the transfer rate."""
    try:
        while True:
            data = await reader.read(chunk)
            if not data:
                break
            if link is None:
                await queue.put((time.monotonic() + delay, data))
                continue
            done = link.reserve(len(data))
            await queue.put((done + delay, data))
            # read the next chunk while this one is still on the link, so
            # wake-up lateness of the sleep never leaves the link idle
            wait = done - len(data) / link.rate - time.monotonic()
            if wait > 0:
                await asyncio.sleep(wait)
    finally:
        await queue.put(None)


async def handle(c_reader, c_writer, a, link):
    u_reader, u_writer = await asyncio.open_connection(a.up_host, a.up_port)
    up_q, down_q = asyncio.Queue(), asyncio.Queue()
    await asyncio.gather(
        pump(c_reader, up_q, None, a.delay_ms / 1000, a.chunk),
        deliver(up_q, u_writer),
        pump(u_reader, down_q, link, a.delay_ms / 1000, a.chunk),
        deliver(down_q, c_writer),
        return_exceptions=True)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mbit", type=float, default=100.0)
    ap.add_argument("--delay-ms", type=float, default=0.0)
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--up-host", default="127.0.0.1")
    ap.add_argument("--up-port", type=int, default=8088)
    ap.add_argument("--chunk", type=int, default=16384)
    a = ap.parse_args()
    link = Link(a.mbit * 1e6 / 8)
    server = await asyncio.start_server(
        lambda r, w: handle(r, w, a, link), "127.0.0.1", a.port)
    print(f"link {a.mbit} Mbit/s, one-way delay {a.delay_ms} ms, "
          f"127.0.0.1:{a.port} -> {a.up_host}:{a.up_port}", flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    asyncio.run(main())
