"""Row server for the board's WiFi test and the networked firmware (LAN, no compute: it only copies rows).
Protocol: request = u8 op, u8 layer, u16 n, then payload. op 1: n u32 expert ids -> n x 132-byte rows from
bank layer (layer index 0..3 = fetch layers 1..4). op 2: echo n bytes. op 3: send n KB of zeros.
UDP on port+1 (one-request firmware): request u8 op=4, u8 layer, u16 n, u16 seq, u16 first, n u32 ids; reply
datagrams of up to 10 rows: u16 seq, u8 layer, u8 0, u16 first+c, u16 cnt, cnt x 132 bytes."""
import socket, struct, sys, threading, os
HERE = os.path.dirname(os.path.abspath(__file__))
# ROWBITS=4: serve the 4-bit banks (68-byte records, written by fw_export.py with FW_ROWS4=1 FW_BANK4_DIR=web/rowsrv)
B4 = os.environ.get("ROWBITS") == "4"
BANKDIR = os.environ.get("BANKDIR", os.path.join(HERE, "web", "rowsrv"))  # timing runs: banks of an untrained model
banks = [open(os.path.join(BANKDIR, f"bank4_l{l}.bin" if B4 else f"bank_l{l}.bin"), "rb").read() if os.path.exists(os.path.join(BANKDIR, f"bank4_l{l}.bin" if B4 else f"bank_l{l}.bin")) else b"" for l in range(1, 17)]
# record size from the bank files (65,536 experts each): 68 / 132 bytes at dim 64 (4 / 8-bit), dim + 4 at 4-bit in general
R = next((len(b) // 65536 for b in banks if b), 68 if B4 else 132)
assert all(len(b) in (0, R * 65536) for b in banks), "banks of different record sizes"

def rd(c, n):
    b = bytearray()
    while len(b) < n:
        k = c.recv(n - len(b))
        if not k: raise ConnectionError
        b += k
    return bytes(b)

def serve(c, addr):
    c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    print("client", addr, flush=True)
    try:
        while True:
            op, layer, n = struct.unpack("<BBH", rd(c, 4))
            if op == 1:
                ids = struct.unpack(f"<{n}I", rd(c, 4 * n)); bk = banks[layer]
                c.sendall(b"".join(bk[i * R:(i + 1) * R] for i in ids))
            elif op == 2:
                c.sendall(rd(c, n))
            elif op == 3:
                z = bytes(65536)
                for _ in range(n * 1024 // 65536): c.sendall(z)
    except (ConnectionError, OSError) as e:
        print("closed", addr, repr(e), flush=True)
    except Exception as e:
        print("server error", addr, repr(e), flush=True); c.close()

CH = 1320 // R  # rows per datagram, same rule as the firmware
PACE = float(os.environ.get("UDP_PACE_US", "0")) / 1e6  # gap between reply datagrams (the board drops bursts)
import time
def udp_loop(port):
    u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    u.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 1 << 20)
    u.bind(("0.0.0.0", port))
    while True:
        p, a = u.recvfrom(2048)
        if len(p) < 8 or p[0] != 4: continue
        _, layer, n, seq, first = struct.unpack("<BBHHH", p[:8])
        if len(p) != 8 + 4 * n or layer > 15 or not banks[layer]: continue
        ids = struct.unpack(f"<{n}I", p[8:]); bk = banks[layer]
        for c in range(0, n, CH):
            if PACE and c:
                t = time.perf_counter() + PACE
                while time.perf_counter() < t: pass
            part = ids[c:c + CH]
            u.sendto(struct.pack("<HBBHH", seq, layer, 0, first + c, len(part)) + b"".join(bk[i * R:(i + 1) * R] for i in part), a)

PORT = int(sys.argv[1]) if len(sys.argv) > 1 else 9500
threading.Thread(target=udp_loop, args=(PORT + 1,), daemon=True).start()
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("0.0.0.0", PORT)); s.listen(4)
print(f"row server on TCP :{PORT} and UDP :{PORT + 1}, banks", [len(b) // R for b in banks], flush=True)
while True:
    c, a = s.accept(); threading.Thread(target=serve, args=(c, a), daemon=True).start()
