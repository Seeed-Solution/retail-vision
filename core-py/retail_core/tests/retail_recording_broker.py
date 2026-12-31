"""Byte-recording MQTT 3.1.1 test broker for the retail wire goldens.

vision_base's FakeBroker stores parsed fields; the retail goldens need the
exact bytes of every packet a client sends (CONNECT flags and will, PUBLISH
header byte, topic, payload). This broker records each complete packet as
raw bytes, answers CONNECT with CONNACK(0) and PINGREQ with PINGRESP, and can
be stopped and restarted on the same port to simulate a broker outage.

``events`` additionally records ``(conn, "EOF")`` when a connection ends
without DISCONNECT, so tests can replay retained/will semantics.
``stall = True`` makes every connection stop reading (a hung broker or a
dead network path with an open TCP window that fills up).
"""
from __future__ import annotations

import socket
import threading
import time

__all__ = ["RecordingBroker", "packet_type"]


def packet_type(raw: bytes) -> int:
    return raw[0] >> 4


def _split(buf: bytearray):
    """Pop one complete packet off ``buf`` or return None."""
    if len(buf) < 2:
        return None
    mult, length, i = 1, 0, 1
    while True:
        if i >= len(buf):
            return None
        d = buf[i]
        length += (d & 0x7F) * mult
        mult *= 128
        i += 1
        if not d & 0x80:
            break
    if len(buf) < i + length:
        return None
    raw = bytes(buf[:i + length])
    del buf[:i + length]
    return raw


def _body(raw: bytes) -> bytes:
    i = 1
    while raw[i] & 0x80:
        i += 1
    return raw[i + 1:]


def _parse_publish(raw: bytes):
    body = _body(raw)
    tlen = int.from_bytes(body[:2], "big")
    pos = 2 + tlen + (2 if (raw[0] >> 1) & 3 else 0)
    return body[2:2 + tlen].decode(), body[pos:], bool(raw[0] & 1)


def _parse_will(raw: bytes):
    """(topic, payload, retain) of a CONNECT's will, or None."""
    body = _body(raw)
    pos = 2 + int.from_bytes(body[:2], "big") + 1
    flags = body[pos]
    pos += 3
    clen = int.from_bytes(body[pos:pos + 2], "big")
    pos += 2 + clen
    if not flags & 0x04:
        return None
    tlen = int.from_bytes(body[pos:pos + 2], "big")
    topic = body[pos + 2:pos + 2 + tlen].decode()
    pos += 2 + tlen
    plen = int.from_bytes(body[pos:pos + 2], "big")
    return topic, body[pos + 2:pos + 2 + plen], bool(flags & 0x20)


class RecordingBroker:
    def __init__(self, host: str = "127.0.0.1"):
        self.host = host
        self.port = 0
        self.packets: list[tuple[int, bytes]] = []   # (connection index, raw)
        self.events: list[tuple[int, object]] = []   # packets + (idx, "EOF")
        self.stall = False
        self._cv = threading.Condition()
        self._srv = None
        self._conns: list[socket.socket] = []
        self._next_conn = 0
        self._stop = threading.Event()
        self._thread = None

    # ------------------------------------------------------------ lifecycle
    def start(self) -> "RecordingBroker":
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(8)
        srv.settimeout(0.1)
        self.port = srv.getsockname()[1]
        self._srv = srv
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._accept, args=(srv, self._stop),
                                        daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        """Close the listener and every client connection (broker outage)."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2.0)
        if self._srv is not None:
            self._srv.close()
            self._srv = None
        with self._cv:
            conns, self._conns = self._conns, []
        for c in conns:
            try:
                c.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            c.close()

    # ----------------------------------------------------------------- serve
    def _accept(self, srv, stop):
        while not stop.is_set():
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            with self._cv:
                idx = self._next_conn
                self._next_conn += 1
                self._conns.append(conn)
            threading.Thread(target=self._serve, args=(conn, idx), daemon=True).start()

    def _serve(self, conn, idx):
        buf = bytearray()
        clean = False
        try:
            while True:
                if self.stall:
                    time.sleep(0.02)
                    continue
                chunk = conn.recv(65536)
                if not chunk:
                    return
                buf.extend(chunk)
                while (raw := _split(buf)) is not None:
                    with self._cv:
                        self.packets.append((idx, raw))
                        self.events.append((idx, raw))
                        self._cv.notify_all()
                    kind = packet_type(raw)
                    if kind == 1:
                        conn.sendall(b"\x20\x02\x00\x00")
                    elif kind == 12:
                        conn.sendall(b"\xd0\x00")
                    elif kind == 14:
                        clean = True
                        return
        except OSError:
            return
        finally:
            if not clean:
                with self._cv:
                    self.events.append((idx, "EOF"))
                    self._cv.notify_all()
            try:
                conn.close()
            except OSError:
                pass

    # -------------------------------------------------------------- test API
    def wait_for(self, predicate, timeout_s: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout_s
        with self._cv:
            while not predicate(list(self.packets)):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._cv.wait(remaining)
        return True

    def retained(self, topic: str):
        """Retained payload for ``topic`` after replaying retained PUBLISHes
        and wills of connections that ended without DISCONNECT."""
        wills, value = {}, None
        with self._cv:
            events = list(self.events)
        for idx, item in events:
            if item == "EOF":
                will = wills.get(idx)
                if will and will[0] == topic and will[2]:
                    value = will[1]
                continue
            kind = packet_type(item)
            if kind == 1:
                wills[idx] = _parse_will(item)
            elif kind == 3:
                t, payload, retain = _parse_publish(item)
                if t == topic and retain:
                    value = payload
        return value

    def snapshot(self) -> list[tuple[int, bytes]]:
        with self._cv:
            return list(self.packets)
