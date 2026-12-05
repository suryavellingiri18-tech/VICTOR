"""VICTOR — Zero-Dependency Localhost RFC 6455 WebSocket Event Bridge.

Stage 4A-1: Pure Python standard-library WebSocket server bound strictly to
loopback addresses (127.0.0.1 / localhost / ::1), broadcasting EventBus events
and dispatching bounded inbound JSON control commands (e.g. stop_tts).
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import socket
import struct
import threading
from typing import Any, Callable

from core.events.bus import EventBus
from core.events.contracts import EventType, VictorEvent, utc_now_iso

logger = logging.getLogger("victor.events.ws_bridge")

DEFAULT_HUD_HOST = "127.0.0.1"
DEFAULT_HUD_PORT = 8765
ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
MAX_CLIENT_FRAME_BYTES = 64 * 1024
_MAX_HTTP_HEADER_BYTES = 8 * 1024
_WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"

_OP_CONTINUATION = 0x0
_OP_TEXT = 0x1
_OP_BINARY = 0x2
_OP_CLOSE = 0x8
_OP_PING = 0x9
_OP_PONG = 0xA


def _resolve_host(host: str | None) -> str:
    raw = host if host is not None else os.environ.get("VICTOR_HUD_HOST", DEFAULT_HUD_HOST)
    cleaned = raw.strip() or DEFAULT_HUD_HOST
    if cleaned.lower() not in ALLOWED_LOOPBACK_HOSTS:
        raise ValueError(
            f"Refusing non-loopback WebSocket host '{cleaned}'. "
            "Allowed hosts: 127.0.0.1, localhost, ::1."
        )
    return cleaned


def _resolve_port(port: int | None) -> int:
    if port is not None:
        val = int(port)
    else:
        raw = os.environ.get("VICTOR_HUD_PORT", "").strip()
        val = int(raw) if raw else DEFAULT_HUD_PORT
    if not (0 <= val <= 65535):
        raise ValueError(f"WebSocket port must be between 0 and 65535, got {val}.")
    return val


def compute_ws_accept_key(client_key: str) -> str:
    """Compute RFC 6455 Sec-WebSocket-Accept header from client Sec-WebSocket-Key."""
    digest = hashlib.sha1((client_key.strip() + _WS_MAGIC_GUID).encode("ascii")).digest()
    return base64.b64encode(digest).decode("ascii")


def encode_ws_frame(opcode: int, payload: bytes = b"") -> bytes:
    """Encode a single unmasked server-to-client RFC 6455 WebSocket frame."""
    header = bytearray([0x80 | (opcode & 0x0F)])
    length = len(payload)
    if length < 126:
        header.append(length)
    elif length <= 0xFFFF:
        header.append(126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(127)
        header.extend(struct.pack("!Q", length))
    return bytes(header) + payload


def _recv_exact(
    sock: socket.socket,
    count: int,
    stop_event: threading.Event,
    rx_buf: bytearray | None = None,
) -> bytes | None:
    if count <= 0:
        return b""
    buf = bytearray()
    if rx_buf:
        take = min(count, len(rx_buf))
        buf.extend(rx_buf[:take])
        del rx_buf[:take]
    while len(buf) < count:
        if stop_event.is_set():
            return None
        try:
            chunk = sock.recv(count - len(buf))
        except socket.timeout:
            continue
        except OSError:
            return None
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _unmask_bytes(data: bytes, mask_key: bytes) -> bytes:
    out = bytearray(data)
    for idx in range(len(out)):
        out[idx] ^= mask_key[idx & 3]
    return bytes(out)


def read_ws_frame(
    sock: socket.socket,
    stop_event: threading.Event,
    *,
    max_payload_bytes: int = MAX_CLIENT_FRAME_BYTES,
    rx_buf: bytearray | None = None,
) -> tuple[bool, int, bytes] | None:
    """Read and decode a single RFC 6455 frame; raises ValueError if payload exceeds limit."""
    hdr = _recv_exact(sock, 2, stop_event, rx_buf=rx_buf)
    if hdr is None:
        return None

    b1, b2 = hdr[0], hdr[1]
    fin = bool(b1 & 0x80)
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F

    if length == 126:
        ext = _recv_exact(sock, 2, stop_event, rx_buf=rx_buf)
        if ext is None:
            return None
        length = struct.unpack("!H", ext)[0]
    elif length == 127:
        ext = _recv_exact(sock, 8, stop_event, rx_buf=rx_buf)
        if ext is None:
            return None
        length = struct.unpack("!Q", ext)[0]

    if length > max_payload_bytes:
        raise ValueError(f"Inbound WebSocket payload {length} bytes exceeds {max_payload_bytes} byte cap.")

    mask_key = b""
    if masked:
        read_mask = _recv_exact(sock, 4, stop_event, rx_buf=rx_buf)
        if read_mask is None:
            return None
        mask_key = read_mask

    payload = _recv_exact(sock, length, stop_event, rx_buf=rx_buf) if length > 0 else b""
    if payload is None:
        return None
    if masked and payload:
        payload = _unmask_bytes(payload, mask_key)
    return fin, opcode, payload


class _ClientConnection:
    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock
        self.send_lock = threading.Lock()
        self.closed = False

    def send_frame(self, frame_bytes: bytes) -> bool:
        with self.send_lock:
            if self.closed:
                return False
            try:
                self.sock.sendall(frame_bytes)
                return True
            except OSError:
                self.closed = True
                return False

    def close(self, send_close_frame: bool = False) -> None:
        with self.send_lock:
            if self.closed:
                return
            self.closed = True
            if send_close_frame:
                try:
                    self.sock.sendall(encode_ws_frame(_OP_CLOSE, struct.pack("!H", 1000)))
                except OSError:
                    pass
            try:
                self.sock.shutdown(socket.SHUT_WR)
            except OSError:
                pass
            try:
                self.sock.close()
            except OSError:
                pass


class WebSocketEventBridge:
    """Thread-safe localhost WebSocket server broadcasting EventBus traffic."""

    def __init__(
        self,
        bus: EventBus,
        *,
        host: str | None = None,
        port: int | None = None,
        on_command: Callable[[dict[str, Any]], None] | None = None,
        snapshot_limit: int = 20,
        max_frame_bytes: int = MAX_CLIENT_FRAME_BYTES,
    ) -> None:
        self.bus = bus
        self.host = _resolve_host(host)
        self._configured_port = _resolve_port(port)
        self._bound_port: int = self._configured_port
        self.on_command = on_command
        self.snapshot_limit = max(0, int(snapshot_limit))
        self.max_frame_bytes = max(1024, int(max_frame_bytes))

        self._lifecycle_lock = threading.Lock()
        self._clients_lock = threading.Lock()
        self._clients: list[_ClientConnection] = []
        self._client_threads: list[threading.Thread] = []
        self._accept_thread: threading.Thread | None = None
        self._server_sock: socket.socket | None = None
        self._stop_event = threading.Event()
        self._running = False

    @property
    def port(self) -> int:
        """Return actual bound TCP port (resolves ephemeral port 0 after start())."""
        return self._bound_port

    @property
    def is_running(self) -> bool:
        """Return True if the WebSocket bridge is actively listening."""
        with self._lifecycle_lock:
            return self._running

    @property
    def client_count(self) -> int:
        """Return number of currently connected WebSocket HUD clients."""
        with self._clients_lock:
            return sum(1 for c in self._clients if not c.closed)

    def start(self) -> None:
        """Bind loopback TCP socket, subscribe to EventBus, and launch accept daemon."""
        with self._lifecycle_lock:
            if self._running:
                return

            family = socket.AF_INET6 if ":" in self.host else socket.AF_INET
            sock = socket.socket(family, socket.SOCK_STREAM)
            try:
                if os.name != "nt":
                    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((self.host, self._configured_port))
                sock.listen(16)
                sock.settimeout(0.2)
                self._bound_port = int(sock.getsockname()[1])
                self._server_sock = sock
            except Exception:
                sock.close()
                raise

            self._stop_event.clear()
            self.bus.subscribe(self._on_bus_event)
            self._running = True
            self._accept_thread = threading.Thread(
                target=self._accept_loop,
                name="VictorWSAccept",
                daemon=True,
            )
            self._accept_thread.start()
            logger.info("[WebSocketEventBridge] Listening on ws://%s:%d", self.host, self._bound_port)

    def stop(self) -> None:
        """Unsubscribe from EventBus, close sockets, and join worker threads cleanly."""
        with self._lifecycle_lock:
            if not self._running:
                return
            self._running = False
            self._stop_event.set()
            self.bus.unsubscribe(self._on_bus_event)

            if self._server_sock is not None:
                try:
                    self._server_sock.close()
                except OSError:
                    pass
                self._server_sock = None

            accept_thread = self._accept_thread
            self._accept_thread = None

        with self._clients_lock:
            clients = list(self._clients)
            threads = list(self._client_threads)
            self._clients.clear()
            self._client_threads.clear()

        for client in clients:
            client.close(send_close_frame=True)

        if accept_thread is not None and accept_thread.is_alive():
            accept_thread.join(timeout=1.0)
        for th in threads:
            if th.is_alive():
                th.join(timeout=1.0)

        logger.info("[WebSocketEventBridge] Stopped.")

    def _on_bus_event(self, event: VictorEvent) -> None:
        frame = encode_ws_frame(_OP_TEXT, event.to_json().encode("utf-8"))
        self._broadcast_frame(frame)

    def _broadcast_frame(self, frame_bytes: bytes) -> None:
        with self._clients_lock:
            clients = list(self._clients)

        dead: list[_ClientConnection] = []
        for client in clients:
            if not client.send_frame(frame_bytes):
                dead.append(client)

        if dead:
            with self._clients_lock:
                self._clients = [c for c in self._clients if c not in dead and not c.closed]
            for c in dead:
                c.close(send_close_frame=False)

    def _accept_loop(self) -> None:
        while not self._stop_event.is_set():
            srv = self._server_sock
            if srv is None:
                break
            try:
                conn, addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break

            th = threading.Thread(
                target=self._handle_client,
                args=(conn, addr),
                name="VictorWSClient",
                daemon=True,
            )
            with self._clients_lock:
                self._client_threads = [t for t in self._client_threads if t.is_alive()]
                self._client_threads.append(th)
            th.start()

    @staticmethod
    def _read_http_headers(sock: socket.socket) -> tuple[dict[str, str], bytearray] | None:
        sock.settimeout(2.0)
        buf = bytearray()
        while b"\r\n\r\n" not in buf:
            if len(buf) >= _MAX_HTTP_HEADER_BYTES:
                return None
            try:
                chunk = sock.recv(1024)
            except OSError:
                return None
            if not chunk:
                return None
            buf.extend(chunk)

        sep_idx = buf.index(b"\r\n\r\n")
        raw_head = buf[:sep_idx].decode("latin-1", errors="replace")
        leftover = bytearray(buf[sep_idx + 4 :])
        lines = raw_head.split("\r\n")
        if not lines or "HTTP/" not in lines[0]:
            return None
        headers: dict[str, str] = {}
        for line in lines[1:]:
            if ":" in line:
                k, v = line.split(":", 1)
                headers[k.strip().lower()] = v.strip()
        return headers, leftover

    def _handle_client(self, raw_sock: socket.socket, _addr: Any) -> None:
        client: _ClientConnection | None = None
        try:
            parsed_hdr = self._read_http_headers(raw_sock)
            if not parsed_hdr:
                raw_sock.sendall(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
                raw_sock.close()
                return
            headers, rx_buf = parsed_hdr

            ws_key = headers.get("sec-websocket-key", "")
            upgrade = headers.get("upgrade", "").lower()
            if not ws_key or upgrade != "websocket":
                raw_sock.sendall(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
                raw_sock.close()
                return

            accept_val = compute_ws_accept_key(ws_key)
            handshake = (
                "HTTP/1.1 101 Switching Protocols\r\n"
                "Upgrade: websocket\r\n"
                "Connection: Upgrade\r\n"
                f"Sec-WebSocket-Accept: {accept_val}\r\n\r\n"
            ).encode("ascii")
            raw_sock.sendall(handshake)
            raw_sock.settimeout(0.25)

            client = _ClientConnection(raw_sock)
            with self._clients_lock:
                if self._stop_event.is_set():
                    client.close(send_close_frame=False)
                    return
                self._clients.append(client)

            # Send initial state/replay snapshot immediately on connect
            snap = self.bus.get_snapshot(limit=self.snapshot_limit)
            snap_event = VictorEvent(
                type=EventType.SNAPSHOT,
                timestamp=utc_now_iso(),
                seq=snap["seq"],
                payload=snap,
            )
            client.send_frame(encode_ws_frame(_OP_TEXT, snap_event.to_json().encode("utf-8")))

            frag_opcode: int | None = None
            frag_buf = bytearray()

            while not self._stop_event.is_set():
                try:
                    frame = read_ws_frame(
                        raw_sock,
                        self._stop_event,
                        max_payload_bytes=self.max_frame_bytes,
                        rx_buf=rx_buf,
                    )
                except ValueError as size_err:
                    logger.warning("[WebSocketEventBridge] Closing client exceeding frame limit: %s", size_err)
                    client.send_frame(encode_ws_frame(_OP_CLOSE, struct.pack("!H", 1009)))
                    break

                if frame is None:
                    break

                fin, opcode, payload = frame

                if opcode == _OP_CLOSE:
                    client.close(send_close_frame=True)
                    break
                if opcode == _OP_PING:
                    client.send_frame(encode_ws_frame(_OP_PONG, payload[:125]))
                    continue
                if opcode == _OP_PONG:
                    continue

                if opcode in (_OP_TEXT, _OP_BINARY):
                    if fin:
                        if opcode == _OP_TEXT:
                            self._dispatch_client_text(payload)
                    else:
                        frag_opcode = opcode
                        frag_buf = bytearray(payload)
                elif opcode == _OP_CONTINUATION and frag_opcode is not None:
                    if len(frag_buf) + len(payload) > self.max_frame_bytes:
                        logger.warning("[WebSocketEventBridge] Fragmented client message exceeded %d byte cap.", self.max_frame_bytes)
                        break
                    frag_buf.extend(payload)
                    if fin:
                        if frag_opcode == _OP_TEXT:
                            self._dispatch_client_text(bytes(frag_buf))
                        frag_opcode = None
                        frag_buf.clear()
        except OSError:
            pass
        finally:
            if client is not None:
                with self._clients_lock:
                    self._clients = [c for c in self._clients if c is not client]
                client.close(send_close_frame=False)
            else:
                try:
                    raw_sock.close()
                except OSError:
                    pass

    def _dispatch_client_text(self, payload: bytes) -> None:
        if self.on_command is None:
            return
        try:
            decoded = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return
        if not isinstance(decoded, dict):
            return
        try:
            self.on_command(decoded)
        except Exception as exc:
            logger.warning("[WebSocketEventBridge] Inbound command callback failed: %s", exc, exc_info=True)
