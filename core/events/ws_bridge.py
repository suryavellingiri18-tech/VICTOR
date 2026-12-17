"""VICTOR — Zero-Dependency Localhost RFC 6455 WebSocket Event Bridge.

Stage 4A-1: Pure Python standard-library WebSocket server bound strictly to
loopback addresses (127.0.0.1 / localhost / ::1), broadcasting EventBus events
and dispatching bounded inbound JSON control commands (e.g. stop_tts).
"""

from __future__ import annotations

import base64
import collections
import hashlib
import hmac
import json
import logging
import os
import secrets
import socket
import struct
import threading
import time
from typing import Any, Callable, Sequence

from core.events.bus import EventBus
from core.events.contracts import (
    EventType,
    VictorEvent,
    utc_now_iso,
    validate_inbound_ws_command,
)

logger = logging.getLogger("victor.events.ws_bridge")

DEFAULT_HUD_HOST = "127.0.0.1"
DEFAULT_HUD_PORT = 8765
DEFAULT_HUD_ORIGINS = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://tauri.localhost",
    "https://tauri.localhost",
    "tauri://localhost",
)
DEFAULT_AUTH_TIMEOUT_S = 5.0
DEFAULT_IDLE_TIMEOUT_S = 90.0
DEFAULT_HEADER_TIMEOUT_S = 5.0
DEFAULT_MAX_PREAUTH = 8
DEFAULT_MAX_CLIENTS = 16
ALLOWED_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
MAX_CLIENT_FRAME_BYTES = 64 * 1024
_MAX_HTTP_HEADER_BYTES = 8 * 1024
_WS_MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
_RATE_CMD_WINDOW_S = 5.0
_RATE_CMD_MAX = 30
_RATE_ASK_WINDOW_S = 10.0
_RATE_ASK_MAX = 6

_OP_CONTINUATION = 0x0
_OP_TEXT = 0x1
_OP_BINARY = 0x2
_OP_CLOSE = 0x8
_OP_PING = 0x9
_OP_PONG = 0xA
_VALID_WS_OPCODES = frozenset({_OP_CONTINUATION, _OP_TEXT, _OP_BINARY, _OP_CLOSE, _OP_PING, _OP_PONG})


class WebSocketProtocolError(ValueError):
    """Raised when an inbound RFC 6455 WebSocket frame violates protocol framing rules."""


class UnmaskedClientFrameError(WebSocketProtocolError):
    """Raised when a client-to-server WebSocket frame omits the RFC 6455 MASK bit."""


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
    *,
    deadline_mono: float | None = None,
    clock_fn: Callable[[], float] | None = None,
) -> bytes | None:
    if count <= 0:
        return b""
    buf = bytearray()
    if rx_buf:
        take = min(count, len(rx_buf))
        buf.extend(rx_buf[:take])
        del rx_buf[:take]
    now_fn = clock_fn or time.monotonic
    while len(buf) < count:
        if stop_event.is_set():
            return None
        if deadline_mono is not None and now_fn() >= deadline_mono:
            raise TimeoutError("WebSocket frame deadline exceeded.")
        try:
            chunk = sock.recv(count - len(buf))
        except socket.timeout:
            if deadline_mono is not None and now_fn() >= deadline_mono:
                raise TimeoutError("WebSocket frame deadline exceeded.")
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


def _resolve_allowed_origins(allowed_origins: Sequence[str] | None) -> frozenset[str]:
    items = list(DEFAULT_HUD_ORIGINS)
    env_raw = os.environ.get("VICTOR_HUD_ORIGINS", "").strip()
    if env_raw:
        items.extend(part.strip() for part in env_raw.split(",") if part.strip())
    if allowed_origins is not None:
        items.extend(part.strip() for part in allowed_origins if part and part.strip())
    return frozenset(item.rstrip("/").lower() for item in items if item.strip())


def _resolve_ws_token(auth_token: str | None) -> tuple[str, bool]:
    # Read and immediately remove VICTOR_WS_TOKEN from os.environ so spawned children cannot inherit it.
    env_token = os.environ.pop("VICTOR_WS_TOKEN", "").strip()
    if auth_token is not None and auth_token.strip():
        return auth_token.strip(), False
    if env_token:
        return env_token, False
    return secrets.token_hex(32), True


def read_ws_frame(
    sock: socket.socket,
    stop_event: threading.Event,
    *,
    max_payload_bytes: int = MAX_CLIENT_FRAME_BYTES,
    rx_buf: bytearray | None = None,
    require_masked: bool = False,
    deadline_mono: float | None = None,
    clock_fn: Callable[[], float] | None = None,
) -> tuple[bool, int, bytes] | None:
    """Read and decode a single RFC 6455 frame; raises ValueError on oversize or unmasked client frames."""
    hdr = _recv_exact(
        sock,
        2,
        stop_event,
        rx_buf=rx_buf,
        deadline_mono=deadline_mono,
        clock_fn=clock_fn,
    )
    if hdr is None:
        return None

    b1, b2 = hdr[0], hdr[1]
    rsv = b1 & 0x70
    fin = bool(b1 & 0x80)
    opcode = b1 & 0x0F
    masked = bool(b2 & 0x80)
    length = b2 & 0x7F

    if rsv != 0:
        raise WebSocketProtocolError(f"Non-zero reserved WebSocket bits (0x{rsv:x}) are not allowed.")
    if opcode not in _VALID_WS_OPCODES:
        raise WebSocketProtocolError(f"Unsupported reserved WebSocket opcode 0x{opcode:x}.")
    if require_masked and not masked:
        raise UnmaskedClientFrameError("Client-to-server WebSocket frames must be masked (RFC 6455).")

    if length == 126:
        ext = _recv_exact(
            sock,
            2,
            stop_event,
            rx_buf=rx_buf,
            deadline_mono=deadline_mono,
            clock_fn=clock_fn,
        )
        if ext is None:
            return None
        length = struct.unpack("!H", ext)[0]
    elif length == 127:
        ext = _recv_exact(
            sock,
            8,
            stop_event,
            rx_buf=rx_buf,
            deadline_mono=deadline_mono,
            clock_fn=clock_fn,
        )
        if ext is None:
            return None
        length = struct.unpack("!Q", ext)[0]

    if length > max_payload_bytes:
        raise ValueError(f"Inbound WebSocket payload {length} bytes exceeds {max_payload_bytes} byte cap.")

    mask_key = b""
    if masked:
        read_mask = _recv_exact(
            sock,
            4,
            stop_event,
            rx_buf=rx_buf,
            deadline_mono=deadline_mono,
            clock_fn=clock_fn,
        )
        if read_mask is None:
            return None
        mask_key = read_mask

    payload = (
        _recv_exact(
            sock,
            length,
            stop_event,
            rx_buf=rx_buf,
            deadline_mono=deadline_mono,
            clock_fn=clock_fn,
        )
        if length > 0
        else b""
    )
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
        auth_token: str | None = None,
        allowed_origins: Sequence[str] | None = None,
        auth_timeout_s: float = DEFAULT_AUTH_TIMEOUT_S,
        idle_timeout_s: float = DEFAULT_IDLE_TIMEOUT_S,
        header_timeout_s: float = DEFAULT_HEADER_TIMEOUT_S,
        max_preauth: int = DEFAULT_MAX_PREAUTH,
        max_clients: int = DEFAULT_MAX_CLIENTS,
        clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self.bus = bus
        self.host = _resolve_host(host)
        self._configured_port = _resolve_port(port)
        self._bound_port: int = self._configured_port
        self.on_command = on_command
        self.snapshot_limit = max(0, int(snapshot_limit))
        self.max_frame_bytes = max(1024, int(max_frame_bytes))
        self._ws_token, self.auto_generated_token = _resolve_ws_token(auth_token)
        self._allowed_origins = _resolve_allowed_origins(allowed_origins)
        self.auth_timeout_s = max(0.05, float(auth_timeout_s))
        self.idle_timeout_s = max(0.1, float(idle_timeout_s))
        self.header_timeout_s = max(0.05, float(header_timeout_s))
        self.max_preauth = max(1, int(max_preauth))
        self.max_clients = max(1, int(max_clients))
        self._clock_fn = clock_fn or time.monotonic

        self._lifecycle_lock = threading.Lock()
        self._clients_lock = threading.Lock()
        self._clients: list[_ClientConnection] = []
        self._preauth_count: int = 0
        self._client_threads: list[threading.Thread] = []
        self._accept_thread: threading.Thread | None = None
        self._server_sock: socket.socket | None = None
        self._stop_event = threading.Event()
        self._running = False

    @property
    def ws_token(self) -> str:
        """Return active per-launch WebSocket authentication token."""
        return self._ws_token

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
            self._preauth_count = 0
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

            with self._clients_lock:
                self._client_threads = [t for t in self._client_threads if t.is_alive()]
                if self._preauth_count >= self.max_preauth:
                    reject_preauth = True
                else:
                    reject_preauth = False
                    self._preauth_count += 1

            if reject_preauth:
                logger.warning("[WebSocketEventBridge] Pre-auth connection limit (%d) reached; returning 503.", self.max_preauth)
                try:
                    conn.sendall(b"HTTP/1.1 503 Service Unavailable\r\nConnection: close\r\n\r\n")
                except OSError:
                    pass
                try:
                    conn.close()
                except OSError:
                    pass
                continue

            th = threading.Thread(
                target=self._handle_client,
                args=(conn, addr),
                name="VictorWSClient",
                daemon=True,
            )
            with self._clients_lock:
                self._client_threads.append(th)
            th.start()

    @staticmethod
    def _read_http_headers(
        sock: socket.socket,
        *,
        deadline_mono: float | None = None,
        clock_fn: Callable[[], float] | None = None,
        stop_event: threading.Event | None = None,
    ) -> tuple[dict[str, str], bytearray] | None:
        now_fn = clock_fn or time.monotonic
        sock.settimeout(0.25)
        buf = bytearray()
        while b"\r\n\r\n" not in buf:
            if stop_event is not None and stop_event.is_set():
                return None
            if deadline_mono is not None and now_fn() >= deadline_mono:
                raise TimeoutError("HTTP header read deadline exceeded.")
            if len(buf) >= _MAX_HTTP_HEADER_BYTES:
                return None
            try:
                chunk = sock.recv(1024)
            except socket.timeout:
                if deadline_mono is not None and now_fn() >= deadline_mono:
                    raise TimeoutError("HTTP header read deadline exceeded.")
                continue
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
                key = k.strip().lower()
                if key in {"host", "origin"} and key in headers:
                    raise ValueError(f"Duplicate {key.title()} header is not allowed.")
                headers[key] = v.strip()
        return headers, leftover

    def _is_valid_host_header(self, host_header: str) -> bool:
        cleaned = (host_header or "").strip().lower()
        if not cleaned:
            return False
        port = self._bound_port
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}", f"[::1]:{port}"}
        if port == 80:
            allowed.update({"127.0.0.1", "localhost", "[::1]"})
        return cleaned in allowed

    def _is_valid_origin_header(self, origin_header: str) -> bool:
        cleaned = (origin_header or "").strip().rstrip("/").lower()
        if not cleaned:
            return False
        return cleaned in self._allowed_origins

    def _send_direct_error(self, client: _ClientConnection, message: str, *, source: str = "ws_bridge") -> None:
        ev = VictorEvent(
            type=EventType.ERROR,
            timestamp=utc_now_iso(),
            seq=0,
            payload={"source": source, "message": message},
        )
        client.send_frame(encode_ws_frame(_OP_TEXT, ev.to_json().encode("utf-8")))

    def _handle_client(self, raw_sock: socket.socket, _addr: Any) -> None:
        client: _ClientConnection | None = None
        in_preauth = True
        try:
            header_deadline = self._clock_fn() + self.header_timeout_s
            try:
                parsed_hdr = self._read_http_headers(
                    raw_sock,
                    deadline_mono=header_deadline,
                    clock_fn=self._clock_fn,
                    stop_event=self._stop_event,
                )
            except TimeoutError:
                logger.warning("[WebSocketEventBridge] HTTP header read timed out (anti-Slowloris); closing.")
                try:
                    raw_sock.sendall(b"HTTP/1.1 408 Request Timeout\r\nConnection: close\r\n\r\n")
                except OSError:
                    pass
                return
            except ValueError as hdr_err:
                logger.warning("[WebSocketEventBridge] Invalid HTTP upgrade headers: %s", hdr_err)
                try:
                    raw_sock.sendall(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
                except OSError:
                    pass
                return

            if not parsed_hdr:
                raw_sock.sendall(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
                return
            headers, rx_buf = parsed_hdr

            host_hdr = headers.get("host", "")
            origin_hdr = headers.get("origin", "")
            if not self._is_valid_host_header(host_hdr) or not self._is_valid_origin_header(origin_hdr):
                logger.warning(
                    "[WebSocketEventBridge] Rejected WS handshake (host=%r, origin=%r)",
                    host_hdr,
                    origin_hdr,
                )
                raw_sock.sendall(b"HTTP/1.1 403 Forbidden\r\nConnection: close\r\n\r\n")
                return

            ws_key = headers.get("sec-websocket-key", "").strip()
            ws_version = headers.get("sec-websocket-version", "").strip()
            upgrade = headers.get("upgrade", "").lower()
            valid_key = False
            if ws_key:
                try:
                    decoded_key = base64.b64decode(ws_key.encode("ascii"), validate=True)
                    valid_key = len(decoded_key) == 16
                except Exception:
                    valid_key = False
            if not valid_key or ws_version != "13" or upgrade != "websocket":
                raw_sock.sendall(b"HTTP/1.1 400 Bad Request\r\nConnection: close\r\n\r\n")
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

            # Authenticate first frame within auth_timeout_s before joining clients or sending SNAPSHOT
            auth_deadline = self._clock_fn() + self.auth_timeout_s
            authenticated = False
            while not self._stop_event.is_set() and not authenticated:
                if self._clock_fn() >= auth_deadline:
                    logger.warning("[WebSocketEventBridge] Auth timed out; closing client (4001).")
                    client.send_frame(encode_ws_frame(_OP_CLOSE, struct.pack("!H", 4001)))
                    return
                try:
                    frame = read_ws_frame(
                        raw_sock,
                        self._stop_event,
                        max_payload_bytes=self.max_frame_bytes,
                        rx_buf=rx_buf,
                        require_masked=True,
                        deadline_mono=auth_deadline,
                        clock_fn=self._clock_fn,
                    )
                except TimeoutError:
                    logger.warning("[WebSocketEventBridge] Auth timed out; closing client (4001).")
                    client.send_frame(encode_ws_frame(_OP_CLOSE, struct.pack("!H", 4001)))
                    return
                except WebSocketProtocolError as proto_err:
                    logger.warning("[WebSocketEventBridge] Closing client on pre-auth protocol error: %s", proto_err)
                    client.send_frame(encode_ws_frame(_OP_CLOSE, struct.pack("!H", 1002)))
                    return
                except ValueError as size_err:
                    logger.warning("[WebSocketEventBridge] Closing oversize auth frame: %s", size_err)
                    client.send_frame(encode_ws_frame(_OP_CLOSE, struct.pack("!H", 1009)))
                    return

                if frame is None:
                    return

                fin, opcode, payload = frame
                if opcode == _OP_CLOSE:
                    client.close(send_close_frame=True)
                    return
                if opcode == _OP_PING:
                    client.send_frame(encode_ws_frame(_OP_PONG, payload[:125]))
                    continue
                if opcode == _OP_PONG:
                    continue
                if opcode != _OP_TEXT or not fin:
                    client.send_frame(encode_ws_frame(_OP_CLOSE, struct.pack("!H", 4001)))
                    return

                try:
                    raw_obj = json.loads(payload.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    client.send_frame(encode_ws_frame(_OP_CLOSE, struct.pack("!H", 4001)))
                    return

                ok_schema, validated_auth, _err = validate_inbound_ws_command(raw_obj)
                token_match = False
                if ok_schema and validated_auth is not None and validated_auth.get("cmd") == "auth":
                    try:
                        supplied_bytes = str(validated_auth.get("token") or "").encode("utf-8")
                        expected_bytes = self._ws_token.encode("utf-8")
                        token_match = hmac.compare_digest(supplied_bytes, expected_bytes)
                    except (UnicodeEncodeError, TypeError, ValueError):
                        token_match = False
                if not token_match:
                    logger.warning("[WebSocketEventBridge] Unauthorized client frame or bad token; closing (4001).")
                    client.send_frame(encode_ws_frame(_OP_CLOSE, struct.pack("!H", 4001)))
                    return
                authenticated = True

            if not authenticated:
                return

            with self._clients_lock:
                self._preauth_count = max(0, self._preauth_count - 1)
                in_preauth = False
                if self._stop_event.is_set():
                    client.close(send_close_frame=False)
                    return
                active_clients = sum(1 for c in self._clients if not c.closed)
                if active_clients >= self.max_clients:
                    logger.warning("[WebSocketEventBridge] Max authenticated clients (%d) reached; rejecting.", self.max_clients)
                    client.send_frame(encode_ws_frame(_OP_CLOSE, struct.pack("!H", 1013)))
                    client.close(send_close_frame=False)
                    return
                self._clients.append(client)

            # Send initial state/replay snapshot only after authentication succeeds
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
            cmd_times: collections.deque[float] = collections.deque()
            ask_times: collections.deque[float] = collections.deque()
            idle_deadline = self._clock_fn() + self.idle_timeout_s
            ping_sent = False

            while not self._stop_event.is_set():
                half_idle = max(0.05, self.idle_timeout_s * 0.5)
                ping_at = idle_deadline - half_idle
                step_deadline = ping_at if not ping_sent else idle_deadline
                try:
                    frame = read_ws_frame(
                        raw_sock,
                        self._stop_event,
                        max_payload_bytes=self.max_frame_bytes,
                        rx_buf=rx_buf,
                        require_masked=True,
                        deadline_mono=step_deadline,
                        clock_fn=self._clock_fn,
                    )
                except TimeoutError:
                    now_mono = self._clock_fn()
                    if not ping_sent and now_mono < idle_deadline:
                        client.send_frame(encode_ws_frame(_OP_PING, b"keepalive"))
                        ping_sent = True
                        continue
                    logger.info("[WebSocketEventBridge] Client idle timeout (%.1fs); closing.", self.idle_timeout_s)
                    client.send_frame(encode_ws_frame(_OP_CLOSE, struct.pack("!H", 1000)))
                    break
                except WebSocketProtocolError as proto_err:
                    logger.warning("[WebSocketEventBridge] Closing client on protocol error: %s", proto_err)
                    client.send_frame(encode_ws_frame(_OP_CLOSE, struct.pack("!H", 1002)))
                    break
                except ValueError as size_err:
                    logger.warning("[WebSocketEventBridge] Closing client exceeding frame limit: %s", size_err)
                    client.send_frame(encode_ws_frame(_OP_CLOSE, struct.pack("!H", 1009)))
                    break

                if frame is None:
                    break

                # Reset post-auth idle deadline on any frame received (including PING/PONG)
                idle_deadline = self._clock_fn() + self.idle_timeout_s
                ping_sent = False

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
                    if frag_opcode is not None:
                        logger.warning("[WebSocketEventBridge] Received non-continuation data frame mid-fragment; closing (1002).")
                        frag_opcode = None
                        frag_buf.clear()
                        client.send_frame(encode_ws_frame(_OP_CLOSE, struct.pack("!H", 1002)))
                        break
                    if fin:
                        if opcode == _OP_TEXT:
                            self._dispatch_client_text(payload, client=client, cmd_times=cmd_times, ask_times=ask_times)
                    else:
                        frag_opcode = opcode
                        frag_buf = bytearray(payload)
                elif opcode == _OP_CONTINUATION:
                    if frag_opcode is None:
                        logger.warning("[WebSocketEventBridge] Received unexpected CONTINUATION frame; closing (1002).")
                        client.send_frame(encode_ws_frame(_OP_CLOSE, struct.pack("!H", 1002)))
                        break
                    if len(frag_buf) + len(payload) > self.max_frame_bytes:
                        logger.warning("[WebSocketEventBridge] Fragmented client message exceeded %d byte cap.", self.max_frame_bytes)
                        client.send_frame(encode_ws_frame(_OP_CLOSE, struct.pack("!H", 1009)))
                        break
                    frag_buf.extend(payload)
                    if fin:
                        if frag_opcode == _OP_TEXT:
                            self._dispatch_client_text(
                                bytes(frag_buf), client=client, cmd_times=cmd_times, ask_times=ask_times
                            )
                        frag_opcode = None
                        frag_buf.clear()
        except OSError:
            pass
        finally:
            if in_preauth:
                with self._clients_lock:
                    self._preauth_count = max(0, self._preauth_count - 1)
            if client is not None:
                with self._clients_lock:
                    self._clients = [c for c in self._clients if c is not client]
                client.close(send_close_frame=False)
            else:
                try:
                    raw_sock.close()
                except OSError:
                    pass

    def _dispatch_client_text(
        self,
        payload: bytes,
        *,
        client: _ClientConnection | None = None,
        cmd_times: collections.deque[float] | None = None,
        ask_times: collections.deque[float] | None = None,
    ) -> None:
        try:
            decoded = json.loads(payload.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            if client is not None:
                self._send_direct_error(client, "Malformed JSON command frame.")
            return

        ok_schema, validated_cmd, err_msg = validate_inbound_ws_command(decoded)
        if not ok_schema or validated_cmd is None:
            if client is not None:
                self._send_direct_error(client, err_msg)
            return

        if validated_cmd.get("cmd") == "auth":
            return

        now = self._clock_fn()
        if cmd_times is not None:
            while cmd_times and (now - cmd_times[0]) > _RATE_CMD_WINDOW_S:
                cmd_times.popleft()
            if len(cmd_times) >= _RATE_CMD_MAX:
                if client is not None:
                    self._send_direct_error(
                        client,
                        "Command rate limit exceeded; slow down briefly.",
                        source="ws_rate_limit",
                    )
                return
            cmd_times.append(now)

        if validated_cmd.get("cmd") == "ask" and ask_times is not None:
            while ask_times and (now - ask_times[0]) > _RATE_ASK_WINDOW_S:
                ask_times.popleft()
            if len(ask_times) >= _RATE_ASK_MAX:
                if client is not None:
                    self._send_direct_error(
                        client,
                        "Ask rate limit exceeded; wait a few seconds before sending another query.",
                        source="ws_rate_limit",
                    )
                return
            ask_times.append(now)

        if self.on_command is None:
            return
        try:
            self.on_command(validated_cmd)
        except Exception as exc:
            logger.warning("[WebSocketEventBridge] Inbound command callback failed: %s", exc, exc_info=True)
