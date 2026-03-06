"""
conftest.py — Shared fixtures for bridge integration tests.

Usage:
    pytest -v                          # mock mode  — software bridge simulates ST
    pytest -v --bridge-ip=192.168.1.x  # real  mode — ST board must connect

In mock mode:
    conftest spins up both test servers, then spawns MockBridge which
    connects as a TCP client to both (exactly as the ST would) and
    forwards bytes 6000 → 6001.

In real mode:
    conftest spins up both test servers and waits for the ST to connect
    to both. The --bridge-ip value is informational only (used in logs).
"""

import asyncio
import pathlib
import sys
import pytest
import pytest_asyncio

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))

from tatti_remote.server import TattiServer
from tatti_remote.client import TcpClient


# ────────────────────────────────────────────────────────────────
# Ports must match STM32 firmware
# ────────────────────────────────────────────────────────────────

PORT_SRC = 6000
PORT_DST = 6001

HOST = "0.0.0.0"
LOCALHOST = "127.0.0.1"

CONNECT_TIMEOUT = 15.0


# ════════════════════════════════════════════════════════════════
# pytest CLI option
# ════════════════════════════════════════════════════════════════

def pytest_addoption(parser):
    parser.addoption(
        "--bridge-ip",
        action="store",
        default=None,
        help="IP of real ST bridge. Omit to use software mock.",
    )


# ════════════════════════════════════════════════════════════════
# MockBridge
# ════════════════════════════════════════════════════════════════

class MockBridge:
    """
    Mimics the STM32 bridge firmware.

    Connects to:
        PORT_SRC  (sensor input)
        PORT_DST  (control output)

    Forwards:
        SRC → DST
    """

    def __init__(self, src_port: int, dst_port: int, host: str = LOCALHOST):
        self.src_port = src_port
        self.dst_port = dst_port
        self.host = host

        self._task: asyncio.Task | None = None
        self._src_writer = None
        self._dst_writer = None

    async def start(self):
        """Connect to both servers and start forwarding."""

        r_src, w_src = await asyncio.open_connection(self.host, self.src_port)
        r_dst, w_dst = await asyncio.open_connection(self.host, self.dst_port)

        self._src_writer = w_src
        self._dst_writer = w_dst

        print(f"[mock] connected to {self.src_port} and {self.dst_port}")

        self._task = asyncio.create_task(
            self._forward(r_src, w_dst)
        )

    async def stop(self):
        """Stop forwarding and close sockets."""

        if self._task:
            self._task.cancel()

            try:
                await self._task
            except asyncio.CancelledError:
                pass

        for w in (self._src_writer, self._dst_writer):
            if w:
                try:
                    w.close()
                    await w.wait_closed()
                except Exception:
                    pass

    async def _forward(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ):
        try:
            while True:
                data = await reader.read(4096)

                if not data:
                    break

                writer.write(data)
                await writer.drain()

        except asyncio.CancelledError:
            raise

        except Exception as exc:
            print(f"[mock] forward stopped: {exc}")


# ════════════════════════════════════════════════════════════════
# Helper: wait until a client connects
# ════════════════════════════════════════════════════════════════

async def wait_for_client(
    server: TattiServer,
    timeout: float = CONNECT_TIMEOUT
) -> TcpClient:

    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout

    while loop.time() < deadline:

        if server.clients:
            return next(iter(server.clients.values()))

        await asyncio.sleep(0.05)

    raise TimeoutError(
        f"No client connected to {server.host}:{server.port}"
    )


# ════════════════════════════════════════════════════════════════
# Servers fixture
# ════════════════════════════════════════════════════════════════

@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def servers(request):
    # ... (rest of the fixture unchanged)async def servers(request):
    """
    Start both test servers.

    Returns:
        (src_client, dst_client)

    src_client → connection representing STM32 sensor side
    dst_client → connection representing STM32 control side
    """

    bridge_ip = request.config.getoption("--bridge-ip")

    mode = "REAL HW" if bridge_ip else "MOCK"
    print(f"\n[conftest] Bridge mode: {mode}")

    # ─────────────────────────────────────────────────────────────
    # Start servers
    # ─────────────────────────────────────────────────────────────

    src_server = TattiServer(host=HOST, port=PORT_SRC)
    dst_server = TattiServer(host=HOST, port=PORT_DST)

    await src_server.setup()
    await dst_server.setup()

    # ─────────────────────────────────────────────────────────────
    # Optional mock bridge
    # ─────────────────────────────────────────────────────────────

    mock: MockBridge | None = None

    if not bridge_ip:

        mock = MockBridge(PORT_SRC, PORT_DST)
        await mock.start()

    else:

        print(f"[conftest] waiting for STM32 at {bridge_ip}")

    # ─────────────────────────────────────────────────────────────
    # Wait for both connections
    # ─────────────────────────────────────────────────────────────

    src_client, dst_client = await asyncio.gather(
        wait_for_client(src_server),
        wait_for_client(dst_server),
    )

    print("[conftest] both connections established")

    yield src_client, dst_client

    # ─────────────────────────────────────────────────────────────
    # Teardown
    # ─────────────────────────────────────────────────────────────

    if mock:
        await mock.stop()

    try:
        await src_client.close()
    except Exception:
        pass

    try:
        await dst_client.close()
    except Exception:
        pass

    src_server.server.close()
    dst_server.server.close()

    await src_server.server.wait_closed()
    await dst_server.server.wait_closed()

    print("[conftest] servers closed")