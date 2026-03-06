"""
test_bridge.py — Integration tests for the TCP 6000 → 6001 forwarding route.

Run in mock mode (no hardware):
    pytest test_bridge.py -v

Run against real ST board:
    pytest test_bridge.py -v --bridge-ip=192.168.1.50
"""

import asyncio
import struct
import pytest
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from tatti_remote.protocol import Packet, MsgType, PKT_MAGIC
from tatti_remote.crc      import calc_crc16
from tatti_remote.client   import TcpClient

# All tests share the same event loop as the module-scoped fixture in conftest.py.
# Without this each test gets its own loop and the TcpClient stream readers
# (created in the fixture loop) raise:
#   RuntimeError: Task got Future attached to a different loop
pytestmark = pytest.mark.asyncio(loop_scope="module")

FORWARD_TIMEOUT = 3.0


# ═════════════════════════════════════════════════════════════════════════════
# Helpers
# ═════════════════════════════════════════════════════════════════════════════

def build_packet(msg_type: MsgType, seq: int, payload: bytes = b"") -> bytes:
    return Packet(msg_type=msg_type, seq=seq, payload=payload).serialize()


async def parse_packet(client: TcpClient) -> tuple:
    """Read exactly one framed packet. Raises AssertionError on bad CRC."""
    header = await asyncio.wait_for(client.read(7), timeout=FORWARD_TIMEOUT)
    assert header[:2] == PKT_MAGIC, f"Bad magic: {header[:2].hex()}"

    msg_type = header[2]
    seq      = struct.unpack_from("<H", header, 3)[0]
    plen     = struct.unpack_from("<H", header, 5)[0]

    payload  = await asyncio.wait_for(client.read(plen), timeout=FORWARD_TIMEOUT) if plen else b""
    crc_raw  = await asyncio.wait_for(client.read(2), timeout=FORWARD_TIMEOUT)

    crc_recv = struct.unpack("<H", crc_raw)[0]
    crc_calc = calc_crc16(header + payload)
    assert crc_recv == crc_calc, f"CRC mismatch: {crc_recv:#06x} != {crc_calc:#06x}"

    return MsgType(msg_type), seq, payload


# ═════════════════════════════════════════════════════════════════════════════
# Tests
#
# `servers` fixture comes from conftest.py.
# src = connection on :6000 (test writes here, mock/ST reads)
# dst = connection on :6001 (test reads here, mock/ST writes)
# ═════════════════════════════════════════════════════════════════════════════

class TestForwardRoute:

    async def test_raw_bytes_forwarded(self, servers):
        """Raw bytes sent into :6000 arrive unchanged on :6001."""
        src_client, dst_client = servers
        # wait in while loop until the mock bridge has connected to both servers:STM32 time to finish its "reconnect loop"
        data = b"1" * 32  # 100 bytes of data
        for i in range(10):
            await src_client.write(data)
                # await asyncio.sleep(0.1)  # Small delay to avoid overwhelming the buffer
            received = await dst_client.read(len(data))
            assert received == data, f"Attempt {i}: expected {data} got {received}"


    async def test_single_packet_forwarded(self, servers):
        """Single framed packet arrives CRC-valid on :6001."""
        src, dst = servers
        await src.write(build_packet(MsgType.SENSOR_DATA, seq=1, payload=b"temp=25.3"))
        msg_type, seq, payload = await parse_packet(dst)
        assert msg_type == MsgType.SENSOR_DATA
        assert seq      == 1
        assert payload  == b"temp=25.3"

    async def test_multiple_packets_in_order(self, servers):
        """N sequential packets arrive in the correct order."""
        src, dst = servers
        N = 5
        for i in range(N):
            await src.write(build_packet(MsgType.SENSOR_DATA, seq=i,
                                         payload=f"seq={i}".encode()))
        for i in range(N):
            msg_type, seq, payload = await parse_packet(dst)
            assert msg_type == MsgType.SENSOR_DATA
            assert seq      == i
            assert payload  == f"seq={i}".encode()

    async def test_large_payload_forwarded(self, servers):
        """512-byte max payload arrives intact."""
        src, dst = servers
        payload = bytes(range(256)) * 2
        await src.write(build_packet(MsgType.SENSOR_DATA, seq=99, payload=payload))
        msg_type, seq, recv_payload = await parse_packet(dst)
        assert msg_type     == MsgType.SENSOR_DATA
        assert seq          == 99
        assert recv_payload == payload

    async def test_ping_packet_forwarded(self, servers):
        """Zero-payload packet is forwarded correctly."""
        src, dst = servers
        await src.write(build_packet(MsgType.CMD_PING, seq=42))
        msg_type, seq, payload = await parse_packet(dst)
        assert msg_type == MsgType.CMD_PING
        assert seq      == 42
        assert payload  == b""

    async def test_burst_does_not_lose_packets(self, servers):
        """20-packet burst arrives complete and in order (tests drain+sweep)."""
        src, dst = servers
        N = 20
        burst = b"".join(
            build_packet(MsgType.SENSOR_DATA, seq=i, payload=f"burst={i}".encode())
            for i in range(N)
        )
        await src.write(burst)
        for i in range(N):
            msg_type, seq, payload = await parse_packet(dst)
            assert msg_type == MsgType.SENSOR_DATA
            assert seq      == i, f"Expected seq={i} got seq={seq}"

    async def test_no_data_crosses_without_send(self, servers):
        """Nothing sent → nothing arrives within 1s."""
        _, dst = servers
        with pytest.raises((asyncio.TimeoutError, TimeoutError)):
            await asyncio.wait_for(dst.read(1), timeout=1.0)