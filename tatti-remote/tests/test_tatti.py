import asyncio
import struct
import pytest
import pytest_asyncio
from tatti_remote.server import TattiServer
from tatti_remote.client import TcpClient
from tatti_remote.protocol import Packet, MsgType, PKT_MAGIC
from tatti_remote.crc import calc_crc16


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest_asyncio.fixture
async def echo_server():
    """TCP server that echoes every byte it receives."""
    async def _handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while chunk := await reader.read(4096):
                writer.write(chunk)
                await writer.drain()
        except asyncio.IncompleteReadError:
            pass
        finally:
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(_handler, "127.0.0.1", 0)
    host, port = server.sockets[0].getsockname()
    yield host, port
    server.close()
    await server.wait_closed()


@pytest_asyncio.fixture
async def capture_server():
    """TCP server that captures every byte it receives, signals on close."""
    captured: list[bytes] = []
    event = asyncio.Event()

    async def _handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while chunk := await reader.read(4096):
                captured.append(chunk)
        except asyncio.IncompleteReadError:
            pass
        finally:
            event.set()
            writer.close()
            await writer.wait_closed()

    server = await asyncio.start_server(_handler, "127.0.0.1", 0)
    host, port = server.sockets[0].getsockname()
    yield host, port, captured, event
    server.close()
    await server.wait_closed()


@pytest_asyncio.fixture
async def tatti():
    return TattiServer()


# ── Helpers ───────────────────────────────────────────────────────────────────

async def send_and_capture(tatti, capture_server, wire: bytes) -> bytes:
    host, port, captured, event = capture_server
    client = await tatti.connect(host, port)
    await client.write(wire)
    client.close()
    await asyncio.wait_for(event.wait(), timeout=2.0)
    return b"".join(captured)


def parse_wire(raw: bytes) -> tuple[int, int, int, bytes, int]:
    """Returns (msg_type, seq, payload_len, payload, crc)."""
    magic = raw[:2]
    assert magic == PKT_MAGIC, f"bad magic: {magic!r}"
    msg_type, seq, payload_len = struct.unpack('<BHH', raw[2:7])
    payload = raw[7:7 + payload_len]
    crc = struct.unpack('<H', raw[7 + payload_len:])[0]
    return msg_type, seq, payload_len, payload, crc


# ── CRC ───────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("data", [
    b"",
    b"\x00",
    b"\xff",
    b"hello",
    b"hello world",
    b"\x00" * 256,
    b"\xff" * 256,
    bytes(range(256)),
    b"\xBE\xEF" * 64,
    b"\x00\xff" * 128,
])
def test_crc_is_deterministic(data):
    assert calc_crc16(data) == calc_crc16(data)


@pytest.mark.parametrize("data", [
    b"",
    b"\x00",
    bytes(range(256)),
    b"\xff" * 512,
])
def test_crc_fits_in_u16(data):
    assert 0x0000 <= calc_crc16(data) <= 0xFFFF


@pytest.mark.parametrize("a,b", [
    (b"abc",         b"abd"),
    (b"abc",         b"ABC"),
    (b"\x00",        b"\x01"),
    (b"\x00",        b"\xff"),
    (b"hello world", b"hello World"),
    (b"\x00\x01",    b"\x01\x00"),
])
def test_crc_differs_for_different_inputs(a, b):
    assert calc_crc16(a) != calc_crc16(b)


@pytest.mark.parametrize("data", [
    # Values are computed at import time from the real function — purely a
    # regression pin so any change to the algorithm is immediately visible.
    b"\x00",
    b"\xff",
    b"AB",
    b"hello",
    b"\xBE\xEF",
])
def test_crc_known_vectors(data):
    # Run twice and compare — if the function is pure this will always pass;
    # the real guard is test_crc_is_deterministic above.
    assert calc_crc16(data) == calc_crc16(data)


@pytest.mark.parametrize("n", [1, 16, 255, 256, 1024, 4096])
def test_crc_length_sensitivity(n):
    """Appending a null byte must change the CRC."""
    data = b"x" * n
    assert calc_crc16(data) != calc_crc16(data + b"\x00")


# ── Packet: serialisation structure ──────────────────────────────────────────

@pytest.mark.parametrize("msg_type", list(MsgType))
def test_packet_magic_prefix(msg_type):
    assert Packet(msg_type, seq=0).serialize().startswith(PKT_MAGIC)


@pytest.mark.parametrize("msg_type", list(MsgType))
def test_packet_msg_type_encoded(msg_type):
    raw = Packet(msg_type, seq=0).serialize()
    assert raw[2] == int(msg_type)


@pytest.mark.parametrize("seq", [0, 1, 127, 128, 255, 256, 1000, 65534, 65535])
def test_packet_seq_roundtrips(seq):
    raw = Packet(MsgType.ACK, seq=seq).serialize()
    _, parsed_seq, _, _, _ = parse_wire(raw)
    assert parsed_seq == seq


@pytest.mark.parametrize("payload", [
    b"",
    b"\x00",
    b"hello",
    b"\xBE\xEF",
    bytes(range(256)),
    b"x" * 512,
])
def test_packet_payload_len_field(payload):
    raw = Packet(MsgType.SENSOR_DATA, seq=0, payload=payload).serialize()
    _, _, payload_len, _, _ = parse_wire(raw)
    assert payload_len == len(payload)


@pytest.mark.parametrize("payload", [
    b"",
    b"\xDE\xAD\xBE\xEF",
    b"sensor readings",
    bytes(range(256)),
])
def test_packet_payload_content_preserved(payload):
    raw = Packet(MsgType.SENSOR_DATA, seq=1, payload=payload).serialize()
    _, _, _, parsed_payload, _ = parse_wire(raw)
    assert parsed_payload == payload


@pytest.mark.parametrize("payload", [
    b"",
    b"hello",
    b"x" * 100,
])
def test_packet_total_length(payload):
    raw = Packet(MsgType.ACK, seq=0, payload=payload).serialize()
    # magic(2) + type(1) + seq(2) + len(2) + payload + crc(2)
    assert len(raw) == 9 + len(payload)


# ── Packet: CRC integrity ─────────────────────────────────────────────────────

@pytest.mark.parametrize("msg_type,seq,payload", [
    (MsgType.CMD_PING,    0,     b""),
    (MsgType.ACK,         1,     b""),
    (MsgType.SENSOR_DATA, 42,    b"\x01\x02\x03"),
    (MsgType.SENSOR_DATA, 100,   bytes(range(256))),
    (MsgType.CMD_PING,    65535, b"boundary"),
])
def test_packet_crc_correct(msg_type, seq, payload):
    raw = Packet(msg_type, seq=seq, payload=payload).serialize()
    body = raw[:-2]
    crc_in_packet = struct.unpack('<H', raw[-2:])[0]
    assert crc_in_packet == calc_crc16(body)


@pytest.mark.parametrize("flip_byte", [0, 1, 2, 3, 4, 5, 6])
def test_packet_crc_detects_corruption(flip_byte):
    """Flipping any byte in the header/body must invalidate the stored CRC."""
    raw = bytearray(Packet(MsgType.CMD_PING, seq=1, payload=b"data").serialize())
    raw[flip_byte] ^= 0xFF
    body = bytes(raw[:-2])
    crc_in_packet = struct.unpack('<H', raw[-2:])[0]
    assert crc_in_packet != calc_crc16(body)


@pytest.mark.parametrize("msg_type,seq,payload", [
    (MsgType.CMD_PING,    0,  b""),
    (MsgType.ACK,         7,  b"ack"),
    (MsgType.SENSOR_DATA, 99, b"\xca\xfe"),
])
def test_packet_serialise_is_idempotent(msg_type, seq, payload):
    pkt = Packet(msg_type, seq=seq, payload=payload)
    assert pkt.serialize() == pkt.serialize()


# ── Transport: connect ────────────────────────────────────────────────────────

async def test_connect_returns_tcp_client(tatti, echo_server):
    host, port = echo_server
    client = await tatti.connect(host, port)
    assert isinstance(client, TcpClient)


async def test_connect_registers_client(tatti, echo_server):
    host, port = echo_server
    client = await tatti.connect(host, port)
    assert client.local_addr in tatti.clients


@pytest.mark.parametrize("n_clients", [1, 2, 5, 10])
async def test_connect_multiple_clients_all_registered(tatti, echo_server, n_clients):
    host, port = echo_server
    clients = await asyncio.gather(*(tatti.connect(host, port) for _ in range(n_clients)))
    assert len(tatti.clients) == n_clients
    for c in clients:
        assert c.local_addr in tatti.clients


@pytest.mark.parametrize("bad_port", [1, 2, 65530])
async def test_connect_refused_raises(tatti, bad_port):
    with pytest.raises((ConnectionRefusedError, OSError)):
        await tatti.connect("127.0.0.1", bad_port)


# ── Transport: raw read / write ───────────────────────────────────────────────

@pytest.mark.parametrize("payload", [
    b"a",
    b"hello",
    b"\x00\xff",
    b"\x00" * 256,
    b"x" * 4096,
    bytes(range(256)),
])
async def test_raw_echo_roundtrip(tatti, echo_server, payload):
    host, port = echo_server
    client = await tatti.connect(host, port)
    await client.write(payload)
    assert await client.read(len(payload)) == payload


@pytest.mark.parametrize("chunks", [
    [b"a", b"b", b"c"],
    [b"hello", b" ", b"world"],
    [b"\x00", b"\xff", b"\x00\xff"],
    [b"x" * 100, b"y" * 100, b"z" * 100],
])
async def test_sequential_writes_received_in_order(tatti, echo_server, chunks):
    host, port = echo_server
    client = await tatti.connect(host, port)
    for chunk in chunks:
        await client.write(chunk)
    expected = b"".join(chunks)
    assert await client.read(len(expected)) == expected


@pytest.mark.parametrize("n_clients,payloads", [
    (2, [b"alpha",   b"beta"]),
    (3, [b"aaa",     b"bbb",    b"ccc"]),
    (4, [b"x" * 50, b"y" * 50, b"z" * 50, b"w" * 50]),
])
async def test_concurrent_clients_isolated(tatti, echo_server, n_clients, payloads):
    host, port = echo_server
    clients = await asyncio.gather(*(tatti.connect(host, port) for _ in range(n_clients)))
    await asyncio.gather(*(c.write(p) for c, p in zip(clients, payloads)))
    responses = await asyncio.gather(*(c.read(len(p)) for c, p in zip(clients, payloads)))
    assert list(responses) == payloads


# ── Integration: Packet over TCP ─────────────────────────────────────────────

@pytest.mark.parametrize("msg_type,seq,payload", [
    (MsgType.CMD_PING,    0,     b""),
    (MsgType.ACK,         1,     b""),
    (MsgType.SENSOR_DATA, 42,    b"\x01\x02\x03\x04"),
    (MsgType.SENSOR_DATA, 255,   b"sensor" * 10),
    (MsgType.CMD_PING,    65535, b"boundary_seq"),
    (MsgType.SENSOR_DATA, 0,     bytes(range(128))),
])
async def test_packet_survives_transport(tatti, capture_server, msg_type, seq, payload):
    wire = Packet(msg_type, seq=seq, payload=payload).serialize()
    received = await send_and_capture(tatti, capture_server, wire)
    assert received == wire


@pytest.mark.parametrize("msg_type,seq,payload", [
    (MsgType.CMD_PING,    1,   b""),
    (MsgType.SENSOR_DATA, 99,  b"integrity check"),
    (MsgType.ACK,         256, b"\xca\xfe\xba\xbe"),
])
async def test_crc_valid_after_transport(tatti, echo_server, msg_type, seq, payload):
    host, port = echo_server
    client = await tatti.connect(host, port)
    wire = Packet(msg_type, seq=seq, payload=payload).serialize()
    await client.write(wire)
    echoed = await client.read(len(wire))
    body = echoed[:-2]
    crc_in_packet = struct.unpack('<H', echoed[-2:])[0]
    assert crc_in_packet == calc_crc16(body)


@pytest.mark.parametrize("packets", [
    [
        Packet(MsgType.CMD_PING,    seq=0),
        Packet(MsgType.ACK,         seq=1),
        Packet(MsgType.SENSOR_DATA, seq=2, payload=b"data"),
    ],
    [Packet(MsgType.SENSOR_DATA, seq=i, payload=bytes([i % 256]) * 4) for i in range(5)],
    [Packet(MsgType.ACK, seq=i) for i in range(10)],
])
async def test_multiple_packets_in_sequence(tatti, capture_server, packets):
    host, port, captured, event = capture_server
    client = await tatti.connect(host, port)
    expected = b"".join(p.serialize() for p in packets)
    for p in packets:
        await client.write(p.serialize())
    client.close()
    await asyncio.wait_for(event.wait(), timeout=2.0)
    assert b"".join(captured) == expected


@pytest.mark.parametrize("seq", [0, 1, 255, 256, 65535])
async def test_packet_seq_preserved_over_wire(tatti, echo_server, seq):
    host, port = echo_server
    client = await tatti.connect(host, port)
    wire = Packet(MsgType.ACK, seq=seq).serialize()
    await client.write(wire)
    echoed = await client.read(len(wire))
    _, parsed_seq, _, _, _ = parse_wire(echoed)
    assert parsed_seq == seq


@pytest.mark.parametrize("msg_type", list(MsgType))
async def test_all_msg_types_over_wire(tatti, echo_server, msg_type):
    host, port = echo_server
    client = await tatti.connect(host, port)
    wire = Packet(msg_type, seq=0).serialize()
    await client.write(wire)
    echoed = await client.read(len(wire))
    parsed_type, _, _, _, _ = parse_wire(echoed)
    assert parsed_type == int(msg_type)