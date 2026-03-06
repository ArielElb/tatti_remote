import struct
from enum import IntEnum
from dataclasses import dataclass
from .crc import calc_crc16
PKT_MAGIC = b'\xBE\xEF'

class MsgType(IntEnum):
    SENSOR_DATA = 0x01
    ACK         = 0x03
    CMD_PING    = 0x12

@dataclass
class Packet:
    msg_type: MsgType
    seq: int
    payload: bytes = b''

    def serialize(self) -> bytes:
        """Standardizes the wire format."""
        header = struct.pack('<2sBHH', PKT_MAGIC, int(self.msg_type), self.seq, len(self.payload))
        body = header + self.payload
        crc = calc_crc16(body)
        return body + struct.pack('<H', crc)