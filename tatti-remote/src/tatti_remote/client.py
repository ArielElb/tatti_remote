import asyncio

class TcpClient:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter):
        self._reader = reader
        self._writer = writer
        self.addr = writer.get_extra_info('peername')

    async def read(self, n: int) -> bytes:
        """Reads n bytes from the internal stream."""
        return await self._reader.readexactly(n)

    async def write(self, data: bytes):
        """Writes raw bytes to the internal stream."""
        self._writer.write(data)
        await self._writer.drain()

    def close(self):
        self._writer.close()

        # client.py — add this property
    @property
    def local_addr(self):
        return self._writer.get_extra_info('sockname')