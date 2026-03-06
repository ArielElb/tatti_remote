import asyncio
from typing import Dict, List
from .client import TcpClient

class TattiServer:
    def __init__(self, host: str = "127.0.0.1", port: int = 6000):
        self.host = host
        self.port = port
        self.server = None
        self.clients: Dict[tuple, TcpClient] = {}
        self._tasks: List[asyncio.Task] = []

    async def setup(self):
        """Starts the internal TCP listener."""
        self.server = await asyncio.start_server(self._on_arrival, self.host, self.port)
        print(f"[*] Server listening on {self.host}:{self.port}")

    async def connect(self, host: str, port: int) -> TcpClient:
        """INTERNAL: Opens the connection and wraps it in our TcpClient."""
        # The logic you wanted 'internal' happens here:
        reader, writer = await asyncio.open_connection(host, port)
        client = TcpClient(reader, writer)
        
        # Track and start the background read loop
        self._register_client(client)
        return client

    # server.py - _register_client
    def _register_client(self, client: TcpClient):
        self.clients[client.local_addr] = client

    async def _on_arrival(self, reader, writer):
        """Callback for the TCP server listener."""
        client = TcpClient(reader, writer)
        self._register_client(client)
        print(f"[*] New inbound connection from {client.addr}")


    async def start(self):
        """Gathers the listener and all background client tasks."""
        if not self.server:
            await self.setup()
        
        # This keeps the server running and all connection tasks active
        await asyncio.gather(self.server.serve_forever(), *self._tasks)

    # check if client is still connected by checking if the list is empty:
    def has_clients(self) -> bool:
        return len(self.clients) > 0