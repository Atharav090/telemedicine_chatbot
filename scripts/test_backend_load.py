import sys
import asyncio
from pathlib import Path

# Ensure workspace root is on sys.path
ROOT = str(Path(__file__).resolve().parents[1])
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend import lifespan, FastAPI

async def test():
    async with lifespan(FastAPI()):
        print('Backend loaded successfully')

if __name__ == '__main__':
    asyncio.run(test())