import sys
import asyncio

if sys.platform.startswith("win"):
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import os
from dotenv import load_dotenv
from psycopg_pool import AsyncConnectionPool

load_dotenv()

async def test():
    db_url = os.environ["POSTGRES_URL"]
    print("Connecting to:", db_url)

    async with AsyncConnectionPool(db_url) as pool:
        async with pool.connection() as conn:
            res = await conn.execute("select 1;")
            print("Connected!", res)

asyncio.run(test())
