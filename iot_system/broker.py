"""Local MQTT broker (amqtt). Swap for Mosquitto on the real gateway; nothing else changes."""
import asyncio, logging
from amqtt.broker import Broker
from common import BROKER_HOST, BROKER_PORT

logging.basicConfig(level=logging.ERROR)
import os
# 0.0.0.0 = reachable from the sensor boards on the same Wi-Fi (hotspot). BROKER_BIND=127.0.0.1 for laptop-only demos.
BIND = os.environ.get("BROKER_BIND", "0.0.0.0")
CFG = {"listeners": {"default": {"type": "tcp", "bind": f"{BIND}:{BROKER_PORT}"}},
       "sys_interval": 0, "auth": {"allow-anonymous": True}, "topic-check": {"enabled": False}}


async def main():
    b = Broker(CFG)
    await b.start()
    print(f"[broker] MQTT on {BIND}:{BROKER_PORT}")
    await asyncio.Event().wait()


if __name__ == "__main__":
    asyncio.run(main())
