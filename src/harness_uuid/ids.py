from __future__ import annotations

import random

BASE58 = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
BASE36 = "0123456789abcdefghijklmnopqrstuvwxyz"
HEX = "0123456789abcdef"


def tool_use_id(rng: random.Random) -> str:
    return "toolu_01" + "".join(rng.choice(BASE58) for _ in range(22))


def shell_id(rng: random.Random) -> str:
    return "b" + "".join(rng.choice(BASE36) for _ in range(8))


def agent_id(rng: random.Random) -> str:
    return "a" + "".join(rng.choice(HEX) for _ in range(16))


def session_uuid(rng: random.Random) -> str:
    h = "".join(rng.choice(HEX) for _ in range(32))
    return f"{h[:8]}-{h[8:12]}-4{h[13:16]}-a{h[17:20]}-{h[20:32]}"
