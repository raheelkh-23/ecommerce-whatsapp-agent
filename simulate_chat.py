"""Terminal chat simulator: test the agent and the tools with no phone.

    python simulate_chat.py                # pretends to be phone 201000000001
    python simulate_chat.py 201111111111   # pretend to be another customer

Commands inside the chat:  /tools  show tool calls   /reset  new conversation
                           /quit   exit
Open two terminals with different numbers to see that carts are isolated.
"""

import sys

from agent import reply, reset_session
import tools

# Print every tool call so you can SEE the multi-tool pipeline working.
_show_calls = True


def _wrap(fn):
    def inner(*args, **kwargs):
        result = fn(*args, **kwargs)
        if _show_calls:
            shown = ", ".join([*map(repr, args), *(f"{k}={v!r}" for k, v in kwargs.items())])
            print(f"   [tool] {fn.__name__}({shown})")
        return result

    inner.__name__ = fn.__name__
    inner.__doc__ = fn.__doc__
    inner.__annotations__ = fn.__annotations__
    inner.__wrapped__ = fn  # keeps the exact signature for the schema
    return inner


def main() -> None:
    global _show_calls
    phone = sys.argv[1] if len(sys.argv) > 1 else "201000000001"

    # Swap in logging wrappers BEFORE the session is created.
    import agent

    agent.ALL_TOOLS = [_wrap(f) for f in tools.ALL_TOOLS]

    print(f"Chatting as {phone}.  /tools toggles tool logs, /reset, /quit\n")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text == "/quit":
            break
        if text == "/reset":
            reset_session(phone)
            print("(conversation reset)")
            continue
        if text == "/tools":
            _show_calls = not _show_calls
            print(f"(tool logs {'on' if _show_calls else 'off'})")
            continue
        print(f"bot> {reply(phone, text)}\n")


if __name__ == "__main__":
    main()
