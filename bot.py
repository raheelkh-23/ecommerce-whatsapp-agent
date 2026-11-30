"""Live WhatsApp gateway (INGRESS layer) using neonize.

First run prints a QR code in the terminal: WhatsApp > Linked devices >
Link a device > scan it. The login is saved in SESSION_DB, so later runs
reconnect without a QR.

Only the plumbing lives here. All thinking is in agent.reply(phone, text).
"""

import logging
import os

from dotenv import load_dotenv
from neonize.client import NewClient
from neonize.events import ConnectedEv, MessageEv
from neonize.utils.enum import ChatPresence, ChatPresenceMedia

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
log = logging.getLogger("bot")

from agent import reply  # noqa: E402  (after load_dotenv so GEMINI_API_KEY is set)

SESSION_DB = os.getenv("WHATSAPP_SESSION_DB", "whatsapp_session.sqlite3")
client = NewClient(SESSION_DB)


@client.event(ConnectedEv)
def on_connected(_: NewClient, __: ConnectedEv) -> None:
    log.info("WhatsApp connected. The store agent is live.")


def _extract_text(message: MessageEv) -> str:
    """Plain text of a message, or "" for images, stickers, voice notes..."""
    msg = message.Message
    return (msg.conversation or msg.extendedTextMessage.text or "").strip()


@client.event(MessageEv)
def on_message(cli: NewClient, message: MessageEv) -> None:
    source = message.Info.MessageSource
    if source.IsFromMe or source.IsGroup:  # ignore our own messages and groups
        return

    text = _extract_text(message)
    chat = source.Chat
    if not text:
        cli.send_message(chat, "أرسل لي رسالة نصية من فضلك.\nPlease send a text message.")
        return

    # Session key = the customer's WhatsApp ID. It is also the cart owner name.
    phone = chat.User
    log.info("%s: %s", phone, text)

    try:
        cli.send_chat_presence(
            chat,
            ChatPresence.CHAT_PRESENCE_COMPOSING,
            ChatPresenceMedia.CHAT_PRESENCE_MEDIA_TEXT,
        )  # "typing..." while Gemini thinks
    except Exception:
        pass  # cosmetic only

    answer = reply(phone, text)
    cli.send_message(chat, answer)
    log.info("-> %s: %s", phone, answer.replace("\n", " ")[:120])


if __name__ == "__main__":
    client.connect()

