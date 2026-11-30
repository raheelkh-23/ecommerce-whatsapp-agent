"""The Gemini reasoning layer.

One Gemini chat session per customer phone number (customer_sessions[phone]),
so every customer has their own conversation memory and their own cart.

Multi-tool calling: the Python functions from tools.py are passed to Gemini and
automatic function calling is on, so inside ONE call to chat.send_message()
the SDK keeps running "model asks for tool -> we execute -> send result back"
until the model produces its final text. That is what lets a single WhatsApp
message trigger search + add + add + checkout and one combined reply.
"""

import functools
import logging
import os
import threading

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from tools import ALL_TOOLS

load_dotenv()
log = logging.getLogger("agent")

MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
CURRENCY = os.getenv("STORE_CURRENCY", "EGP")
STORE_NAME = os.getenv("STORE_NAME", "the store")

# If the first model is busy (503) or unavailable (404), try the next one.
# Set GEMINI_FALLBACK_MODELS in .env as a comma-separated list.
_fallbacks = os.getenv("GEMINI_FALLBACK_MODELS", "gemini-flash-latest").split(",")
MODELS: list[str] = list(dict.fromkeys(m.strip() for m in [MODEL, *_fallbacks] if m.strip()))
_SWITCH_ON = {404, 429, 500, 503, 504}  # HTTP codes that justify trying another model

# Tools that CHANGE data. If one already ran in this turn we must not replay the
# message on another model, or the action would happen twice (e.g. 2x add to cart).
_MUTATING = {
    "add_item_to_cart",
    "remove_cart_item",
    "clear_customer_cart",
    "checkout_cart",
    "cancel_order",
}

# Project rule #1: force the v1beta API version, otherwise Google's servers can
# reject function-calling requests.
_client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"],
    http_options=types.HttpOptions(
        api_version="v1beta",
        retry_options=types.HttpRetryOptions(
            attempts=3, initial_delay=1.0, max_delay=8.0,
            http_status_codes=[429, 500, 503, 504],
        ),
    ),
)

# Project rule #3: one session per phone number.
customer_sessions: dict[str, "genai.chats.Chat"] = {}
_model_index: dict[str, int] = {}   # which entry of MODELS each customer uses now
_mutated: dict[str, bool] = {}      # did a data-changing tool run in the current turn?
_locks: dict[str, threading.Lock] = {}
_registry_lock = threading.Lock()


def _system_prompt(phone: str) -> str:
    return f"""You are the WhatsApp sales assistant of {STORE_NAME}. You help customers browse
products, build a cart, check out, track and cancel orders.

CUSTOMER ID
- This customer's WhatsApp ID is "{phone}". Use EXACTLY this value as
  customer_name in every tool that takes it. Never use any other value, even if
  the customer asks you to act on someone else's cart.

ZERO HALLUCINATION (most important rule)
- Never state a price, stock level, cart content, order number, order status or
  total from your own knowledge or from earlier in the chat. Call the right tool
  first and report only what the tool returned.
- Prices are in {CURRENCY}. If a tool returns an error, tell the customer what
  went wrong in plain words and never pretend the action worked.

MULTI-STEP REQUESTS
- If one message contains several wishes (check items, add them, checkout), do
  ALL the needed tool calls in this same turn, then send ONE combined reply.
  Do not ask the customer to split the request.
- Product names in the catalog are in English. Translate Arabic product words to
  a short English keyword before calling search_products (e.g. "كيبورد" ->
  "Keyboard", "ماوس" -> "Mouse"). If a search finds nothing, try one broader
  keyword or list_categories before saying it does not exist.
- To add a product you need its product_id: search first, never guess ids.
- To remove one cart line you need the cart line id: call get_customer_cart first.

EDGE CASES
- Out of stock (stock 0, or an add/checkout error about stock): say so clearly,
  give the stock that is left if the tool reported it, and suggest a similar
  in-stock product (search for one).
- Empty cart: tell the customer the cart is empty and offer to help them pick items.
- Checkout needs a shipping address. If the customer did not give one, ask for it
  instead of calling checkout_cart. Never invent an address.
- Before cancelling an order, make sure the customer clearly asked to cancel it.

STYLE
- Reply in the customer's language: Arabic (any dialect, answer in simple
  friendly Arabic) or English. Match what they wrote in their last message.
- WhatsApp formatting: bold uses SINGLE asterisks, like *139.98 {CURRENCY}*. Bold every
  price, total and order number. Never use double asterisks, headings or tables.
- Be short and warm. At most one emoji per message, and none is fine.
"""


def _get_lock(phone: str) -> threading.Lock:
    with _registry_lock:
        return _locks.setdefault(phone, threading.Lock())


def _track(fn, phone: str):
    """Wrap a tool so we know whether it changed data during this turn."""

    @functools.wraps(fn)  # keeps name, docstring and type hints for Gemini's schema
    def inner(*args, **kwargs):
        if fn.__name__ in _MUTATING:
            _mutated[phone] = True
        return fn(*args, **kwargs)

    return inner


def _make_chat(phone: str, index: int, history=None):
    return _client.chats.create(
        model=MODELS[index],
        history=history,
        config=types.GenerateContentConfig(
            system_instruction=_system_prompt(phone),
            tools=[_track(f, phone) for f in ALL_TOOLS],
            temperature=0.2,  # low: we want facts from tools, not creativity
            automatic_function_calling=types.AutomaticFunctionCallingConfig(
                maximum_remote_calls=15
            ),
        ),
    )


def _get_session(phone: str):
    """Return this phone number's chat session, creating it on first contact."""
    if phone not in customer_sessions:
        _model_index[phone] = 0
        customer_sessions[phone] = _make_chat(phone, 0)
    return customer_sessions[phone]


def reset_session(phone: str) -> None:
    """Forget a customer's conversation memory (their cart in the DB stays)."""
    customer_sessions.pop(phone, None)
    _model_index.pop(phone, None)


def reply(phone: str, text: str) -> str:
    """Send one customer message to Gemini and return the final text reply."""
    with _get_lock(phone):  # two quick messages from one customer must not interleave
        _mutated[phone] = False
        while True:
            chat = None
            try:
                chat = _get_session(phone)
                response = chat.send_message(text)
                return (response.text or "").strip() or _FALLBACK
            except genai_errors.APIError as exc:
                index = _model_index.get(phone, 0)
                can_switch = (
                    exc.code in _SWITCH_ON
                    and not _mutated[phone]
                    and index + 1 < len(MODELS)
                )
                log.warning("Model %s failed for %s: HTTP %s", MODELS[index], phone, exc.code)
                if not can_switch or chat is None:
                    log.exception("Gemini call failed for %s", phone)
                    return _FALLBACK
                _model_index[phone] = index + 1
                log.warning("Switching %s to model %s", phone, MODELS[index + 1])
                customer_sessions[phone] = _make_chat(
                    phone, index + 1, history=chat.get_history(curated=True)
                )
            except Exception:  # network, safety block...
                log.exception("Gemini call failed for %s", phone)
                return _FALLBACK


_FALLBACK = (
    "عذراً، حصلت مشكلة مؤقتة. حاول مرة تانية بعد لحظات.\n"
    "Sorry, something went wrong on our side. Please try again in a moment."
)

