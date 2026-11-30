"""The 10 store tools the Gemini agent can call.

Every function:
  * has Type Hints and a Docstring, because google-genai builds the tool
    schema (name, description, parameters) directly from them;
  * talks to the FastAPI backend over HTTP (the backend is the single source
    of truth for prices, stock and orders);
  * NEVER raises. On failure it returns {"error": "..."} so the model can read
    the problem and explain it to the customer instead of crashing the turn.
"""

import os
from typing import Optional

import requests
from dotenv import load_dotenv

load_dotenv()

BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
TIMEOUT = 10  # seconds


def _call(method: str, path: str, **kwargs) -> dict:
    """Send one HTTP request to the backend and normalise the result.

    Returns the parsed JSON on success, or {"error": <message>} on any failure.
    """
    try:
        resp = requests.request(method, f"{BACKEND_URL}{path}", timeout=TIMEOUT, **kwargs)
    except requests.RequestException as exc:
        return {"error": f"Store backend is unreachable: {exc.__class__.__name__}"}

    try:
        body = resp.json()
    except ValueError:
        body = {}

    if resp.status_code >= 400:
        # FastAPI puts the human-readable reason in "detail".
        return {"error": body.get("detail", f"Backend returned HTTP {resp.status_code}")}
    return body


# --------------------------------------------------------------------------
# 01  Categories
# --------------------------------------------------------------------------
def list_categories() -> dict:
    """List all store categories (sections) that currently exist.

    Use this when the customer asks what the store sells or wants to browse.

    Returns:
        A dict with a "categories" list, each item having id, name, description.
    """
    data = _call("GET", "/categories")
    return data if "error" in data else {"categories": data}


# --------------------------------------------------------------------------
# 02  Search
# --------------------------------------------------------------------------
def search_products(
    keyword: Optional[str] = None,
    category_id: Optional[int] = None,
    in_stock_only: bool = False,
) -> dict:
    """Search products by name and/or category and return live price and stock.

    The keyword is matched against the English product name, so translate
    Arabic words to English first (e.g. "ماوس" -> "Mouse") and use a SHORT
    keyword of one or two words (e.g. "Keyboard", "Gaming Mouse").

    Args:
        keyword: Part of the product name, in English. Omit to list everything.
        category_id: Only return products of this category id.
        in_stock_only: If True, hide products whose stock is 0.

    Returns:
        A dict with a "products" list (id, name, description, price, stock,
        category_id) and a "count". An empty list means nothing matched.
    """
    params: dict = {"in_stock_only": in_stock_only, "limit": 100}
    if keyword:
        params["search"] = keyword
    if category_id is not None:
        params["category_id"] = category_id
    data = _call("GET", "/products", params=params)
    if "error" in data:
        return data
    return {"products": data, "count": len(data)}


# --------------------------------------------------------------------------
# 03  Product details
# --------------------------------------------------------------------------
def get_product_details(product_id: int) -> dict:
    """Get the full details of one product: description, price, remaining stock.

    Args:
        product_id: The numeric product id returned by search_products.

    Returns:
        A dict with id, name, description, price, stock, category_id,
        or {"error": ...} if the product does not exist.
    """
    return _call("GET", f"/products/{product_id}")


# --------------------------------------------------------------------------
# 04  View cart
# --------------------------------------------------------------------------
def get_customer_cart(customer_name: str) -> dict:
    """Show the items in the customer's cart and the total price.

    Args:
        customer_name: The customer's WhatsApp ID (given in the instructions).

    Returns:
        A dict with items (each has id = cart line id, product_name,
        unit_price, quantity, subtotal), total_items and total_price.
        An empty "items" list means the cart is empty.
    """
    return _call("GET", f"/cart/{customer_name}")


# --------------------------------------------------------------------------
# 05  Add to cart
# --------------------------------------------------------------------------
def add_item_to_cart(customer_name: str, product_id: int, quantity: int = 1) -> dict:
    """Add a quantity of a product to the customer's cart (checks stock).

    Args:
        customer_name: The customer's WhatsApp ID (given in the instructions).
        product_id: The numeric product id returned by search_products.
        quantity: How many units to add. Defaults to 1.

    Returns:
        The cart line (id, product_name, unit_price, quantity, subtotal),
        or {"error": ...} if the product is missing or stock is insufficient.
    """
    return _call(
        "POST",
        "/cart/items",
        json={"customer_name": customer_name, "product_id": product_id, "quantity": quantity},
    )


# --------------------------------------------------------------------------
# 06  Remove one cart line
# --------------------------------------------------------------------------
def remove_cart_item(item_id: int) -> dict:
    """Remove one line from the cart.

    Args:
        item_id: The cart LINE id ("id" field from get_customer_cart),
            not the product id.

    Returns:
        A confirmation message, or {"error": ...} if the line does not exist.
    """
    return _call("DELETE", f"/cart/items/{item_id}")


# --------------------------------------------------------------------------
# 07  Clear cart
# --------------------------------------------------------------------------
def clear_customer_cart(customer_name: str) -> dict:
    """Remove every item from the customer's cart so they can start over.

    Args:
        customer_name: The customer's WhatsApp ID (given in the instructions).

    Returns:
        A confirmation message.
    """
    return _call("DELETE", f"/cart/{customer_name}")


# --------------------------------------------------------------------------
# 08  Checkout
# --------------------------------------------------------------------------
def checkout_cart(customer_name: str, shipping_address: str) -> dict:
    """Place the order for everything in the cart, deduct stock, create an order.

    Only call this when the customer clearly wants to buy AND has given a
    shipping address. Ask for the address if it is missing.

    Args:
        customer_name: The customer's WhatsApp ID (given in the instructions).
        shipping_address: Delivery address exactly as the customer wrote it.

    Returns:
        The order (id, items, total_price, status, shipping_address), or
        {"error": ...} if the cart is empty or an item ran out of stock.
    """
    return _call(
        "POST",
        "/orders/checkout",
        json={
            "customer_name": customer_name,
            "customer_phone": customer_name,
            "shipping_address": shipping_address,
        },
    )


# --------------------------------------------------------------------------
# 09  Track order
# --------------------------------------------------------------------------
def track_order(order_id: int) -> dict:
    """Look up the current status and contents of an order by its number.

    Args:
        order_id: The numeric order id (the customer's order number).

    Returns:
        The order (id, status, items, total_price, shipping_address), or
        {"error": ...} if no such order exists.
    """
    return _call("GET", f"/orders/{order_id}")


# --------------------------------------------------------------------------
# 10  Cancel order
# --------------------------------------------------------------------------
def cancel_order(order_id: int) -> dict:
    """Cancel an order and automatically return its items to stock.

    Orders that are already shipped or delivered cannot be cancelled.

    Args:
        order_id: The numeric order id to cancel.

    Returns:
        The updated order with status "cancelled", or {"error": ...}.
    """
    return _call("PUT", f"/orders/{order_id}/cancel")


# The list handed to Gemini. Order matches the project's tools catalog.
ALL_TOOLS = [
    list_categories,
    search_products,
    get_product_details,
    get_customer_cart,
    add_item_to_cart,
    remove_cart_item,
    clear_customer_cart,
    checkout_cart,
    track_order,
    cancel_order,
]

