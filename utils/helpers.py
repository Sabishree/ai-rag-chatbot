"""
helpers.py

Small shared utility functions used across the app.
"""

from datetime import datetime


def get_timestamp() -> str:
    """Return the current timestamp as a formatted string."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
