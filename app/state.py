"""State shared between the request threads and the background worker."""

CANCELLED: set[int] = set()  # run ids the user asked to stop


class Cancelled(Exception):
    """Raised inside the worker when the user pressed Stop."""
