"""HTTP service exposing a :class:`~quiver.database.Database` over REST."""

from quiver.server.app import create_app

__all__ = ["create_app"]
