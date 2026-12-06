"""Exception hierarchy. Every error raised by quiver derives from QuiverError."""


class QuiverError(Exception):
    """Base class for all quiver errors."""


class InvalidVectorError(QuiverError, ValueError):
    """A vector has the wrong shape, contains NaN/inf, or is zero under cosine."""


class InvalidFilterError(QuiverError, ValueError):
    """A metadata filter expression is malformed."""


class InvalidConfigError(QuiverError, ValueError):
    """A collection or index configuration value is out of range."""


class CollectionNotFoundError(QuiverError, KeyError):
    """The requested collection does not exist."""


class CollectionExistsError(QuiverError):
    """A collection with this name already exists."""


class PointNotFoundError(QuiverError, KeyError):
    """The requested point id does not exist in the collection."""


class StorageError(QuiverError):
    """On-disk state is unreadable (for reasons other than a torn WAL tail)."""


class InvalidRequestError(QuiverError, ValueError):
    """A request parameter (k, ef, weights, ...) is out of range."""


class InvalidPointError(InvalidRequestError):
    """A point has an invalid id, payload or text."""
