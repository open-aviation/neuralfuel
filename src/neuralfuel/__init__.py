"""neuralfuel: train and validate a neural aircraft fuel-flow model on flight data
with accurate fuel records."""

__version__ = "0.1"


class OsintTierWarning(UserWarning):
    """neuralfuel.model.load found only an OSINT-tier model for the requested type."""
