"""Account labels (NFR-10).

Logs and records name an account by a short label the team chooses, such as
``member-a``. They never hold an email address, so a label that looks like
one is refused wherever a label is taken.
"""

import re

_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}")


class AccountLabelError(ValueError):
    """An account label is not usable in logs and records."""


def validate_account_label(label: str) -> str:
    """Return ``label`` if it is a valid account label, else raise."""
    if "@" in label:
        raise AccountLabelError(
            "an account is named by a label, never by an email address (NFR-10)"
        )
    if not _LABEL.fullmatch(label):
        raise AccountLabelError(
            f"invalid account label {label!r}: use 1 to 32 letters, digits, '-' or '_', "
            "starting with a letter or digit"
        )
    return label
