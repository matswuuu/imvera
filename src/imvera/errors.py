"""Errors shared across packages."""


class ImveraError(Exception):
    """An expected failure with a message meant for the user.

    The CLI prints it on one line, without a traceback, and exits with status 1.
    """
