"""Tag names: `namespace:name`, e.g. `character:Raiden Shogun`."""

import re
from dataclasses import dataclass
from typing import Self

from imvera.errors import ImveraError

_NAMESPACE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,63}$")
_MAX_NAME_LENGTH = 200


class InvalidTagError(ImveraError):
    pass


@dataclass(frozen=True, slots=True, order=True)
class TagName:
    namespace: str
    name: str

    @classmethod
    def parse(cls, text: str) -> Self:
        """Parse `namespace:name`. The namespace is lower-cased; the name keeps its case and
        may itself contain colons (only the first colon separates)."""
        namespace, separator, name = text.partition(":")
        if not separator:
            msg = f"Tag {text!r} needs a namespace, e.g. 'character:{text.strip()}'"
            raise InvalidTagError(msg)
        return cls.create(namespace, name)

    @classmethod
    def create(cls, namespace: str, name: str) -> Self:
        namespace = namespace.strip().lower()
        name = " ".join(name.split())
        if not _NAMESPACE.match(namespace):
            msg = (
                f"Invalid tag namespace {namespace!r}: use lowercase letters, digits, "
                "'_', '-' or '.', starting with a letter or digit"
            )
            raise InvalidTagError(msg)
        if not name:
            msg = f"Tag in namespace {namespace!r} has an empty name"
            raise InvalidTagError(msg)
        if len(name) > _MAX_NAME_LENGTH:
            msg = f"Tag name longer than {_MAX_NAME_LENGTH} characters: {name[:40]!r}..."
            raise InvalidTagError(msg)
        return cls(namespace, name)

    def __str__(self) -> str:
        return f"{self.namespace}:{self.name}"
