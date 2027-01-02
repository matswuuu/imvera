"""Tags (`namespace:name`) on images, with per-row source and confidence.

Manual tags and the tag tables are exported here. `tagging.models` defines the interface
every model implements. AI tagging (`imvera tag`, method `ai`) lives in `tagging.ai_tagger` (the
OpenAI-compatible model) and `tagging.ai_tagging` (the run), web tagging (method `web`)
in `tagging.web_search`, `tagging.web_tagger` and `tagging.web_tagging`, and the local
classifier (method `cosplay`) in `tagging.cosplay_tagger`; import them
directly, never from here: migrations import this package, and must not load models.
"""

from imvera.tagging.schema import (
    COSPLAY_SOURCE,
    MANUAL_SOURCE,
    WEB_SOURCE,
    ImageTag,
    ImageTagging,
    Tag,
    WebSearch,
)
from imvera.tagging.service import (
    AppliedTag,
    TagChange,
    add_manual_tags,
    carry_over_manual_tags,
    filled_namespaces,
    get_or_create_tags,
    outranked_tags,
    remove_manual_tags,
    replace_model_tags,
    tags_for_images,
)
from imvera.tagging.tags import InvalidTagError, TagName

__all__ = [
    "COSPLAY_SOURCE",
    "MANUAL_SOURCE",
    "WEB_SOURCE",
    "AppliedTag",
    "ImageTag",
    "ImageTagging",
    "InvalidTagError",
    "Tag",
    "TagChange",
    "TagName",
    "WebSearch",
    "add_manual_tags",
    "carry_over_manual_tags",
    "filled_namespaces",
    "get_or_create_tags",
    "outranked_tags",
    "remove_manual_tags",
    "replace_model_tags",
    "tags_for_images",
]
