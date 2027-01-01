"""Model interface and discovery. The models that ship are the tagger in
`imvera.tagging.ai_tagger`, the duplicate judge in `imvera.deduplication.ai_judge` and the
image assessor in `imvera.quality.ai_assessor`, all on the OpenAI-compatible client in
`openai_vision`; `batch` sends many pictures to one of them. Import those two modules
directly: they are not exported here."""

from imvera.tagging.models.base import (
    ImageModel,
    PairModel,
    TaggingModel,
    TagPrediction,
    loaded,
)
from imvera.tagging.models.registry import (
    ENTRY_POINT_GROUP,
    ModelNotFoundError,
    available_models,
    load_model_class,
)

__all__ = [
    "ENTRY_POINT_GROUP",
    "ImageModel",
    "ModelNotFoundError",
    "PairModel",
    "TagPrediction",
    "TaggingModel",
    "available_models",
    "load_model_class",
    "loaded",
]
