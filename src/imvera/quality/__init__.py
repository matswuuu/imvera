"""Image quality: a vision model's assessment of single pictures (watermark, hidden parts,
technical quality) and the ranking that picks the best copy of a duplicate group to keep.

Only the schema and the pure ranking are exported here: migrations import this package,
and must not load models. Import `quality.assessment` (the `imvera duplicates rank` run)
and `quality.ai_assessor` (the OpenAI-compatible model) directly.
"""

from imvera.quality.ranking import Assessment, Candidate, KeeperRanking
from imvera.quality.schema import ImageAssessment

__all__ = ["Assessment", "Candidate", "ImageAssessment", "KeeperRanking"]
