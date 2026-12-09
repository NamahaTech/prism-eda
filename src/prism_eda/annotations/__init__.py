"""Local robotics annotation. Import explicitly; core EDA does not depend on it."""

from .models import Annotation, Episode, Object, Stream
from .project import AnnotationProject
from .recordings import attach_telemetry
from .store import ConflictError
from .tracks import box_at
from .windows import derive_subepisode

__all__ = [
    "Annotation",
    "AnnotationProject",
    "ConflictError",
    "Episode",
    "Object",
    "Stream",
    "box_at",
    "attach_telemetry",
    "derive_subepisode",
]
