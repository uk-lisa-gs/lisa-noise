"""Pipeline orchestration and setup dataclass.

The cross-layer data contracts ``SegmentData`` and ``PipelineResult`` live in
:mod:`lisa_noise.types`; they are re-exported here for convenience.
"""

import logging
from lisa_noise.types import PipelineResult, SegmentData
from lisa_noise.pipeline.pipeline import Pipeline, SetupData
logger = logging.getLogger(__name__)

__all__ = [
    "SegmentData",
    "SetupData",
    "PipelineResult",
    "Pipeline",
]
try:
    from lisa_noise.pipeline.modelled import ModelledPipeline
    __all__.append("ModelledPipeline")
except ImportError:
    logger.info(
        "Unable to import lisa_noise.pipeline.modelled.ModelledPipeline. "
        "Try running pip install lisa_noise[modelled]"
    )
try:
    from lisa_noise.pipeline.unmodelled import UnmodelledPipeline
    __all__.append("UnmodelledPipeline")
except ImportError:
    logger.info(
        "Unable to import lisa_noise.pipeline.modelled.ModelledPipeline. "
        "Try running pip install lisa_noise[unmodelled]"
    )
