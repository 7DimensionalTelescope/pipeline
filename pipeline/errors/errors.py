from __future__ import annotations


class PipelineError(Exception):
    pass


class UnknownProcessOrKindError(Exception):
    pass


# preprocess errors
class MasterFrameNotFoundError(Exception):
    pass


class PpflagNotFoundError(Exception):
    pass


# astrometry errors
class EarlyQARejectionError(Exception):
    """All images rejected by early QA"""

    pass


class BadWcsSolutionError(Exception):
    pass


class InvalidWcsSolutionError(Exception):
    pass


# class PointingError(Exception):
#     pass


# class PositionAngleError(Exception):
#     pass


class AlternativeSolverError(Exception):
    pass


class SolveFieldGenericError(Exception):
    pass


class ScampGenericError(Exception):
    """Note that there's ScampError too in the ProcessError registry.
    Mind namespace collisions"""

    pass


class AstrometryReferenceGenerationError(Exception):
    pass


class JointWcsError(Exception):
    pass


class SolutionEvaluationFailedError(Exception):
    pass


class ImageQualitySuspectedError(Exception):
    """Solution evaluation returned no metrics: blank or trailed frame suspected"""

    pass


# photometry errors
class NotEnoughSourcesError(Exception):
    pass


class NoReferenceSourceError(Exception):
    pass


class SextractorGenericError(Exception):
    pass


class FilterCheckError(Exception):
    pass


class FilterInventoryError(Exception):
    pass


class SkyCovarianceNotMeasuredError(Exception):
    pass


class PhotometryReferenceGenerationError(Exception):
    pass


class InferredFilterMismatchError(Exception):
    pass


class FilterMismatchError(Exception):
    pass


# imcoadd errors
class BackgroundArtifactError(Exception):
    pass


class SeeingVariationError(Exception):
    pass


class SwarpGenericError(Exception):
    pass


class EmptyReprojectionError(Exception):
    """An input image has no pixel on the coadd grid."""


class StagedCopyShortError(OSError):
    """A coadd input staged to local scratch came back shorter than its source."""


class ScratchBudgetShortError(Exception):
    """No local scratch can hold a multi-epoch factory; it runs on FACTORY_DIR."""


class CombineSlotBusyError(Exception):
    """A combine/stage slot stayed held past max_wait; the run yields its worker slot (rc 3)."""

    def __init__(self, kind: str, tag: str, waited: float):
        self.kind, self.tag, self.waited = kind, tag, waited
        super().__init__(f"{kind} slot {tag} still held after {waited:.0f} s")


# subtraction errors
class ReferenceImageNotFoundError(Exception):
    pass


class HotpantsGenericError(Exception):
    pass


# generic errors
class QualityCheckFailedError(Exception):
    pass


class AssumptionFailedError(Exception):
    pass


class PrerequisiteNotMetError(RuntimeError):
    pass


class GroupingError(Exception):
    """Input image inhomogeneities that lead to undefined behavior"""

    pass


class ParseError(ValueError):
    pass


class PreviousStageError(Exception):
    pass


class EmptyInputError(Exception):
    pass


class EmptyInputAfterSanityRejectionError(Exception):
    pass


class NoSpaceLeftOnDeviceError(OSError):
    """Disk full / ENOSPC from the OS or wrapped tools."""

    pass


class DependencyRegistrationError(Exception):
    """A derived product was valid but its dependency graph could not be recorded."""

    pass


class UnknownError(Exception):
    pass


class ConnectionError(Exception):
    pass
