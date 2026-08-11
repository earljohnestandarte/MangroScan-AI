"""Backward-compatible import for the combined inference orchestrator."""

from app.services.pipeline import InferencePipeline

InferenceService = InferencePipeline

__all__ = ["InferencePipeline", "InferenceService"]
