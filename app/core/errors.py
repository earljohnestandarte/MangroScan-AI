class MangroScanError(Exception):
    """Base class for expected service errors."""

    status_code = 500
    code = "service_error"


class UnauthorizedError(MangroScanError):
    status_code = 401
    code = "unauthorized"


class PayloadTooLargeError(MangroScanError):
    status_code = 413
    code = "payload_too_large"


class UnsupportedMediaError(MangroScanError):
    status_code = 415
    code = "unsupported_media_type"


class InvalidMediaError(MangroScanError):
    status_code = 422
    code = "invalid_media"


class ModelUnavailableError(MangroScanError):
    status_code = 503
    code = "model_unavailable"


class InferenceTimeoutError(MangroScanError):
    status_code = 504
    code = "inference_timeout"


class InferenceError(MangroScanError):
    status_code = 500
    code = "inference_failed"
