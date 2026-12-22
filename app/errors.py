"""Application errors. Each carries an HTTP status and a message safe to show users."""


class AppError(Exception):
    status_code = 500

    def __init__(self, message: str, status_code: int | None = None, **extra):
        super().__init__(message)
        self.message = message
        self.status_code = status_code or self.status_code
        self.extra = extra


class ValidationError(AppError):
    status_code = 400


class NotFoundError(AppError):
    status_code = 404


class ConflictError(AppError):
    status_code = 409


class ServiceUnavailable(AppError):
    status_code = 503


class LLMError(AppError):
    status_code = 502


class RateLimited(LLMError):
    status_code = 429

    def __init__(self, message: str, retry_after: float | None = None):
        super().__init__(message, retry_after=retry_after)
        self.retry_after = retry_after
