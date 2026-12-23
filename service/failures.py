"""Why an analysis stopped, as a code the lesson keeps and the words a teacher reads."""

import math

from .queue import FAILED

MAX_SECONDS = 5400
MAX_PIXELS = 9_000_000
# Running the same file again gives the same answer.
PERMANENT = {"unreadable", "too_long", "too_short", "too_large", "no_signals"}


class Failure(ValueError):
    def __init__(self, reason="unknown", **details):
        super().__init__(reason)
        self.reason = reason
        self.details = details

    def record(self):
        return {"reason": self.reason, **self.details}


def retryable(reason):
    return reason not in PERMANENT


def span(seconds):
    hours, minutes = divmod(math.ceil(seconds / 60), 60)
    return f"{hours} h {minutes} min" if hours else f"{minutes} min"


def message(failure):
    d = failure.details
    match failure.reason:
        case "too_long":
            return f"This video is {span(d['seconds'])}; the limit is {MAX_SECONDS // 60} min."
        case "too_short":
            return "This video is shorter than 1 second. Choose the full recording."
        case "too_large":
            return f"This video is {d['width']} × {d['height']} pixels; the limit is {MAX_PIXELS // 1_000_000} million pixels, about the size of a 4K video."
        case "unreadable":
            return "We could not read this video. Check that it plays, then save it again as an MP4, MOV or WebM."
        case "no_signals":
            return "This video has no sound and we could not check hand movements, so there is nothing to analyze."
        case "timeout":
            return "Analyzing this video took too long, so we stopped. Try again when the computer is less busy."
        case _:
            return FAILED
