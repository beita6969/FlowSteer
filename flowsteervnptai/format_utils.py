def sanitize_feedback(fb: str) -> str:
    """"""
    if len(fb) > 500:
        return fb[:500] + "..."
    return fb
