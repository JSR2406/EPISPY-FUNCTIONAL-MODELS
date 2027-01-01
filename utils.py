"""External location, weather and other enrichments are disabled.
No fabricated environmental defaults or external user-data transfer.
"""
def get_environmental_data(*args, **kwargs):
    raise RuntimeError("External enrichment disabled in research-only mode.")
