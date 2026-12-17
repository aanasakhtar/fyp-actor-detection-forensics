"""Actor-targeted YouTube data capture pipeline (FYP: Talent Marketplace & AI Likeness Monitoring).

Flow:  onboarded actor profile + reference faces
       -> YouTube search (real-intent and fake-intent queries, yt-dlp)
       -> metadata relevance + weak real/fake label
       -> download (capped)
       -> face verification (SCRFD + ArcFace from src/pipeline) against the actor's references
       -> verified videos queued for the AI deepfake pipeline, results shown via the API.
"""
__version__ = "0.1.0"
