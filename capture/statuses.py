"""Video statuses, in pipeline order."""
DISCOVERED = "discovered"              # metadata saved, passed filters, waiting for download
FILTERED_OUT = "filtered_out"          # metadata says not relevant / too long / unsafe -> never downloaded
DOWNLOADED = "downloaded"              # file on disk, waiting for face verification
DOWNLOAD_FAILED = "download_failed"     # retried automatically with backoff until CAPTURE_MAX_ATTEMPTS
MEDIA_UNAVAILABLE = "media_unavailable" # private / removed / age-locked: permanent, not retried
VERIFY_FAILED = "verify_failed"         # file could not be read for face verification
ACTOR_CONFIRMED = "actor_confirmed"    # face verification found the onboarded actor -> goes to AI pipeline
ACTOR_UNCERTAIN = "actor_uncertain"    # some similarity, needs a human look
ACTOR_NOT_PRESENT = "actor_not_present"
NO_FACE = "no_face"
SPLIT_SCREEN = "split_screen"          # actor appears twice in one frame (real vs fake comparison) -> excluded
VERIFY_SKIPPED = "verify_skipped"      # face models not installed; metadata-only decision
ANALYSED = "analysed"                  # AI pipeline posted a real/fake result

READY_FOR_ANALYSIS = (ACTOR_CONFIRMED, VERIFY_SKIPPED)
