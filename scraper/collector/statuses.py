"""Video statuses. The first group is from SRS FR-7.6 / SDS 3.3.
AWAITING_APPROVAL and SKIPPED are added for the admin approval step."""
AWAITING_APPROVAL = "Awaiting approval"   # found, waiting for an admin to decide
SKIPPED = "Skipped"                       # admin decided not to download it
QUEUED = "Queued"                         # downloaded, waiting for the GPU worker
SENT_FOR_ANALYSIS = "Sent for analysis"   # handed to the monitoring prototype (collector.send_to_analysis)
ANALYSED = "Analysed"
FAILED = "Failed"
MEDIA_NOT_AVAILABLE = "Media not available"
TOO_LONG = "Too long"
TOO_LARGE = "Too large"
NO_USABLE_FACE = "No usable face"
DEFERRED = "Deferred"

# a video in one of these can still be downloaded by an admin
DOWNLOADABLE = (AWAITING_APPROVAL, QUEUED, FAILED)
