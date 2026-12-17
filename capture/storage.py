"""Media storage: where downloaded videos and evidence frames live (metadata is in the database).

    key = "videos/<actor_id>/<youtube_id>.mp4"   or   "evidence/<actor_id>/<youtube_id>/frame_0_12.0s.jpg"

LocalStorage  (default)  files under CAPTURE_MEDIA_ROOT (a server volume).
S3Storage                any S3-compatible bucket: AWS S3, Cloudflare R2, MinIO. Needs `pip install boto3`
                         and the usual AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY env vars.
GoogleDriveStorage       Google Drive (CAPTURE_STORAGE=gdrive). Same folder layout inside one root folder
                         ("FYP Capture Media"); the Drive file id is saved in the database (videos.storage_ref).
                         One-time sign-in:  python -m capture.cli gdrive-auth

Usage:  path = storage.work_path(key)  -> write the file there  -> storage.commit(key)
        storage.local_copy(key) gives a local path for reading (S3 downloads to a cache first).
"""
import shutil
from pathlib import Path

from capture import config


class LocalStorage:
    kind = "local"

    def __init__(self, root=None):
        self.root = Path(root or config.MEDIA_ROOT)

    def work_path(self, key):
        p = self.root / key
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def commit(self, key):
        return None                              # already in place; no external reference

    def exists(self, key):
        return bool(key) and (self.root / key).exists()

    def local_copy(self, key, ref=None):
        return self.root / key

    def url(self, key, ref=None):
        return None                              # served by the API (FileResponse)

    def delete(self, key):
        p = self.root / key
        if p.exists():
            p.unlink()


class S3Storage:
    kind = "s3"

    def __init__(self, bucket=None, endpoint_url=None, prefix=None):
        import boto3
        self.bucket = bucket or config.S3_BUCKET
        if not self.bucket:
            raise RuntimeError("CAPTURE_S3_BUCKET is not set")
        self.prefix = prefix if prefix is not None else config.S3_PREFIX
        self.s3 = boto3.client("s3", endpoint_url=endpoint_url or config.S3_ENDPOINT_URL)
        self.work = Path(config.WORK_DIR)

    def _k(self, key):
        return f"{self.prefix.rstrip('/')}/{key}" if self.prefix else key

    def work_path(self, key):
        p = self.work / key
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def commit(self, key):
        p = self.work / key
        self.s3.upload_file(str(p), self.bucket, self._k(key))
        p.unlink(missing_ok=True)
        return self._k(key)

    def exists(self, key):
        try:
            self.s3.head_object(Bucket=self.bucket, Key=self._k(key))
            return True
        except Exception:
            return False

    def local_copy(self, key, ref=None):
        p = self.work / "cache" / key
        if not p.exists():
            p.parent.mkdir(parents=True, exist_ok=True)
            self.s3.download_file(self.bucket, self._k(key), str(p))
        return p

    def url(self, key, ref=None, expires=3600):
        return self.s3.generate_presigned_url("get_object", Params={"Bucket": self.bucket, "Key": self._k(key)},
                                              ExpiresIn=expires)

    def delete(self, key):
        self.s3.delete_object(Bucket=self.bucket, Key=self._k(key))


FOLDER_MIME = "application/vnd.google-apps.folder"
GDRIVE_SCOPES = ["https://www.googleapis.com/auth/drive.file"]   # only files/folders this app creates


def _q(v):
    return str(v).replace("\\", "\\\\").replace("'", "\\'")


def gdrive_credentials():
    """OAuth user token (personal Drive) or a service account (Shared Drive)."""
    if config.GDRIVE_SERVICE_ACCOUNT_JSON:
        from google.oauth2 import service_account
        return service_account.Credentials.from_service_account_file(config.GDRIVE_SERVICE_ACCOUNT_JSON,
                                                                     scopes=GDRIVE_SCOPES)
    from google.oauth2.credentials import Credentials
    from google.auth.transport.requests import Request
    tok = Path(config.GDRIVE_TOKEN)
    if not tok.exists():
        raise RuntimeError(f"Google Drive not authorised yet ({tok} missing). Run: python -m capture.cli gdrive-auth")
    creds = Credentials.from_authorized_user_file(str(tok), GDRIVE_SCOPES)
    if not creds.valid and creds.refresh_token:
        creds.refresh(Request())
        tok.write_text(creds.to_json())
    return creds


def gdrive_authorize():
    """One-time browser sign-in. Needs the OAuth client file from Google Cloud (Desktop app)."""
    from google_auth_oauthlib.flow import InstalledAppFlow
    secrets = Path(config.GDRIVE_CLIENT_SECRETS)
    if not secrets.exists():
        raise RuntimeError(f"{secrets} not found: download the OAuth client JSON (Desktop app) from Google Cloud "
                           "Console and save it there, or set CAPTURE_GDRIVE_CLIENT_SECRETS")
    creds = InstalledAppFlow.from_client_secrets_file(str(secrets), GDRIVE_SCOPES).run_local_server(port=0)
    Path(config.GDRIVE_TOKEN).parent.mkdir(parents=True, exist_ok=True)
    Path(config.GDRIVE_TOKEN).write_text(creds.to_json())
    return GoogleDriveStorage()


class GoogleDriveStorage:
    """Media in Google Drive:

        FYP Capture Media/                  (root; or CAPTURE_GDRIVE_FOLDER_ID, e.g. a Shared Drive folder)
          videos/<actor_id>/<youtube_id>.mp4
          evidence/<actor_id>/<youtube_id>/frame_0_12.0s.jpg

    Each file also carries Drive appProperties {actor_id, youtube_id, kind} and its Drive file id is stored
    in the database, so a file can always be traced to its actor and its metadata/labels row.
    """
    kind = "gdrive"

    def __init__(self, service=None):
        if service is None:
            from googleapiclient.discovery import build
            service = build("drive", "v3", credentials=gdrive_credentials(), cache_discovery=False)
        self.svc = service
        self.work = Path(config.WORK_DIR)
        self._folders = {}
        self.root_id = config.GDRIVE_FOLDER_ID or self._ensure_folder(config.GDRIVE_ROOT_NAME, "root")

    # -- folders
    def _find_child(self, name, parent, folder=False):
        q = f"name='{_q(name)}' and '{parent}' in parents and trashed=false"
        q += f" and mimeType{'=' if folder else '!='}'{FOLDER_MIME}'"
        res = self.svc.files().list(q=q, fields="files(id,name)", pageSize=1, supportsAllDrives=True,
                                    includeItemsFromAllDrives=True).execute()
        files = res.get("files", [])
        return files[0]["id"] if files else None

    def _ensure_folder(self, name, parent):
        fid = self._find_child(name, parent, folder=True)
        if not fid:
            fid = self.svc.files().create(body={"name": name, "mimeType": FOLDER_MIME, "parents": [parent]},
                                          fields="id", supportsAllDrives=True).execute()["id"]
        return fid

    def _folder_for(self, key):
        parts = key.split("/")[:-1]
        parent = self.root_id
        for i in range(len(parts)):
            path = "/".join(parts[:i + 1])
            if path not in self._folders:
                self._folders[path] = self._ensure_folder(parts[i], parent)
            parent = self._folders[path]
        return parent

    def _file_id(self, key):
        return self._find_child(key.split("/")[-1], self._folder_for(key))

    @staticmethod
    def _props(key):
        parts = key.split("/")
        props = {"kind": parts[0]}
        if len(parts) >= 3:
            props["actor_id"] = parts[1]
            props["youtube_id"] = parts[2].rsplit(".", 1)[0] if parts[0] == "videos" else parts[2]
        return props

    # -- storage interface
    def work_path(self, key):
        p = self.work / key
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def commit(self, key):
        """Upload (or replace) the file; returns the Drive file id."""
        from googleapiclient.http import MediaFileUpload
        p = self.work / key
        mime = "video/mp4" if p.suffix == ".mp4" else ("image/jpeg" if p.suffix in (".jpg", ".jpeg") else None)
        media = MediaFileUpload(str(p), mimetype=mime, resumable=p.stat().st_size > 5 * 1024 * 1024)
        existing = self._file_id(key)
        if existing:
            fid = self.svc.files().update(fileId=existing, media_body=media, fields="id",
                                          supportsAllDrives=True).execute()["id"]
        else:
            body = {"name": p.name, "parents": [self._folder_for(key)], "appProperties": self._props(key)}
            fid = self.svc.files().create(body=body, media_body=media, fields="id",
                                          supportsAllDrives=True).execute()["id"]
        cache = self.work / "cache" / key            # keep a local copy so the API can serve it without re-download
        cache.parent.mkdir(parents=True, exist_ok=True)
        try:
            p.replace(cache)
        except OSError:
            p.unlink(missing_ok=True)
        return fid

    def exists(self, key, ref=None):
        return bool(ref or self._file_id(key))

    def local_copy(self, key, ref=None):
        p = self.work / "cache" / key
        if not p.exists():
            from googleapiclient.http import MediaIoBaseDownload
            fid = ref or self._file_id(key)
            if not fid:
                raise FileNotFoundError(key)
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "wb") as fh:
                dl = MediaIoBaseDownload(fh, self.svc.files().get_media(fileId=fid, supportsAllDrives=True))
                done = False
                while not done:
                    _, done = dl.next_chunk()
        return p

    def url(self, key, ref=None):
        return None                                  # private file: the API streams it (FileResponse)

    def web_link(self, ref):
        return f"https://drive.google.com/file/d/{ref}/view" if ref else None

    def folder_link(self):
        return f"https://drive.google.com/drive/folders/{self.root_id}"

    def delete(self, key, ref=None):
        fid = ref or self._file_id(key)
        if fid:
            self.svc.files().delete(fileId=fid, supportsAllDrives=True).execute()


_STORAGE = None


def get_storage():
    global _STORAGE
    if _STORAGE is None:
        backend = config.STORAGE_BACKEND
        _STORAGE = S3Storage() if backend == "s3" else GoogleDriveStorage() if backend == "gdrive" else LocalStorage()
    return _STORAGE


def set_storage(s):
    global _STORAGE
    _STORAGE = s


def video_key(actor_id, youtube_id, ext=".mp4"):
    return f"videos/{actor_id}/{youtube_id}{ext}"


def evidence_prefix(actor_id, youtube_id):
    return f"evidence/{actor_id}/{youtube_id}"


def move_into(src_path, key):
    """Put an existing local file under `key` (used after yt-dlp writes to a temp name)."""
    st = get_storage()
    dst = st.work_path(key)
    if Path(src_path).resolve() != dst.resolve():
        shutil.move(str(src_path), dst)
    return dst
