"""Object storage for recordings, playback video and stage outputs.

Keys are "<tenant>/<lesson>/<name>", so deleting a lesson deletes one prefix.
"""

import hashlib
import os
import shutil
import uuid
from urllib.parse import urlsplit

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from fastapi.responses import FileResponse, RedirectResponse

LINK_SECONDS = 600
PART_SECONDS = 3600


class Rejected(Exception):
    """The uploaded parts do not form the object the client described."""


class Local:
    """Files under one folder. For tests and a single workstation."""

    origin = ""

    def __init__(self, root):
        self.root = root

    def path(self, key):
        return self.root / key

    def put(self, key, file):
        target = self.path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        partial = target.with_name(target.name + ".part")
        with open(partial, "wb") as out:
            shutil.copyfileobj(file, out, 1024 * 1024)
        partial.replace(target)

    def get(self, key, path):
        shutil.copyfile(self.path(key), path)

    def read(self, key, size=-1):
        with open(self.path(key), "rb") as f:
            return f.read(size)

    def size(self, key):
        try:
            return self.path(key).stat().st_size
        except FileNotFoundError:
            return None

    def delete(self, key):
        self.path(key).unlink(missing_ok=True)

    def delete_prefix(self, prefix):
        shutil.rmtree(self.path(prefix), ignore_errors=True)

    def parts(self, upload):
        return self.root / ".multipart" / upload

    def start(self, key, size, part_size, mime):
        upload = uuid.uuid4().hex
        folder = self.parts(upload)
        folder.mkdir(parents=True)
        (folder / "key").write_text(key, encoding="utf8")
        count = -(-size // part_size)
        return upload, [(n, (folder / str(n)).as_uri()) for n in range(1, count + 1)]

    def finish(self, key, upload, parts):
        folder = self.parts(upload)
        if not folder.is_dir():
            if self.size(key) is None:
                raise Rejected()
            return
        if (folder / "key").read_text(encoding="utf8") != key:
            raise Rejected()
        files = [folder / str(n) for n, _ in parts]
        for f, (_, etag) in zip(files, parts, strict=True):
            if not f.is_file():
                raise Rejected()
            if hashlib.md5(f.read_bytes()).hexdigest() != etag.strip('"'):
                raise Rejected()
        target = self.path(key)
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "wb") as out:
            for f in files:
                with open(f, "rb") as part:
                    shutil.copyfileobj(part, out, 1024 * 1024)
        shutil.rmtree(folder)

    def abort(self, key, upload):
        shutil.rmtree(self.parts(upload), ignore_errors=True)

    def serve(self, key, mime):
        return FileResponse(self.path(key), media_type=mime)


class S3:
    """An S3-compatible bucket: AWS S3 in production, MinIO in development."""

    def __init__(self, bucket, endpoint, region):
        self.bucket = bucket
        # Presigned part URLs must not demand checksum headers a browser PUT cannot send.
        self.client = boto3.client(
            "s3",
            endpoint_url=endpoint or None,
            region_name=region,
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"} if endpoint else None,
                retries={"max_attempts": 5, "mode": "standard"},
                connect_timeout=5,
                read_timeout=60,
                request_checksum_calculation="when_required",
            ),
        )
        url = urlsplit(self.link("get_object", {"Key": "origin"}, 60))
        self.origin = url.scheme + "://" + url.netloc

    def link(self, method, params, seconds):
        return self.client.generate_presigned_url(
            method, Params={"Bucket": self.bucket, **params}, ExpiresIn=seconds
        )

    def put(self, key, file):
        self.client.upload_fileobj(file, self.bucket, key)

    def get(self, key, path):
        self.client.download_file(self.bucket, key, str(path))

    def read(self, key, size=-1):
        extra = {"Range": f"bytes=0-{size - 1}"} if size > 0 else {}
        return self.client.get_object(Bucket=self.bucket, Key=key, **extra)[
            "Body"
        ].read()

    def size(self, key):
        try:
            return self.client.head_object(Bucket=self.bucket, Key=key)["ContentLength"]
        except ClientError as e:
            if e.response["Error"]["Code"] in ("404", "NoSuchKey"):
                return None
            raise

    def delete(self, key):
        self.client.delete_object(Bucket=self.bucket, Key=key)

    def delete_prefix(self, prefix):
        pages = self.client.get_paginator("list_objects_v2").paginate(
            Bucket=self.bucket, Prefix=prefix
        )
        for page in pages:
            keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
            if keys:
                self.client.delete_objects(
                    Bucket=self.bucket, Delete={"Objects": keys, "Quiet": True}
                )

    def start(self, key, size, part_size, mime):
        upload = self.client.create_multipart_upload(
            Bucket=self.bucket, Key=key, ContentType=mime
        )["UploadId"]
        count = -(-size // part_size)
        # Signing each part's length makes the bucket refuse a PUT of any other size.
        return upload, [
            (
                n,
                self.link(
                    "upload_part",
                    {
                        "Key": key,
                        "UploadId": upload,
                        "PartNumber": n,
                        "ContentLength": min(part_size, size - (n - 1) * part_size),
                    },
                    PART_SECONDS,
                ),
            )
            for n in range(1, count + 1)
        ]

    def finish(self, key, upload, parts):
        try:
            self.client.complete_multipart_upload(
                Bucket=self.bucket,
                Key=key,
                UploadId=upload,
                MultipartUpload={
                    "Parts": [{"PartNumber": n, "ETag": etag} for n, etag in parts]
                },
            )
        except ClientError as e:
            code = e.response["Error"]["Code"]
            # A repeated complete after the first one succeeded finds no upload.
            if code == "NoSuchUpload" and self.size(key) is not None:
                return
            if code in (
                "NoSuchUpload",
                "InvalidPart",
                "InvalidPartOrder",
                "EntityTooSmall",
            ):
                raise Rejected() from None
            raise

    def abort(self, key, upload):
        try:
            self.client.abort_multipart_upload(
                Bucket=self.bucket, Key=key, UploadId=upload
            )
        except ClientError as e:
            if e.response["Error"]["Code"] != "NoSuchUpload":
                raise

    def serve(self, key, mime):
        return RedirectResponse(
            self.link(
                "get_object",
                {"Key": key, "ResponseContentType": mime},
                LINK_SECONDS,
            ),
            302,
        )


def backend(home):
    kind = os.environ.get("CADENCE_STORAGE", "local")
    if kind == "s3":
        return S3(
            os.environ["CADENCE_S3_BUCKET"],
            os.environ.get("CADENCE_S3_ENDPOINT"),
            os.environ.get("CADENCE_S3_REGION", "us-east-1"),
        )
    if kind != "local":
        raise ValueError("CADENCE_STORAGE must be local or s3.")
    return Local(home / "objects")
