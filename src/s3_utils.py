"""Amazon S3 helper utilities using EC2 IAM Instance Profile credentials."""

import logging
from pathlib import Path
from typing import List, Optional

from src.config import AWS_REGION, S3_BUCKET

logger = logging.getLogger(__name__)


def get_s3_client(region: str = AWS_REGION):
    """Create a boto3 S3 client using default credential chain (EC2 IAM Role)."""
    import boto3

    return boto3.client("s3", region_name=region)


def upload_file(
    local_path: Path,
    s3_key: str,
    bucket: str = S3_BUCKET,
    region: str = AWS_REGION,
) -> str:
    """Upload a single local file to Amazon S3 and return its s3:// URI."""
    local_path = Path(local_path)
    if not local_path.exists():
        raise FileNotFoundError(f"Local file not found: {local_path}")

    client = get_s3_client(region=region)
    logger.info("Uploading %s -> s3://%s/%s", local_path, bucket, s3_key)
    client.upload_file(str(local_path), bucket, s3_key)
    return f"s3://{bucket}/{s3_key}"


def download_file(
    s3_key: str,
    local_path: Path,
    bucket: str = S3_BUCKET,
    region: str = AWS_REGION,
) -> Path:
    """Download a single object from Amazon S3 to a local path."""
    local_path = Path(local_path)
    local_path.parent.mkdir(parents=True, exist_ok=True)
    client = get_s3_client(region=region)
    logger.info("Downloading s3://%s/%s -> %s", bucket, s3_key, local_path)
    client.download_file(bucket, s3_key, str(local_path))
    return local_path


def upload_directory(
    local_dir: Path,
    s3_prefix: str,
    bucket: str = S3_BUCKET,
    region: str = AWS_REGION,
) -> List[str]:
    """Recursively upload all files in a local directory to an S3 prefix."""
    local_dir = Path(local_dir)
    uploaded: List[str] = []
    for path in sorted(local_dir.rglob("*")):
        if path.is_file():
            rel = path.relative_to(local_dir).as_posix()
            key = f"{s3_prefix.rstrip('/')}/{rel}"
            uploaded.append(upload_file(path, key, bucket=bucket, region=region))
    return uploaded


def s3_object_exists(
    s3_key: str,
    bucket: str = S3_BUCKET,
    region: str = AWS_REGION,
) -> bool:
    """Check whether an S3 object exists."""
    from botocore.exceptions import BotoCoreError, ClientError

    client = get_s3_client(region=region)
    try:
        client.head_object(Bucket=bucket, Key=s3_key)
        return True
    except (ClientError, BotoCoreError):
        return False


def ensure_local_from_s3(
    s3_key: str,
    local_path: Path,
    bucket: str = S3_BUCKET,
    region: str = AWS_REGION,
    use_s3: bool = True,
) -> Optional[Path]:
    """Return local_path if present, otherwise download from S3 when enabled."""
    local_path = Path(local_path)
    if local_path.exists():
        return local_path
    if use_s3 and s3_object_exists(s3_key, bucket=bucket, region=region):
        return download_file(s3_key, local_path, bucket=bucket, region=region)
    return None
