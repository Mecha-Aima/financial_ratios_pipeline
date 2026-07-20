"""
agent/workspace.py
==================
Mirage Workspace/LangchainWorkspace assembly.
Constructs the standard read-only Mirage Workspace for the deep agent.
"""

from mirage import Mount, MountMode, Workspace
from mirage.resource.disk import DiskResource
from mirage.resource.gcs import GCSResource, GCSConfig
from mirage.resource.ram import RAMResource
from pydantic import SecretStr

from config import settings


def get_workspace() -> Workspace:
    """
    Construct the standard read-only Mirage Workspace with mounts for
    GCS (/markdown), local PDFs (/pdfs), and local ground truth (/ground_truth).

    Returns
    -------
    Workspace
        The assembled Mirage workspace.
    """
    gcs_config = GCSConfig(
        bucket=settings.gcs_bucket_name,
        access_key_id=SecretStr(settings.gcs_access_key_id),
        secret_access_key=SecretStr(settings.gcs_secret_access_key),
    )

    return Workspace({
        "/": Mount(RAMResource(), mode=MountMode.WRITE),
        "/markdown": Mount(GCSResource(gcs_config), mode=MountMode.READ),
        "/pdfs": Mount(DiskResource(root="data/raw_pdfs"), mode=MountMode.READ),
        "/ground_truth": Mount(DiskResource(root="data/ground_truth"), mode=MountMode.READ),
    })
