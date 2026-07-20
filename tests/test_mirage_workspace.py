"""
tests/test_mirage_workspace.py
==============================
Verify Mirage Workspace mounting, read-only permissions, and integration access.
"""

from pathlib import Path
from pydantic import SecretStr
import pytest

from mirage import Mount, MountMode, Workspace
from mirage.resource.disk import DiskResource
from mirage.resource.gcs import GCSConfig, GCSResource
from mirage.resource.ram import RAMResource
from mirage.agents.langchain import LangchainWorkspace

from agent.workspace import get_workspace


def test_workspace_assembly_and_read_only_permissions(tmp_path: Path) -> None:
    """Verify that the Mirage workspace compiles and mounts directories as read-only."""
    # Create mock dirs for disk mounts
    pdf_dir = tmp_path / "raw_pdfs"
    pdf_dir.mkdir()
    (pdf_dir / "report.pdf").write_bytes(b"pdf data")

    gt_dir = tmp_path / "ground_truth"
    gt_dir.mkdir()
    (gt_dir / "PRU.json").write_text('{"pe": 15}')

    gcs_config = GCSConfig(
        bucket="test-bucket",
        access_key_id=SecretStr("dummy_key"),
        secret_access_key=SecretStr("dummy_secret"),
    )

    # Assemble workspace with mock local paths
    workspace = Workspace({
        "/": Mount(RAMResource(), mode=MountMode.WRITE),
        "/markdown": Mount(GCSResource(gcs_config), mode=MountMode.READ),
        "/pdfs": Mount(DiskResource(root=str(pdf_dir)), mode=MountMode.READ),
        "/ground_truth": Mount(DiskResource(root=str(gt_dir)), mode=MountMode.READ),
    })

    backend = LangchainWorkspace(workspace)
    assert backend is not None

    # Verify that listing "/" shows the mounted folders
    files = backend.ls_info("/")
    paths = {f["path"] for f in files}
    assert "/markdown" in paths
    assert "/pdfs" in paths
    assert "/ground_truth" in paths

    # Verify that writing to "/" succeeds
    write_res = backend.write("/test_scratch.txt", "hello")
    assert write_res.error is None

    # Verify that writing to read-only mounts fails with PermissionError
    with pytest.raises(PermissionError):
        backend.write("/pdfs/new_report.pdf", "pdf data")

    with pytest.raises(PermissionError):
        backend.write("/ground_truth/PRU_2.json", "{}")


@pytest.mark.integration
def test_workspace_integration_access() -> None:
    """Verify live read access to the mounted GCS bucket /markdown and local /pdfs."""
    workspace = get_workspace()
    backend = LangchainWorkspace(workspace)

    # 1. Check local mounts
    pdf_files = backend.ls_info("/pdfs")
    assert isinstance(pdf_files, list)

    # 2. Check GCS mount
    try:
        md_files = backend.ls_info("/markdown")
        assert isinstance(md_files, list)
    except Exception as e:
        pytest.fail(f"Failed to list /markdown from GCS: {e}")
