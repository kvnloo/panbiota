"""`pb.traj` must not report an earlier pseudotime as new on a read-only backed AnnData."""
import hashlib
from types import SimpleNamespace as NS
from unittest import mock

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import panbiota as pb
from panbiota import schema

READ_ONLY = r"pb\.traj\(\) cannot write trajectory results to a read-only backed AnnData"


def _adata(n=8):
    adata = ad.AnnData(np.ones((n, 3), dtype=np.float32), obs=pd.DataFrame(index=[f"c{i}" for i in range(n)]))
    adata.obsm["X_panbiota"] = np.arange(2 * n, dtype=np.float32).reshape(n, 2)
    return adata


@pytest.fixture
def rheon():
    """Fake Rheon that, like 0.15.0, writes nothing to an AnnData opened with backed='r'."""
    calls = []

    def fit_anndata(target, *, root, **_):
        calls.append(root)
        if not (target.isbacked and target.file._filemode == "r"):
            t = np.linspace(0, 1, target.n_obs)
            target.obs["rheon_pseudotime"] = t if root == "c0" else t[::-1]
        return target, None

    backend = NS(fit_anndata=fit_anndata)
    with mock.patch("panbiota.sc.load_backend", return_value=(backend, pb.TOOLS_BY_KEY["traj"], "0")):
        yield calls


def _saved(tmp_path, *, fitted):
    adata = _adata()
    if fitted:
        pb.traj(adata, root="c0")
    path = tmp_path / "a.h5ad"
    schema.write_h5ad(adata, path)
    return path


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.mark.parametrize("fitted", [True, False])
def test_read_only_backed_raises_before_the_fit(tmp_path, rheon, fitted):
    path = _saved(tmp_path, fitted=fitted)
    digest = _sha256(path)
    rheon.clear()

    backed = ad.read_h5ad(path, backed="r")
    obs, uns = backed.obs.copy(), repr(backed.uns)
    with pytest.raises(ValueError, match=READ_ONLY):
        pb.traj(backed, root="c7")

    assert rheon == []
    pd.testing.assert_frame_equal(backed.obs, obs)
    assert repr(backed.uns) == uns
    backed.file.close()
    assert _sha256(path) == digest


def test_backed_object_without_a_file_attribute_raises(rheon):
    with pytest.raises(ValueError, match=READ_ONLY):
        pb.traj(NS(isbacked=True))
    assert rheon == []


@pytest.mark.parametrize("reopen", ["r+", "to_memory"])
def test_suggested_alternatives_update_the_pseudotime(tmp_path, rheon, reopen):
    path = _saved(tmp_path, fitted=True)
    adata = ad.read_h5ad(path, backed="r+" if reopen == "r+" else "r")
    if reopen == "r+":
        assert adata.file._filemode == "r+"
    else:
        adata = adata.to_memory()

    pb.traj(adata, root="c7")

    np.testing.assert_array_equal(adata.obs[schema.PSEUDOTIME_KEY], np.linspace(0, 1, 8)[::-1])
    assert len(schema.get_history(adata)) == 2


def test_live_rerun_on_read_only_backed_raises(tmp_path):
    pytest.importorskip("rheon")
    rng = np.random.default_rng(0)
    t = np.sort(rng.random(400))
    latent = np.column_stack([20 * t, 3 * np.sin(3 * t), 3 * np.cos(3 * t)]) + rng.normal(0, 0.15, (400, 3))
    adata = _adata(400)
    adata.obsm["X_panbiota"] = latent
    pb.traj(adata, root="c0", device="cpu")
    first = adata.obs[schema.PSEUDOTIME_KEY].to_numpy(dtype=float)
    assert np.corrcoef(t, first)[0, 1] > 0.9
    path = tmp_path / "a.h5ad"
    schema.write_h5ad(adata, path)

    backed = ad.read_h5ad(path, backed="r")
    with pytest.raises(ValueError, match=READ_ONLY):
        pb.traj(backed, root="c399", device="cpu")

    rerun = pb.traj(backed.to_memory(), root="c399", device="cpu")
    backed.file.close()
    assert np.corrcoef(t, rerun.obs[schema.PSEUDOTIME_KEY].to_numpy(dtype=float))[0, 1] < -0.9
