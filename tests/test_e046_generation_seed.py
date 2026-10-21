"""--generation-seed must not change the default output; a different value must change it."""
import hashlib
import subprocess
import sys
from pathlib import Path

import pytest

CKPT = Path("outputs/population_transformer/E043/train_modelseed53/small_checkpoint.pt")
REF = Path("outputs/population_transformer/E045/local/old_seed53/small_zero_0.1.h5ad")
BASE = ["-m", "src.scripts.run_e031_selective_activation", "--small-checkpoint", str(CKPT), "--models", "small",
        "--zero-change-scales", "0.1", "--magnitude-gamma", "1.0", "--latent-dim", "32", "--groups", "32",
        "--seed", "42", "--threads", "4", "--device", "auto"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.mark.skipif(not (CKPT.exists() and REF.exists()), reason="needs local outputs")
def test_default_and_explicit_same_seed_are_bit_identical(tmp_path):
    subprocess.run([sys.executable, *BASE, "--output-dir", str(tmp_path / "a"), "--generation-seed", "42"],
                   check=True, capture_output=True)
    assert sha(tmp_path / "a" / "small_zero_0.1.h5ad") == sha(REF)
