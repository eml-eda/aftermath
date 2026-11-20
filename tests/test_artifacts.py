import json

import torch

from aftermath_kv.artifacts import load_rank_config, sha256_file, write_artifact_manifest


def test_new_artifact_rank_config_round_trip(tmp_path):
    ranks = [[16, 8], [8, 8]]
    write_artifact_manifest(
        tmp_path,
        artifact_type="compressed_model",
        method_id="stief",
        model_id="local/model",
        model_revision="abc",
        rank_config=ranks,
    )

    assert load_rank_config(tmp_path) == ranks
    payload = json.loads((tmp_path / "artifact.json").read_text())
    assert payload["schema_version"] == 1


def test_legacy_rank_configs_remain_readable(tmp_path):
    ranks = [[16, 8], [8, 8]]
    torch.save(ranks, tmp_path / "low_rank_config.pt")

    assert load_rank_config(tmp_path) == ranks


def test_sha256_is_stable(tmp_path):
    path = tmp_path / "data.bin"
    path.write_bytes(b"stief")

    assert sha256_file(path) == "ba354685ca962d1a4cc7d7d6034789e0ba2d19f6bac23b5916680390948859be"

