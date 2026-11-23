from aftermath_kv.cli import build_parser, main


def test_campaign_parser_accepts_explicit_code_change_resume():
    args = build_parser().parse_args([
        "campaign", "run", "--config", "campaign.toml",
        "--resume-after-code-change",
    ])

    assert args.resume_after_code_change is True


def test_methods_command(capsys):
    main(["methods"])
    output = capsys.readouterr().out

    assert "baseline" in output
    assert "EigenAttention" in output
    assert "LearnedQR" in output


def test_dry_run_does_not_create_artifacts(tmp_path, capsys):
    config = tmp_path / "dry.toml"
    output_root = tmp_path / "artifacts"
    config.write_text(
        f"""
[experiment]
name = "dry"
output_root = "{output_root}"

[model]
id = "local/model"
family = "llama"
offline = true

[pipeline]
methods = ["baseline", "learned_qr"]
stages = ["evaluate"]
"""
    )

    main(["run", "--config", str(config), "--dry-run"])

    assert not output_root.exists()
    output = capsys.readouterr().out
    assert '"baseline"' in output
    assert '"evaluate"' in output
    assert '"project"' not in output

