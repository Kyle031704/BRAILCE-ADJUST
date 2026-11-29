

def test_config_local_json_overrides_and_is_optional(tmp_path):
    import json
    from brailce.config.loader import ConfigLoader

    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps({"power": {"shutdown_gpio": None, "shutdown_hold_seconds": 2.0}}), encoding="utf-8")
    assert ConfigLoader.load(str(cfg)).get("power", "shutdown_gpio") is None
    (tmp_path / "config.local.json").write_text(json.dumps({"power": {"shutdown_gpio": 17}}), encoding="utf-8")
    loaded = ConfigLoader.load(str(cfg))
    assert loaded.get("power", "shutdown_gpio") == 17
    assert loaded.get("power", "shutdown_hold_seconds") == 2.0
