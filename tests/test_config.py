from __future__ import annotations

from extraction_toolkit.config import load_config, save_config, update_config


def test_config_is_created_with_defaults(home):
    config = load_config(home)
    assert config.home == home.resolve()
    assert config.cache_dir == home.resolve() / "models"
    assert (home / "config.json").is_file()


def test_config_update_roundtrip(home):
    config = update_config(home, current="demo", current_variant="fp16")
    assert config.current == "demo"
    assert config.current_variant == "fp16"
    reloaded = load_config(home)
    assert reloaded.current == "demo"
    assert reloaded.current_variant == "fp16"


def test_save_config_is_atomic(home):
    config = load_config(home)
    config.current = "demo"
    save_config(config)
    assert load_config(home).current == "demo"
