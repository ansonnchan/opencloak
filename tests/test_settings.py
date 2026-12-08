import pytest

from opencloak.app.settings import ConfigError, find_config, load_config


def write(tmp_path, text):
    p = tmp_path / "config.toml"
    p.write_text(text)
    return p


def test_overrides_only_what_is_set(tmp_path):
    cfg, clap = load_config(
        write(tmp_path, "[engine]\nmask_grow_px = 14\n[clap]\nmeet_max = 0.2\n")
    )
    assert cfg.mask_grow_px == 14 and clap.meet_max == 0.2
    assert cfg.transition_s == 0.3


def test_an_int_is_fine_for_a_float(tmp_path):
    cfg, _ = load_config(write(tmp_path, "[engine]\ntransition_s = 1\n"))
    assert cfg.transition_s == 1.0 and isinstance(cfg.transition_s, float)


def test_a_typo_names_the_closest_setting(tmp_path):
    with pytest.raises(ConfigError, match="did you mean mask_grow_px"):
        load_config(write(tmp_path, "[engine]\nmask_grow = 14\n"))


def test_wrong_type_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="shimmer should be bool"):
        load_config(write(tmp_path, '[engine]\nshimmer = "yes"\n'))
    with pytest.raises(ConfigError, match="should be int"):
        load_config(write(tmp_path, "[engine]\nmask_grow_px = true\n"))


def test_unknown_table_is_refused(tmp_path):
    with pytest.raises(ConfigError, match="unknown table"):
        load_config(write(tmp_path, "[enigne]\n"))


def test_no_file_gives_defaults():
    cfg, clap = load_config(None)
    assert cfg.mask_grow_px == 10 and clap.meet_max == 0.15


def test_an_explicit_path_must_exist(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        find_config(tmp_path / "nope.toml")


def test_the_example_file_loads():
    from pathlib import Path

    load_config(Path(__file__).parent.parent / "config.example.toml")
