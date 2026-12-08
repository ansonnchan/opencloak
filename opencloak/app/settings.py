import difflib
import tomllib
from dataclasses import fields, replace
from pathlib import Path

from opencloak.core.config import ClapConfig, Config

# first one that exists wins; the home one is for the .app, which doesn't start in the repo
SEARCH = [Path("config.local.toml"), Path.home() / ".config" / "opencloak" / "config.toml"]


class ConfigError(Exception):
    pass


def find_config(explicit: Path | None) -> Path | None:
    if explicit is not None:
        if not explicit.exists():
            raise ConfigError(f"config file not found: {explicit}")
        return explicit
    return next((p for p in SEARCH if p.exists()), None)


def load_config(path: Path | None) -> tuple[Config, ClapConfig]:
    """Defaults, overridden by the [engine] and [clap] tables of a TOML file."""
    cfg, clap = Config(), ClapConfig()
    if path is None:
        return cfg, clap
    try:
        data = tomllib.loads(path.read_text())
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path}: {e}") from e
    unknown = set(data) - {"engine", "clap"}
    if unknown:
        raise ConfigError(f"{path}: unknown table [{sorted(unknown)[0]}]; use [engine] or [clap]")
    cfg = _override(cfg, data.get("engine", {}), f"{path} [engine]")
    clap = _override(clap, data.get("clap", {}), f"{path} [clap]")
    return cfg, clap


def _override(obj, values: dict, where: str):
    types = {f.name: f.type for f in fields(obj)}
    for key, value in values.items():
        if key not in types:
            close = difflib.get_close_matches(key, types, n=1)
            hint = f" (did you mean {close[0]}?)" if close else ""
            raise ConfigError(f"{where}: unknown setting {key}{hint}")
        want = types[key]
        if want is bool or isinstance(value, bool):
            # bool is an int in Python; keep true/false and numbers apart
            ok = want is bool and isinstance(value, bool)
        else:
            # 1 is fine for a float; TOML authors shouldn't have to write 1.0
            ok = isinstance(value, want) or (want is float and isinstance(value, int))
        if not ok:
            raise ConfigError(f"{where}: {key} should be {want.__name__}, got {value!r}")
    return replace(obj, **{k: (float(v) if types[k] is float else v) for k, v in values.items()})
