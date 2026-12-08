from opencloak.app.paths import MOVIES, save_folders


def test_a_clone_saves_into_the_repo(tmp_path):
    (tmp_path / "pyproject.toml").write_text("")
    rec, debug = save_folders(tmp_path / "opencloak", frozen=False)
    assert rec == tmp_path / "recordings" and debug == tmp_path / "output"


def test_an_installed_copy_saves_to_movies(tmp_path):
    # e.g. uv tool install: the package sits in site-packages, no pyproject next to it
    assert save_folders(tmp_path / "opencloak", frozen=False) == (MOVIES, MOVIES)


def test_the_app_saves_to_movies(tmp_path):
    (tmp_path / "pyproject.toml").write_text("")
    assert save_folders(tmp_path / "opencloak", frozen=True) == (MOVIES, MOVIES)
