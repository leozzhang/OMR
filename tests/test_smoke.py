import ohmr


def test_package_version_exists():
    assert hasattr(ohmr, "__version__")
    assert isinstance(ohmr.__version__, str)
    assert len(ohmr.__version__) > 0
