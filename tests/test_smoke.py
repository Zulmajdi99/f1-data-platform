"""First test: can Python find and import our package?"""
import f1platform


def test_package_has_a_version():
    assert f1platform.__version__ == "0.1.0"