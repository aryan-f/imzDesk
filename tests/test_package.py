import imzdesk


def test_public_api():
    assert imzdesk.__version__
    for name in imzdesk.__all__:
        assert hasattr(imzdesk, name)
    assert "Workspace" not in imzdesk.__all__
