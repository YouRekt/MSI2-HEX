def test_packages_import():
    import hexmcts.analysis
    import hexmcts.experiments
    assert hexmcts.experiments is not None
    assert hexmcts.analysis is not None
