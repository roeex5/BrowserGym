def test_molmoweb_act_importable():
    """Smoke: module imports without error and function exists."""
    from molmoweb_actions import molmoweb_act
    assert callable(molmoweb_act)


def test_molmoweb_act_signature():
    """Function takes a single str positional arg."""
    import inspect
    from molmoweb_actions import molmoweb_act
    sig = inspect.signature(molmoweb_act)
    params = list(sig.parameters.keys())
    assert params == ["action_json_str"]
