_global_config = {
    "subsampling_seed": 0,
    "enable_subsampling": "default",
}


def get_config():
    """Retrieve current values for configuration set by :func:`set_config`.

    Returns
    -------
    config : dict
        Keys are parameter names that can be passed to :func:`set_config`.
    """
    return _global_config.copy()


def set_config(subsampling_seed=None, enable_subsampling=None):
    """Set global configuration.

    Parameters
    ----------
    subsampling_seed : int, default=None
        Set the random seed of subsampling, when ``how="random"`` is used.

    enable_subsampling : {'default', 'disable', 'force'}, default=None
        Control the activation of subsampling.
    """
    if subsampling_seed is not None:
        _global_config["subsampling_seed"] = subsampling_seed
    if enable_subsampling is not None:
        if enable_subsampling not in ("default", "disable", "force"):
            raise ValueError(
                "'enable_subsampling' options are 'default', 'disable', 'force', "
                f"got {enable_subsampling!r}."
            )
        _global_config["enable_subsampling"] = enable_subsampling
