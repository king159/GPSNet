from .transformer import GSPNet


def get_model(config):
    if config.name == "transformer":
        return GSPNet(config)
    else:
        raise NotImplementedError(f"Model {config.name} not implemented.")
