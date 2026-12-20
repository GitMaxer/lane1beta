__version__ = "2.0-implementation.22"
__all__ = ["Config", "FrontierModel", "Token"]


def __getattr__(name):
    if name == "Config":
        from .config import Config
        return Config
    if name == "FrontierModel":
        from .model import FrontierModel
        return FrontierModel
    if name == "Token":
        from .state import Token
        return Token
    raise AttributeError(name)
