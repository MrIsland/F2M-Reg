from utils.model_utils import build_model

class BaseEngine:

    def __init__(self, cfg):
        self.cfg = cfg
        self.device = self.cfg['matching']['device']
        self.model = build_model(cfg).to(self.device)
