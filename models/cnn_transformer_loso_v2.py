"""CNN-Transformer with conservative LOSO-style augmentation."""

from models.cnn_transformer import CNNTransformerClassifier as BaseCNNTransformer


class CNNTransformerClassifier(BaseCNNTransformer):
    """Same model architecture, lighter augmentation preset."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.augment.p_noise = 0.3
        self.augment.noise_rms_frac = 0.02
        self.augment.p_gain = 0.3
        self.augment.gain_log_std = 0.05
        self.augment.p_shift = 0.3
        self.augment.max_shift = 40
        self.augment.p_ch_drop = 0.1
        self.augment.ch_drop_rate = 0.1
        self.augment.p_tmask = 0.1
        self.augment.tmask = 25
        self.augment.p_twarp = 0.0
