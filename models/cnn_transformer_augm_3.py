"""CNN-Transformer with stronger EMG augmentation."""

from models.cnn_transformer import CNNTransformerClassifier as BaseCNNTransformer


class CNNTransformerClassifier(BaseCNNTransformer):
    """Same model architecture, stronger augmentation preset."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.augment.p_noise = 0.7
        self.augment.noise_rms_frac = 0.05
        self.augment.p_gain = 0.7
        self.augment.gain_log_std = 0.12
        self.augment.p_shift = 0.7
        self.augment.max_shift = 120
        self.augment.p_ch_drop = 0.3
        self.augment.ch_drop_rate = 0.2
        self.augment.p_tmask = 0.3
        self.augment.tmask = 70
        self.augment.p_twarp = 0.2
        self.augment.twarp_strength = 0.2
