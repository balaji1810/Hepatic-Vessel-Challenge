from .unet3d import UNet3D


def create_unet3d(config):
    model = UNet3D(
        in_channels=config['model']['in_channels'],
        out_channels=config['model']['out_channels'],
        features=config['model'].get('features', [32, 64, 128, 256, 512]),
        dropout=config['model'].get('dropout', 0.0),
        use_residual=config['model'].get('use_residual', False)
    )
    return model


__all__ = ['UNet3D', 'create_unet3d']
