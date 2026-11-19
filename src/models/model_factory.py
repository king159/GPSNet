def get_model_by_name(config):
    if config.model.name == "point_transformer":
        from src.models.point_transformer import PointTransformer

        model = PointTransformer(config.model)
    elif config.model.name == "pointfish":
        from src.models.pointfish import PointFISH

        model = PointFISH(config.model)
    elif config.model.name == "gpsnet":
        from src.models.gpsnet import GPSNet

        model = GPSNet(config.model)
    elif config.model.name in {"vanilla_transformer", "encoder_decoder_transformer"}:
        from src.models.vanilla_transformer import EncoderDecoderTransformer

        model = EncoderDecoderTransformer(config.model)
    elif config.model.name == "vanilla_encoder_avgpool":
        from src.models.vanilla_transformer import VanillaEncoderAvgPool

        model = VanillaEncoderAvgPool(config.model)
    elif config.model.name == "vanilla_gene_query":
        from src.models.vanilla_transformer import VanillaGeneQueryCrossAttn

        model = VanillaGeneQueryCrossAttn(config.model)
    elif config.model.name == "set_transformer":
        from src.models.set_transformer import SetTransformer

        model = SetTransformer(config.model)
    elif config.model.name == "gpsnet_sparse_ablation":
        from src.models.gpsnet_sparse_ablation import GPSNetSparseAblation

        model = GPSNetSparseAblation(config.model)
    else:
        raise ValueError(f"Unknown model name: {config.model.name}")

    return model
