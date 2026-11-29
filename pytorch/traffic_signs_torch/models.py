import torch
from torch import nn
from torchvision import models
from torchvision.models.googlenet import BasicConv2d, Inception, InceptionAux


RESNETS = {
    (18, 64): (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    (50, 64): (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V1),
    (101, 64): (models.resnet101, models.ResNet101_Weights.IMAGENET1K_V1),
    (50, 128): (models.wide_resnet50_2, None),
}


def adaptive_avg_pool4(features):
    """Pool using the same floor/ceil bin boundaries as adaptive_avg_pool2d."""
    for dimension in (-2, -1):
        length = features.size(dimension)
        bins = []
        for index in range(4):
            start = index * length // 4
            end = ((index + 1) * length + 3) // 4
            bins.append(features.narrow(dimension, start, end - start).mean(dim=dimension))
        features = torch.stack(bins, dim=dimension)
    return features


class MPSCompatibleInceptionAux(InceptionAux):
    def forward(self, features):
        if features.device.type != "mps" or all(length % 4 == 0 for length in features.shape[-2:]):
            return super().forward(features)
        features = self.conv(adaptive_avg_pool4(features)).flatten(1)
        features = self.fc1(features).relu_()
        return self.fc2(self.dropout(features))


def model_factory(config):
    if config.model == "resnet":
        try:
            return RESNETS[config.depth, config.width]
        except KeyError as error:
            raise ValueError(f"Unsupported ResNet depth/width: {config.depth}/{config.width}") from error
    if config.model == "googlenet":
        return models.googlenet, models.GoogLeNet_Weights.IMAGENET1K_V1
    raise ValueError(f"Unknown model: {config.model}")


def pretrained_weights(config):
    _, weights = model_factory(config)
    if config.pretrained and weights is None:
        raise ValueError("The width-128 experiment must train from scratch")
    return weights if config.pretrained else None


def build_model(config, category_count, load_pretrained=True):
    factory, _ = model_factory(config)
    weights = pretrained_weights(config)
    weights = weights if load_pretrained else None
    if config.model == "googlenet":
        use_aux = config.aux_weight != 0
        model = factory(weights=weights, aux_logits=use_aux or weights is not None,
                        transform_input=config.pretrained, init_weights=False,
                        blocks=[BasicConv2d, Inception, MPSCompatibleInceptionAux])
        if use_aux:
            for aux in (model.aux1, model.aux2):
                aux.fc2 = nn.Linear(aux.fc2.in_features, category_count)
        else:
            model.aux_logits = False
            model.aux1 = model.aux2 = None
        if config.head_dropout is not None:
            model.dropout.p = config.head_dropout
    else:
        model = factory(weights=weights)

    classifier = nn.Linear(model.fc.in_features, category_count)
    if config.model == "resnet" and config.head_dropout is not None:
        classifier = nn.Sequential(nn.Dropout(config.head_dropout), classifier)
    model.fc = classifier
    if config.pool == "max":
        model.avgpool = nn.AdaptiveMaxPool2d(1)
    elif config.pool != "avg":
        raise ValueError(f"Unknown pooling: {config.pool}")
    return model


def classifier_modules(config, model):
    if config.model == "googlenet" and model.aux_logits:
        return model.fc, model.aux1, model.aux2
    return (model.fc,)


def set_train_mode(config, model):
    model.train()
    if config.freeze_backbone:
        head_layers = {layer for head in classifier_modules(config, model) for layer in head.modules()}
        for layer in model.modules():
            if isinstance(layer, nn.BatchNorm2d) and layer not in head_layers:
                layer.eval()
