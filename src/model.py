from torchvision.models import mobilenet_v3_small
from torchvision.models import MobileNet_V3_Small_Weights
from torch import nn

CLASSES = ["metal", "paper", "plastic"]


def build_model(pretrained: bool = False):
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)
    model.classifier[3] = nn.Linear(model.classifier[3].in_features, len(CLASSES))
    if pretrained:
        for parameter in model.features.parameters():
            parameter.requires_grad = False
        # Fine-tune the final feature block as well as the new classifier.
        for parameter in model.features[-1].parameters():
            parameter.requires_grad = True
    return model
