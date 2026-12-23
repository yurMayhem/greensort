import torch
from torchvision.models import mobilenet_v3_large, MobileNet_V3_Large_Weights as W
_w = W.DEFAULT
_net = None
def embed(images):
    global _net
    if _net is None:
        _net = mobilenet_v3_large(weights=_w); _net.classifier = torch.nn.Identity(); _net.eval()
    with torch.no_grad():
        return _net(torch.stack([_w.transforms()(i.convert("RGB")) for i in images]))
