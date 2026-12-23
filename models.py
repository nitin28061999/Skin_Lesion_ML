import timm, segmentation_models_pytorch as smp

def seg_model(name, pretrained=True):
    w = "imagenet" if pretrained else None
    arch, enc = {"unet_resnet34": (smp.Unet, "resnet34"),
                 "unetpp_effb0": (smp.UnetPlusPlus, "efficientnet-b0"),
                 "deeplab_resnet50": (smp.DeepLabV3Plus, "resnet50")}[name]
    return arch(enc, encoder_weights=w, classes=1)

def cls_model(name, pretrained=True):
    return timm.create_model(name, pretrained=pretrained, num_classes=7)
