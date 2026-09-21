import torch
import torch.nn as nn
from torchvision.models import resnet50
from lib.resnet_custom import resnet50_baseline


def load_dinov2():
    """Load DINOv2 ViT-L/14 model"""
    dinov2_vits14 = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14')
    dinov2_vits14.eval()
    dinov2_vits14 = dinov2_vits14.cuda()
    return dinov2_vits14


def load_resnet50():
    """Load standard ResNet50 model"""
    resnet = resnet50(pretrained=True)
    resnet.fc = nn.Identity()
    resnet.eval()
    resnet = resnet.cuda()
    return resnet


def load_resnet50_cus():
    """Load custom ResNet50 baseline model"""
    device = torch.device("cuda")
    resnet = resnet50_baseline(pretrained=True).to(device)
    return resnet

def load_backbone(model="resnet50_cus", ckpt_path=None):
    """
    Load backbone model for feature extraction

    Args:
        model: Name of the backbone model
        ckpt_path: Optional path to custom checkpoint (for models that support it)

    Returns:
        Loaded model in eval mode
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model.lower() == 'resnet50':
        from .resnet_custom import resnet50_baseline
        model = resnet50_baseline(pretrained=True).to(device)

    elif model.lower() == 'gpfm':
        from .dinov2 import build_model
        default_ckpt = '/jhcnas3/Pathology/code/PrePath/models/ckpts/GPFM.pth'
        ckpt = ckpt_path if ckpt_path else default_ckpt
        model, _ = build_model(device, 1, model, ckpt)

    elif model.lower() == 'ccs':
        from .dinov2 import build_model
        default_ckpt = '/jhcnas6/Private/temp/X_Ckpts/ccs_ckpts/CCS_vitl_14.pth'
        ckpt = ckpt_path if ckpt_path else default_ckpt
        model, _ = build_model(device, 1, model, ckpt)

    elif model.lower() == 'cytofm':
        from .dinov2 import build_model
        # CytoFM uses similar settings to CCS but requires checkpoint path
        default_ckpt = '/jhcnas2/home/jh/CARE/SSL/superpod/vitl-16-cytofm.pth'
        ckpt = ckpt_path if ckpt_path else default_ckpt
        model, _ = build_model(device, 1, model, ckpt_path)

    elif model.lower() == 'crown':
        from .crown import get_crown_model
        model = get_crown_model(device, ckpt_path=ckpt_path)

    elif model == "dinov2":
        model = load_dinov2()

    elif model.lower() == 'uni':
        from .uni import get_uni_model
        model = get_uni_model(device)

    elif model.lower() in ['uni2', 'uni-2']:
        from .uni2 import get_uni_model
        model = get_uni_model(device)

    elif model.lower() == 'conch':
        from .conch import get_conch_model
        model = get_conch_model(device)

    elif model.lower() == 'mstar':
        from .mSTAR import get_mSTAR_model
        default_ckpt = '/jhcnas3/Pathology/code/PrePath/models/ckpts/mSTAR.pth'
        ckpt = ckpt_path if ckpt_path else default_ckpt
        model = get_mSTAR_model(device, ckpt, jit=False)

    elif model == 'virchow':
        from .virchow import get_virchow_model
        model = get_virchow_model(device)

    elif model == 'virchow2':
        from .virchow2 import get_virchow_model
        model = get_virchow_model(device)

    elif model.lower() == 'h-optimus-0':
        from .h_optimus_0 import get_model
        model = get_model(device)

    elif model.lower() == 'h-optimus-1':
        from .h_optimus_1 import get_model
        model = get_model(device)

    else:
        raise NotImplementedError(f'{model} is not implemented')

    model = model.eval()
    return model

def get_custom_transformer(model_name):
    """
    Get the appropriate image transformer for a given model

    Args:
        model_name (str): Name of the model

    Returns:
        torchvision.transforms: Image preprocessing transforms

    Raises:
        NotImplementedError: If model is not supported
    """
    if model_name.lower() in ['resnet50', 'resnet101']:
        from .resnet_custom import custom_transforms
        custom_trans = custom_transforms()

    elif model_name.lower() == 'uni':
        from .uni import get_uni_trans
        custom_trans = get_uni_trans()

    elif model_name.lower() in ['uni2', 'uni-2']:
        from .uni2 import get_uni_trans
        custom_trans = get_uni_trans()

    elif model_name.lower() == 'conch':
        from .conch import get_conch_trans
        custom_trans = get_conch_trans()

    elif model_name.lower() == 'mstar':
        from .mSTAR import get_mSTAR_trans
        custom_trans = get_mSTAR_trans()

    elif model_name == 'virchow':
        from .virchow import get_virchow_trans
        custom_trans = get_virchow_trans()

    elif model_name == 'virchow2':
        from .virchow2 import get_virchow_trans
        custom_trans = get_virchow_trans()

    elif model_name.lower() in ['gpfm', 'ccs', 'cytofm', 'dinov2']:
        from .dinov2 import build_transform
        custom_trans = build_transform()

    elif model_name.lower() == 'crown':
        from .crown import get_crown_transform
        custom_trans = get_crown_transform()

    elif model_name.lower() == 'h-optimus-0':
        from .h_optimus_0 import get_trans
        custom_trans = get_trans()

    elif model_name.lower() == 'h-optimus-1':
        from .h_optimus_1 import get_trans
        custom_trans = get_trans()

    else:
        raise NotImplementedError(f'Transformers for {model_name} is not implemented')

    return custom_trans
