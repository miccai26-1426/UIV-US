from models.uiv_us.build_uiv_us import uiv_us_model_registry


def get_model(modelname="UIV-US", args=None, opt=None):
    if modelname != "UIV-US":
        raise RuntimeError("Could not find the model:", modelname)

    model = uiv_us_model_registry["vit_b"](args=args, checkpoint=getattr(args, "pretrained_ckpt", None))
    return model
