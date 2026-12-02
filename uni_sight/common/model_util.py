from termcolor import cprint


def print_params(model):
    """Print parameter counts broken down by top-level submodule."""
    params_dict = {}
    trainable_dict = {}
    all_num_param = sum(p.numel() for p in model.parameters())
    trainable_num_param = sum(p.numel() for p in model.parameters() if p.requires_grad)

    for name, param in model.named_parameters():
        part_name = name.split(".")[0]
        params_dict[part_name] = params_dict.get(part_name, 0) + param.numel()
        if param.requires_grad:
            trainable_dict[part_name] = trainable_dict.get(part_name, 0) + param.numel()

    cprint("----------------------------------", "cyan")
    cprint(f"Class name: {model.__class__.__name__}", "cyan")
    cprint(
        f"  Total parameters: {all_num_param / 1e6:.4f}M "
        f"(Trainable: {trainable_num_param / 1e6:.4f}M)",
        "cyan",
    )
    if all_num_param > 0:
        for part_name, num_params in params_dict.items():
            tr = trainable_dict.get(part_name, 0)
            cprint(
                f"   {part_name}: {num_params / 1e6:.4f}M "
                f"({num_params / all_num_param:.2%}, trainable: {tr / 1e6:.4f}M)",
                "cyan",
            )
    cprint("----------------------------------", "cyan")
