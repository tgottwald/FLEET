from dataclasses import dataclass


def get_wandb_names(args: dataclass) -> tuple[str, str, str]:
    """Generate the group, run and project names for wandb based on the experiment arguments."""

    # General attributes that must be present in args
    assert hasattr(args, "exp_name"), "args must have an 'exp_name' attribute"
    assert hasattr(
        args, "wandb_project_name"
    ), "args must have a 'wandb_project_name' attribute"
    assert hasattr(args, "seed"), "args must have a 'seed' attribute"

    group_name = f"{args.exp_name}"

    if hasattr(args, "learning_rate"):
        group_name += f"_LR({args.learning_rate})"

    run_name = group_name + f"_{args.seed}"

    project_name = args.wandb_project_name

    return group_name, run_name, project_name
