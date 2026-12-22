"""Model initialization, optimizer/scheduler setup, and checkpoint saving/loading for T5-small."""
import os

import torch
import transformers
from transformers import T5Config, T5ForConditionalGeneration
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS

DEVICE = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')


def initialize_model(args):
    '''
    --finetune: load the pretrained google-t5/t5-small weights (used for all reported results).
    Otherwise: same architecture with random weights (training from scratch).
    '''

    model_name = "google-t5/t5-small"

    if args.finetune:
        # Load pretrained T5-small weights
        model = T5ForConditionalGeneration.from_pretrained(
            model_name
        )
    else:
        # Randomly initialized T5-small with the pretrained model's architecture
        config = T5Config.from_pretrained(model_name)
        model = T5ForConditionalGeneration(config)

    return model.to(DEVICE)


def mkdir(dirpath):
    if not os.path.exists(dirpath):
        try:
            os.makedirs(dirpath)
        except FileExistsError:
            pass


def save_model(checkpoint_dir, model, best):
    # Save to <checkpoint_dir>/best (best dev Record F1 so far) or <checkpoint_dir>/last

    if best:
        save_dir = os.path.join(checkpoint_dir, "best")
    else:
        save_dir = os.path.join(checkpoint_dir, "last")

    mkdir(save_dir)

    model.save_pretrained(save_dir)


def load_model_from_checkpoint(args, best):

    model_type = "ft" if args.finetune else "scr"

    checkpoint_dir = os.path.join(
        "checkpoints",
        f"{model_type}_experiments",
        args.experiment_name
    )

    if best:
        checkpoint_dir = os.path.join(checkpoint_dir, "best")
    else:
        checkpoint_dir = os.path.join(checkpoint_dir, "last")

    model = T5ForConditionalGeneration.from_pretrained(
        checkpoint_dir
    )

    return model.to(DEVICE)


def initialize_optimizer_and_scheduler(args, model, epoch_length):
    optimizer = initialize_optimizer(args, model)
    scheduler = initialize_scheduler(args, optimizer, epoch_length)
    return optimizer, scheduler


def initialize_optimizer(args, model):
    # AdamW; weight decay on weight matrices only (not on LayerNorm weights or biases)
    decay_parameters = get_parameter_names(model, ALL_LAYERNORM_LAYERS)
    decay_parameters = [name for name in decay_parameters if "bias" not in name]
    optimizer_grouped_parameters = [
        {
            "params": [
                p for n, p in model.named_parameters() if (n in decay_parameters and p.requires_grad)
            ],
            "weight_decay": args.weight_decay,
        },
        {
            "params": [
                p for n, p in model.named_parameters() if (n not in decay_parameters and p.requires_grad)
            ],
            "weight_decay": 0.0,
        },
    ]

    if args.optimizer_type == "AdamW":
        optimizer = torch.optim.AdamW(
            optimizer_grouped_parameters, lr=args.learning_rate, eps=1e-8, betas=(0.9, 0.999)
        )
    else:
        raise NotImplementedError

    return optimizer


def initialize_scheduler(args, optimizer, epoch_length):
    num_training_steps = epoch_length * args.max_n_epochs
    num_warmup_steps = epoch_length * args.num_warmup_epochs

    if args.scheduler_type == "none":
        return None
    elif args.scheduler_type == "cosine":
        return transformers.get_cosine_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    elif args.scheduler_type == "linear":
        return transformers.get_linear_schedule_with_warmup(optimizer, num_warmup_steps, num_training_steps)
    else:
        raise NotImplementedError


def get_parameter_names(model, forbidden_layer_types):
    result = []
    for name, child in model.named_children():
        result += [
            f"{name}.{n}"
            for n in get_parameter_names(child, forbidden_layer_types)
            if not isinstance(child, tuple(forbidden_layer_types))
        ]
    # Add model specific parameters (defined with nn.Parameter) since they are not in any child.
    result += list(model._parameters.keys())
    return result
