from contextlib import ExitStack, contextmanager


@contextmanager
def capture(model):
    """Read the last query, pre-projection head values and block outputs."""

    def save(key):
        def hook(module, inputs, output):
            if key == "pattern":
                value = output[:, :, -1, :]
            elif key == "heads":
                value = inputs[0][:, -1].unflatten(-1, (model.cfg.heads, -1))
            else:
                value = output[:, -1]
            cache[key].append(value.detach().clone())

        return hook

    with ExitStack() as stack:
        cache = {"pattern": [], "heads": [], "residual": []}
        for block in model.h:
            for key, module in (
                ("pattern", block.attn.softmax),
                ("heads", block.attn.c_proj),
                ("residual", block),
            ):
                stack.enter_context(module.register_forward_hook(save(key)))
        yield cache


@contextmanager
def ablate(model, layer, head, mean=None):
    """Replace one head at the last position, before the output projection."""
    width = model.cfg.width // model.cfg.heads
    if not 0 <= layer < len(model.h) or not 0 <= head < model.cfg.heads:
        raise IndexError("invalid layer or head")
    if mean is not None and mean.shape != (width,):
        raise ValueError("expected one head vector")

    def replace(module, inputs):
        x = inputs[0].clone()
        x[:, -1, head * width : (head + 1) * width] = 0 if mean is None else mean
        return (x,)

    with model.h[layer].attn.c_proj.register_forward_pre_hook(replace):
        yield
