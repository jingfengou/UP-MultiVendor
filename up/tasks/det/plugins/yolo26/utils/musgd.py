"""Muon-SGD optimizer for the pinned YOLO26 training recipes."""

import torch


def orthogonalize(matrix):
    matrix = matrix.bfloat16()
    matrix /= matrix.norm() + 1e-7
    transpose = matrix.shape[0] > matrix.shape[1]
    if transpose:
        matrix = matrix.T
    for _ in range(5):
        gram = matrix @ matrix.T
        polynomial = -4.7750 * gram + 2.0315 * gram @ gram
        matrix = 3.4445 * matrix + polynomial @ matrix
    return matrix.T if transpose else matrix


def _muon_input(gradient, buffer, momentum, nesterov):
    buffer.lerp_(gradient, 1 - momentum)
    update = gradient.lerp(buffer, momentum) if nesterov else buffer
    if update.ndim == 4:
        update = update.view(len(update), -1)
    return update


def muon_update(gradient, buffer, momentum, nesterov):
    update = orthogonalize(_muon_input(gradient, buffer, momentum, nesterov))
    update *= max(1, gradient.size(-2) / gradient.size(-1)) ** 0.5
    return update


class MuSGD(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr=1e-3,
        momentum=0.0,
        weight_decay=0.0,
        nesterov=False,
        use_muon=False,
        muon=0.5,
        sgd=0.5,
        cls_w=1.0,
        param_names=None,
        detection=False,
        muon_transform=None,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            weight_decay=weight_decay,
            nesterov=nesterov,
            use_muon=use_muon,
        )
        if detection:
            defaults["param_names"] = param_names
        super().__init__(params, defaults)
        self.muon, self.sgd, self.cls_w = muon, sgd, cls_w
        self.detection = detection
        self.muon_transform = muon_transform if detection else None
        self.group_step = getattr(self.muon_transform, "step_group", None)

    def _muon_inputs(self, group):
        # Keep scheduling, momentum and weight decay outside the static transform.
        prepare = getattr(self.muon_transform, "prepare_inputs", None)
        if prepare is not None:
            result = prepare(self, group)
            if result is not None:
                return result
        inputs = []
        for parameter in group["params"]:
            if parameter.grad is None:
                parameter.grad = torch.zeros_like(parameter)
            state = self.state[parameter]
            if not state:
                state["momentum_buffer"] = torch.zeros_like(parameter)
                state["momentum_buffer_SGD"] = torch.zeros_like(parameter)
            inputs.append(
                _muon_input(
                    parameter.grad,
                    state["momentum_buffer"],
                    group["momentum"],
                    group["nesterov"],
                )
            )
        return inputs

    def _lr(self, group, index):
        names = group.get("param_names")
        if names is not None and "cv3" in names[index] and "23" in names[index]:
            return group["lr"] * self.cls_w
        return group["lr"]

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            transformed = (
                self.muon_transform(self._muon_inputs(group))
                if self.muon_transform is not None and group["use_muon"]
                else None
            )
            if self.group_step is not None and self.group_step(
                self, group, transformed
            ):
                continue
            for index, parameter in enumerate(group["params"]):
                if parameter.grad is None:
                    if not self.detection:
                        continue
                    parameter.grad = torch.zeros_like(parameter)
                lr = self._lr(group, index)
                gradient = parameter.grad
                state = self.state[parameter]
                momentum = group["momentum"]
                nesterov = group["nesterov"]
                if not state:
                    state["momentum_buffer"] = torch.zeros_like(parameter)
                    if group["use_muon"]:
                        state["momentum_buffer_SGD"] = torch.zeros_like(parameter)
                if group["use_muon"]:
                    if transformed is None:
                        update = muon_update(
                            gradient, state["momentum_buffer"], momentum, nesterov
                        )
                    else:
                        update = transformed[index]
                        update *= max(1, gradient.size(-2) / gradient.size(-1)) ** 0.5
                    parameter.add_(
                        update.reshape(parameter.shape), alpha=-(lr * self.muon)
                    )
                    buffer = state["momentum_buffer_SGD"]
                    sgd_lr = lr * self.sgd
                else:
                    buffer = state["momentum_buffer"]
                    sgd_lr = lr
                if group["weight_decay"] != 0:
                    gradient = gradient.add(parameter, alpha=group["weight_decay"])
                buffer.mul_(momentum).add_(gradient)
                update = gradient.add(buffer, alpha=momentum) if nesterov else buffer
                parameter.add_(update, alpha=-sgd_lr)
        return loss
