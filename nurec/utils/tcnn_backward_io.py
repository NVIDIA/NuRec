# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pack TCNN backward storage without changing gradients or native failures."""


def install_tcnn_backward_io(tcnn):
    import torch

    from tinycudann import modules

    install_on_module(modules, torch)


def install_on_module(modules, torch):
    cls = modules._module_function_backward
    if getattr(cls, "_nre_packed_backward_io", False):
        return

    def forward(ctx, ctx_fwd, doutput, input, params, output):
        ctx.ctx_fwd = ctx_fwd
        # Preserve the original saved gradient and higher-order autograd path.
        ctx.save_for_backward(input, params, doutput)
        with torch.no_grad():
            scaled_grad = (doutput * ctx_fwd.loss_scale).contiguous()
            input_grad, params_grad = ctx_fwd.native_tcnn_module.bwd(
                ctx_fwd.native_ctx, input, params, output, scaled_grad
            )
            input_grad = modules.null_tensor_like(input) if input_grad is None else input_grad / ctx_fwd.loss_scale
            params_grad = modules.null_tensor_like(params) if params_grad is None else params_grad / ctx_fwd.loss_scale
        return input_grad, params_grad

    cls.forward = staticmethod(forward)
    cls._nre_packed_backward_io = True
