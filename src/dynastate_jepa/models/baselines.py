"""Matched-width falsification baselines."""

from ..losses.objectives import MaskGenerator
from .dynastate import DynaStateJEPA


class NaiveAlignment(DynaStateJEPA):
    def __init__(self, mode, **kwargs):
        kwargs.update(use_lag_graph=False, use_subspace_binding=False,
                      sigreg_scope="none", use_recon=False, use_loo_mask=False)
        super().__init__(**kwargs)
        self.mode = mode
        self.supports_transition = False

    def forward_pretrain(self, x, masks=None, tau_s=1., rec_weight=.5, return_graph=True,
                         *, sig_weight=None):
        trend = self.encoder(x, component="trend")
        h = trend["h_L1"]
        if self.mode == "mode1_naive":
            c = h.size(1)
            # Pairwise squared L2 averaged over ordered distinct channels.
            loss = 2 * c / max(c - 1, 1) * (h - h.mean(dim=1, keepdim=True)).square().mean()
        else:
            seasonal = self.encoder(x, component="seasonal")
            loss = (h - seasonal["h_L1"]).square().mean()
        zero = loss.new_zeros(())
        return dict(loss=loss, pred_loss=loss, sigreg_loss=zero, recon_loss=zero), {
            key: trend[key].detach() if trend[key] is not None else None
            for key in ("z_slow", "z_fast", "G", "tau_hat")
        }


def build_model(variant="dynastate_mvp", **kwargs):
    if variant in {"mode1_naive", "mode2_naive"}:
        return NaiveAlignment(variant, **kwargs)
    if variant in {"ci_patch_jepa", "vanilla_jepa"}:
        kwargs.update(use_lag_graph=False, use_subspace_binding=False,
                      sigreg_scope="none", use_recon=False, use_loo_mask=False)
        if variant == "ci_patch_jepa":
            kwargs["use_delta"] = False
        model = DynaStateJEPA(**kwargs)
        model.channel_independent = variant == "ci_patch_jepa"
        if model.channel_independent:
            model.mask_generator = MaskGenerator(p_ch=0., gamma=False, cross_channel=False)
        return model
    if variant == "dynastate_v1_1":
        kwargs.setdefault("normalize_by_batch", False)
        kwargs.setdefault("sig_grad_scale", 1.)
        kwargs.setdefault("use_innovation", False)
    if variant in {"dynastate_v1_1", "dynastate_v1_2"}:
        kwargs.setdefault("legacy_pma", kwargs.get("n_slots", 1) == 1)
    if variant not in {"dynastate_mvp", "dynastate_v1_1", "dynastate_v1_2", "dynastate_v1_3"}:
        raise ValueError(f"Unknown variant: {variant}")
    return DynaStateJEPA(**kwargs)
