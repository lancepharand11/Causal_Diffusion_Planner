import math
import torch 
import numpy as np
from dataclasses import dataclass

from typing import Optional, Tuple, Dict, Union, List
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler, DDPMSchedulerOutput
from diffusers.utils.torch_utils import randn_tensor


# * Temporal Diffusion implementation
class DynState:
    """
    Caches for dynamics states during diffusion process
    - yhat_t_prev : \hat{y}^{t}_{T_o+h-1}
    - yhat_tm1_prev : \hat{y}^{t-1}_{T_o+h-1}
    - tilde_eps_tm1_prev : \tilde{\epsilon}^{t-1}_{h-1}
    - eps_tilde_prev : \tilde{\epsilon}_{\theta,h-1}  #! this is a pred from the model
    """
    def __init__(self,
                 yhat_t_prev : torch.Tensor,
                 yhat_tm1_prev : torch.Tensor,
                 tilde_eps_tm1_prev : torch.Tensor,
                 eps_tilde_prev : torch.Tensor,
                 ):
        self.yhat_t_prev = yhat_t_prev
        self.yhat_tm1_prev = yhat_tm1_prev
        self.tilde_eps_tm1_prev = tilde_eps_tm1_prev
        self.eps_tilde_prev = eps_tilde_prev
    

class TemporalDiffusionScheduler(DDPMScheduler):
    """
    COPIED from DDPMScheduler:
    `DDPMScheduler` explores the connections between denoising score matching and Langevin dynamics sampling.

    This model inherits from [`SchedulerMixin`] and [`ConfigMixin`]. Check the superclass documentation for the generic
    methods the library implements for all schedulers such as loading and saving.

    Args:
        num_train_timesteps (`int`, defaults to 1000):
            The number of diffusion steps to train the model.
        beta_start (`float`, defaults to 0.0001):
            The starting `beta` value of inference.
        beta_end (`float`, defaults to 0.02):
            The final `beta` value.
        beta_schedule (`str`, defaults to `"linear"`):
            The beta schedule, a mapping from a beta range to a sequence of betas for stepping the model. Choose from
            `linear`, `scaled_linear`, `squaredcos_cap_v2`, or `sigmoid`.
        trained_betas (`np.ndarray`, *optional*):
            An array of betas to pass directly to the constructor without using `beta_start` and `beta_end`.
        variance_type (`str`, defaults to `"fixed_small"`):
            Clip the variance when adding noise to the denoised sample. Choose from `fixed_small`, `fixed_small_log`,
            `fixed_large`, `fixed_large_log`, `learned` or `learned_range`.
        clip_sample (`bool`, defaults to `True`):
            Clip the predicted sample for numerical stability.
        clip_sample_range (`float`, defaults to 1.0):
            The maximum magnitude for sample clipping. Valid only when `clip_sample=True`.
        prediction_type (`str`, defaults to `epsilon`, *optional*):
            Prediction type of the scheduler function; can be `epsilon` (predicts the noise of the diffusion process),
            `sample` (directly predicts the noisy sample`) or `v_prediction` (see section 2.4 of [Imagen
            Video](https://imagen.research.google/video/paper.pdf) paper).
        thresholding (`bool`, defaults to `False`):
            Whether to use the "dynamic thresholding" method. This is unsuitable for latent-space diffusion models such
            as Stable Diffusion.
        dynamic_thresholding_ratio (`float`, defaults to 0.995):
            The ratio for the dynamic thresholding method. Valid only when `thresholding=True`.
        sample_max_value (`float`, defaults to 1.0):
            The threshold value for dynamic thresholding. Valid only when `thresholding=True`.
        timestep_spacing (`str`, defaults to `"leading"`):
            The way the timesteps should be scaled. Refer to Table 2 of the [Common Diffusion Noise Schedules and
            Sample Steps are Flawed](https://huggingface.co/papers/2305.08891) for more information.
        steps_offset (`int`, defaults to 0):
            An offset added to the inference steps, as required by some model families.
        rescale_betas_zero_snr (`bool`, defaults to `False`):
            Whether to rescale the betas to have zero terminal SNR. This enables the model to generate very bright and
            dark samples instead of limiting it to samples with medium brightness. Loosely related to
            [`--offset_noise`](https://github.com/huggingface/diffusers/blob/74fd735eb073eb1d774b1ab4154a0876eb82f055/examples/dreambooth/train_dreambooth.py#L506).
   
   
    Temporal diff additions:
        - eta_gamma: used define the hyperparam gamma ( \bar{\gamma}^t = \eta \bar{\alpha}^t + (1-\eta) )
        - horizon_dim: first index of the action 
    Expect shapes:
      - history_clean: (B, T_o, *img_shape)  already in action-map space
      - sample/model_output: (B, T_a, *img_shape)  (vector or (C,H,W))
    """
    def __init__(self,
                *args,
                # * Temporal diff additions
                eta_gamma : float = 0.5,
                **kwargs
                ):
        super().__init__(*args, **kwargs)

        # * Temporal diff additions
        self.eta_gamma = eta_gamma
    
    def _abars(self, t: int, device: torch.device, dtype: torch.dtype):
        abar_t = self.alphas_cumprod[t].to(device=device, dtype=dtype)
        gbar_t = self.eta_gamma * abar_t + (1.0 - self.eta_gamma) 
        return abar_t, gbar_t
    
    
    # ** Forward process
    def add_noise_with_history_pair(self,
                                    history_clean: torch.Tensor,  # (B, T_o, *img_shape)
                                    tau_clean: torch.Tensor,  # (B, T_a, *img_shape)
                                    timesteps: torch.IntTensor,  # (B,)
                                    generator: Optional[torch.Generator] = None
                                    ):
        """
        Based on the DyDiff method and the CompDiffuser method:
        https://arxiv.org/abs/2503.00951
        https://arxiv.org/abs/2503.05153
        
        Build noisy pairs at steps t and t-1 using the SAME i.i.d. epsilon along the horizon:
            - noisy_tau_t : tau^t
            - noisy_tau_tm1 : tau^{t-1}
            - correlated_noise_t : \tilde{\epsilon}^t  (training target)
        Returns:
            noisy_tau_t, noisy_tau_tm1, correlated_noise_t
            shapes: (B, T_a, *img_shape) each
        """
        
        B = tau_clean.shape[0]
        T_o = history_clean.shape[1]
        T_a = tau_clean.shape[1]
        device, dtype = tau_clean.device, tau_clean.dtype
        img_shape = tau_clean.shape[2:]

        noisy_tau_t = torch.empty_like(tau_clean)
        noisy_tau_tm1 = torch.empty_like(tau_clean)
        correlated_noise_t = torch.empty_like(tau_clean)

        for b in range(B):
            t = timesteps[b].item()
            abar_t, gbar_t = self._abars(t, device, dtype)
            prev_t = self.previous_timestep(timestep=t)
            abar_tm1, gbar_tm1 = self._abars(max(prev_t, 0), device, dtype)

            sq_abar_t = abar_t.sqrt()
            sq_1mabar_t = (1.0 - abar_t).sqrt()
            sq_gbar_t = gbar_t.sqrt()
            sq_1mgbar_t = (1.0 - gbar_t).sqrt()

            sq_abar_tm1 = abar_tm1.sqrt()
            sq_1mabar_tm1 = (1.0 - abar_tm1).sqrt()
            sq_gbar_tm1 = gbar_tm1.sqrt()
            sq_1mgbar_tm1 = (1.0 - gbar_tm1).sqrt()

            # Dyn from clean history at t and t-1
            y_prev_t = None
            y_prev_tm1 = None
            for j in range(T_o):
                xj = history_clean[b, j]
                y_prev_t = xj if y_prev_t is None else (sq_gbar_t * xj + sq_1mgbar_t * y_prev_t)
                y_prev_tm1 = xj if y_prev_tm1 is None else (sq_gbar_tm1 * xj + sq_1mgbar_tm1 * y_prev_tm1)

            # Use same i.i.d eps across t and t-1
            eps_iid = randn_tensor((T_a, *img_shape), device=device, dtype=dtype, generator=generator)

            # correlated noise base cases\
            # ! orig paper doesn't say if this should be 0 or noise. Assuming its noise so variance is constant across h 
            tilde_prev_t = randn_tensor(img_shape, device=device, dtype=dtype, generator=generator)
            tilde_prev_tm1 = randn_tensor(img_shape, device=device, dtype=dtype, generator=generator)

            for h in range(T_a):
                xh = tau_clean[b, h]

                # Dynamics at t and t-1
                y_curr_t = sq_gbar_t * xh + sq_1mgbar_t * y_prev_t
                y_curr_tm1 = sq_gbar_tm1 * xh + sq_1mgbar_tm1 * y_prev_tm1

                # Correlated noise along horizon using the SAME eps_iid[h]
                tilde_h_t = sq_gbar_t * eps_iid[h] + sq_1mgbar_t * tilde_prev_t
                tilde_h_tm1 = sq_gbar_tm1 * eps_iid[h] + sq_1mgbar_tm1 * tilde_prev_tm1

                # Forward mixes
                noisy_tau_t[b, h] = sq_abar_t * y_curr_t + sq_1mabar_t * tilde_h_t
                noisy_tau_tm1[b, h] = sq_abar_tm1 * y_curr_tm1 + sq_1mabar_tm1 * tilde_h_tm1
                correlated_noise_t[b, h] = tilde_h_t

                # advance
                y_prev_t = y_curr_t
                y_prev_tm1 = y_curr_tm1
                tilde_prev_t = tilde_h_t
                tilde_prev_tm1 = tilde_h_tm1

        return noisy_tau_t, noisy_tau_tm1, correlated_noise_t
    
    # * OLD: may update this if needed
    # def add_noise_with_history(self,
    #                            history_clean : torch.Tensor,
    #                            tau_clean : torch.Tensor,
    #                            timesteps : torch.IntTensor,
    #                            ) -> Tuple[torch.Tensor, torch.Tensor]:
    #     """
    #     # ! IMP: map history_clean to the same number of channels as action
        
    #     Based on the DyDiff method:
    #     https://arxiv.org/abs/2503.00951
        
    #     Create latents based on previous history and current clean sample
        
    #     Returns:
    #         - noisy_tau        : (B, T_a, *img_shape)
    #         - correlated_noise : (B, T_a, *img_shape)   # target for training
    #     """
        
    #     B = tau_clean.shape[0]
    #     T_o = history_clean.shape[1]
    #     T_a = tau_clean.shape[1]
    #     device, dtype = tau_clean.device, tau_clean.dtype
    #     img_shape = tau_clean.shape[2:]

    #     noisy = torch.empty_like(tau_clean)
    #     tilde_eps = torch.empty_like(tau_clean)

    #     for b in range(B):
    #         t = int(timesteps[b].item())
    #         abar_t, gbar_t = self._abars(t, device, dtype)
            
    #         sq_abar = abar_t.sqrt()
    #         sq_1mabar = (1.0 - abar_t).sqrt()
    #         sq_gbar = gbar_t.sqrt()
    #         sq_1mgbar = (1.0 - gbar_t).sqrt()

    #         # Dyn from clean history
    #         y_prev = None
    #         # init_noise = randn_tensor(img_shape, device=device, dtype=dtype)
    #         for j in range(T_o):
    #             xj = history_clean[b, j] 
    #             # y_prev = sq_abar * xj + init_noise * sq_1mabar if y_prev is None else ((sq_gbar * xj) + (sq_1mgbar * y_prev))
    #             y_prev = xj if y_prev is None else ((sq_gbar * xj) + (sq_1mgbar * y_prev))

    #         # forward process over the spatial action maps
    #         # ! orig paper doesn't say if this should be 0 or noise. Assuming its noise so variance is constant across h 
    #         tilde_prev = randn_tensor(img_shape, device=device, dtype=dtype)
    #         for h in range(T_a):
    #             xj = tau_clean[b, h]
    #             y_curr = sq_gbar * xj + sq_1mgbar * y_prev

    #             eps_h = randn_tensor(img_shape, device=device, dtype=dtype)
    #             tilde_h = sq_gbar * eps_h + sq_1mgbar * tilde_prev

    #             noisy[b, h] = sq_abar * y_curr + sq_1mabar * tilde_h
    #             tilde_eps[b, h] = tilde_h

    #             y_prev = y_curr
    #             tilde_prev = tilde_h

    #     return noisy, tilde_eps
    

    # ** Reverse process
    @torch.no_grad()
    def init_state_for_t(self, 
                         t: int, 
                         history_clean: torch.Tensor,
                         generator: Optional[torch.Generator] = None,
                         ) -> DynState:
        """
        Build base caches at diffusion step t using ONLY clean history (j<=T_o)
        Returns an DynState for the rest of the recursion process 
        """
        
        device, dtype = history_clean.device, history_clean.dtype
        B, T_o = history_clean.shape[:2]
        img_shape = history_clean.shape[2:]

        _, gbar_t = self._abars(t, device, dtype)
        prev_t = self.previous_timestep(timestep=t)
        _, gbar_tm1 = self._abars(max(prev_t, 0), device, dtype)

        sq_gbar_t = gbar_t.sqrt()
        sq_1mgbar_t = (1.0 - gbar_t).sqrt()
        sq_gbar_tm1 = gbar_tm1.sqrt()
        sq_1mgbar_tm1 = (1.0 - gbar_tm1).sqrt()
        
        y_prev_t = None
        y_prev_tm1 = None
        # init_noise = randn_tensor(img_shape, device=device, dtype=dtype)

        for j in range(T_o):
            xj = history_clean[:, j]
            y_prev_t = xj if y_prev_t is None else (sq_gbar_t * xj + sq_1mgbar_t * y_prev_t)
            y_prev_tm1 = xj if y_prev_tm1 is None else (sq_gbar_tm1 * xj + sq_1mgbar_tm1 * y_prev_tm1)
        
        # ! orig paper doesn't say if this should be 0 or noise. Assuming its noise so variance is constant across h 
        # eps0 = randn_tensor((B, *img_shape), device=device, dtype=dtype, generator=generator)
        eps_tilde_prev = randn_tensor((B, *img_shape), device=device, dtype=dtype, generator=generator)
        eps0_tm1 = randn_tensor((B, *img_shape), device=device, dtype=dtype, generator=generator)

        return DynState(
            yhat_t_prev=y_prev_t,
            yhat_tm1_prev=y_prev_tm1,
            tilde_eps_tm1_prev=eps0_tm1,
            eps_tilde_prev=eps_tilde_prev,
        )
    
    def step_single_w_grad(self,
                    eps_tilde_h: torch.Tensor,  # (B, *img_shape)
                    h: int,
                    timestep: int,
                    sample: torch.Tensor,
                    state: DynState,
                    ):
        """
        args:
            eps_tilde_h: predicted correlated noise at horizon index h
            h: horizon index
            timestep: current diffusion timestep t
            sample: current sample at step t (tau^t)
            state: DynState caches
            
        One-index reverse update at horizon h
        Advances state caches (same as step_single) so it can be called sequentially over h.

        Returns:
            tau_tm1_h: tau_h^{t-1}
            tau_hat0_h: \hat{\tau}_h^0 (pred_original_sample for this h)
        """
        
        device, dtype = sample.device, sample.dtype
        abar_t, gbar_t = self._abars(timestep, device, dtype)
        
        prev_t = self.previous_timestep(timestep=timestep)
        abar_tm1, gbar_tm1 = self._abars(max(prev_t, 0), device, dtype)
        
        # abar_tm1, gbar_tm1 = self._abars(max(timestep - 1, 0), device, dtype)
        
        sq_abar_t = abar_t.sqrt()
        sq_1mabar_t = (1.0 - abar_t).sqrt()
        sq_gbar_t = gbar_t.sqrt()
        sq_1mgbar_t = (1.0 - gbar_t).sqrt()

        sq_abar_tm1 = abar_tm1.sqrt()
        sq_1mabar_tm1 = (1.0 - abar_tm1).sqrt()
        sq_gbar_tm1 = gbar_tm1.sqrt()
        sq_1mgbar_tm1 = (1.0 - gbar_tm1).sqrt()

        tau_t_h = sample[:, h]  # (B, *img_shape)

        # remove diffusion noise
        yhat_t_curr = (tau_t_h - sq_1mabar_t * eps_tilde_h) / sq_abar_t
        
        # if h == 0:
        #     print(f"yhat_t_curr max: {torch.max(yhat_t_curr.flatten())}")

        # invert Dyn -> clean map 
        tau_hat0_h = (yhat_t_curr - sq_1mgbar_t * state.yhat_t_prev) / sq_gbar_t
        
        # ! IMP: Need to add clamping since sq_abar_t is tiny in the beginning which causes tau to explode
        # apply dynamic threshold from DDPMscheduler when needed
        # use_guard = (abar_t.item() < 1e-2)
        # if use_guard:
        #     tau_hat0_h = self._threshold_sample(tau_hat0_h)
        # tau_hat0_h = self._threshold_sample(tau_hat0_h)
        tau_hat0_h = tau_hat0_h.clamp(-5.0, 5.0)

        # print(f"tau_hat0_h min: {tau_hat0_h.min()}")
        # print(f"tau_hat0_h max: {tau_hat0_h.max()}")
        
        # noise transport to t-1
        eps_iid_hat = (eps_tilde_h - sq_1mgbar_t * state.eps_tilde_prev) / sq_gbar_t
        tilde_eps_tm1_h = sq_gbar_tm1 * eps_iid_hat + sq_1mgbar_tm1 * state.tilde_eps_tm1_prev

        # rebuild Dyn at t-1
        yhat_tm1_curr = sq_gbar_tm1 * tau_hat0_h + sq_1mgbar_tm1 * state.yhat_tm1_prev

        # form tau at t-1
        tau_tm1_h = sq_abar_tm1 * yhat_tm1_curr + sq_1mabar_tm1 * tilde_eps_tm1_h
        
        # advance caches
        state.yhat_t_prev = yhat_t_curr
        state.yhat_tm1_prev = yhat_tm1_curr
        state.tilde_eps_tm1_prev = tilde_eps_tm1_h
        state.eps_tilde_prev = eps_tilde_h

        return tau_tm1_h, tau_hat0_h

    @torch.no_grad()
    def step_single(self,
                    eps_tilde_h: torch.Tensor,  # (B, *img_shape)
                    h: int,
                    timestep: int,
                    sample: torch.Tensor,
                    state: DynState,
                    advCache=True,
                    ):
        """
        args:
            eps_tilde_h: predicted correlated noise at horizon index h
            h: horizon index
            timestep: current diffusion timestep t
            sample: current sample at step t (tau^t)
            state: DynState caches
            
        One-index reverse update at horizon h 
        
        Returns:
            tau_tm1_h: tau_h^{t-1}
            tau_hat0_h: \hat{\tau}_h^0 (pred_original_sample for this h)
        """
        
        device, dtype = sample.device, sample.dtype
        abar_t, gbar_t = self._abars(timestep, device, dtype)
        
        prev_t = self.previous_timestep(timestep=timestep)
        abar_tm1, gbar_tm1 = self._abars(max(prev_t, 0), device, dtype)
        
        # abar_tm1, gbar_tm1 = self._abars(max(timestep - 1, 0), device, dtype)
        
        sq_abar_t = abar_t.sqrt()
        sq_1mabar_t = (1.0 - abar_t).sqrt()
        sq_gbar_t = gbar_t.sqrt()
        sq_1mgbar_t = (1.0 - gbar_t).sqrt()

        sq_abar_tm1 = abar_tm1.sqrt()
        sq_1mabar_tm1 = (1.0 - abar_tm1).sqrt()
        sq_gbar_tm1 = gbar_tm1.sqrt()
        sq_1mgbar_tm1 = (1.0 - gbar_tm1).sqrt()

        tau_t_h = sample[:, h]  # (B, *img_shape)

        # remove diffusion noise
        yhat_t_curr = (tau_t_h - sq_1mabar_t * eps_tilde_h) / sq_abar_t
        
        # if h == 0:
        #     print(f"yhat_t_curr max: {torch.max(yhat_t_curr.flatten())}")

        # invert Dyn -> clean map 
        tau_hat0_h = (yhat_t_curr - sq_1mgbar_t * state.yhat_t_prev) / sq_gbar_t
        
        # ! IMP: Need to add clamping since sq_abar_t is tiny in the beginning which causes tau to explode
        # ! changed clamping since using standardization now 
        # apply dynamic threshold from DDPMscheduler when needed
        # use_guard = (abar_t.item() < 1e-2)
        # if use_guard:
        #     tau_hat0_h = self._threshold_sample(tau_hat0_h)
        # tau_hat0_h = self._threshold_sample(tau_hat0_h)
        tau_hat0_h = tau_hat0_h.clamp(-5.0, 5.0)

        # print(f"tau_hat0_h min: {tau_hat0_h.min()}")
        # print(f"tau_hat0_h max: {tau_hat0_h.max()}")
        
        # noise transport to t-1
        eps_iid_hat = (eps_tilde_h - sq_1mgbar_t * state.eps_tilde_prev) / sq_gbar_t
        tilde_eps_tm1_h = sq_gbar_tm1 * eps_iid_hat + sq_1mgbar_tm1 * state.tilde_eps_tm1_prev

        # rebuild Dyn at t-1
        yhat_tm1_curr = sq_gbar_tm1 * tau_hat0_h + sq_1mgbar_tm1 * state.yhat_tm1_prev

        # form tau at t-1
        tau_tm1_h = sq_abar_tm1 * yhat_tm1_curr + sq_1mabar_tm1 * tilde_eps_tm1_h
        
        # advance caches
        if advCache:
            state.yhat_t_prev = yhat_t_curr
            state.yhat_tm1_prev = yhat_tm1_curr
            state.tilde_eps_tm1_prev = tilde_eps_tm1_h
            state.eps_tilde_prev = eps_tilde_h

        return tau_tm1_h, tau_hat0_h, state
    
    # ** OLD: may update this if needed
    # @torch.no_grad()
    # def step(self,
    #          model_output: torch.Tensor,
    #          timestep: int,
    #          sample: torch.Tensor,
    #          generator: Optional[torch.Generator] = None,
    #          return_dict: bool = True,
    #          **kwargs,
    #          ) -> Union[DDPMSchedulerOutput, Tuple[torch.Tensor, torch.Tensor]]:
    #     """
    #     ! To run temporal diffusion, you MUST pass the `state` kwarg else it defaults to normal DDPM behavior
    #     """
        
    #     state: Optional[DynState] = kwargs.pop("state", None)
    #     if state is None:
    #         return super().step(model_output, timestep, sample, generator=generator, return_dict=return_dict)

    #     # Steps B -> F of the reverse process
    #     device, dtype = sample.device, sample.dtype
        
    #     abar_t, gbar_t = self._abars(timestep, device, dtype)
    #     abar_tm1, gbar_tm1 = self._abars(max(timestep - 1, 0), device, dtype)

    #     sq_abar_t = abar_t.sqrt()
    #     sq_1mabar_t = (1.0 - abar_t).sqrt()
    #     sq_gbar_t = gbar_t.sqrt()
    #     sq_1mgbar_t = (1.0 - gbar_t).sqrt()
        
    #     sq_abar_tm1 = abar_tm1.sqrt()
    #     sq_1mabar_tm1 = (1.0 - abar_tm1).sqrt()
    #     sq_gbar_tm1 = gbar_tm1.sqrt()
    #     sq_1mgbar_tm1 = (1.0 - gbar_tm1).sqrt()

    #     B, T_a = sample.shape[:2]
    #     img_shape = sample.shape[2:]

    #     tau_tm1 = torch.empty_like(sample)
    #     pred_x0 = torch.empty_like(sample)  # predicted clean action maps

    #     for h in range(T_a):
    #         eps_tilde_h = model_output[:, h] 
    #         tau_t_h = sample[:, h] 

    #         # remove diffusion noise 
    #         yhat_t_curr = (tau_t_h - sq_1mabar_t * eps_tilde_h) / sq_abar_t

    #         # invert Dyn -> clean map 
    #         tau_hat0_h  = (yhat_t_curr - sq_1mgbar_t * state.yhat_t_prev) / sq_gbar_t

    #         # noise transport to t-1
    #         eps_iid_hat = (eps_tilde_h - sq_1mgbar_t * state.eps_tilde_prev) / sq_gbar_t
    #         tilde_eps_tm1_h = sq_gbar_tm1 * eps_iid_hat + sq_1mgbar_tm1 * state.tilde_eps_tm1_prev

    #         # rebuild Dyn at t-1
    #         yhat_tm1_curr = sq_gbar_tm1 * tau_hat0_h + sq_1mgbar_tm1 * state.yhat_tm1_prev

    #         # form tau at t-1
    #         tau_tm1_h = sq_abar_tm1 * yhat_tm1_curr + sq_1mabar_tm1 * tilde_eps_tm1_h

    #         tau_tm1[:, h] = tau_tm1_h
    #         pred_x0[:, h] = tau_hat0_h

    #         # advance caches
    #         state.yhat_t_prev = yhat_t_curr
    #         state.yhat_tm1_prev = yhat_tm1_curr
    #         state.tilde_eps_tm1_prev = tilde_eps_tm1_h
    #         state.eps_tilde_prev = eps_tilde_h

    #     if not return_dict:
    #         return tau_tm1, pred_x0
        
    #     return DDPMSchedulerOutput(prev_sample=tau_tm1, pred_original_sample=pred_x0)
