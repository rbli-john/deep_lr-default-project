"""Ray actor that applies policy-gradient updates for RLOO.

The orchestrator (`rloo.py`) samples responses and computes rewards, then
calls this worker with tokenized sequences to perform gradient updates.

This file is intentionally incomplete. Students are expected to implement
`update(...)` while reusing the data/model/sampling setup provided here.
"""

import os
import warnings
import ray
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np
from typing import Optional

warnings.filterwarnings("ignore")

@ray.remote(num_gpus=1)
class RLOOUpdateWorker:
    """Owns policy/ref models and optimizer state for RLOO updates."""
    def __init__(
        self, 
        model_path, 
        optimizer_path, 
        scheduler_path,
        tokenizer_path=None, 
        ref_model_path=None,
        batch_size=64,
        gradient_accumulation_steps=1,
        gradient_clipping=1.0,
        group_size=16, 
        entropy_coefficient=0.01, 
        kl_divergence_coefficient=0.0, 
        lr_schedule='constant',
        learning_rate=1e-5, 
        weight_decay=0.01, 
        warmup_ratio=0.0,
        num_training_steps=250,
    ):
        self.model_path = model_path
        self.ref_model_path = ref_model_path if ref_model_path is not None else model_path
        self.tokenizer_path = tokenizer_path if tokenizer_path is not None else model_path
        self.optimizer_path = optimizer_path
        self.scheduler_path = scheduler_path
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.gradient_clipping = gradient_clipping
        self.group_size = group_size
        if self.group_size < 2:
            raise ValueError(f"group_size must be >= 2 for RLOO, got {self.group_size}")
        self.entropy_coefficient = entropy_coefficient
        self.kl_divergence_coefficient = kl_divergence_coefficient
        self.lr_schedule = lr_schedule
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        if warmup_ratio > 0:
            raise NotImplementedError("Warmup ratio > 0 is not supported for constant learning rate schedule")
        self.num_training_steps = num_training_steps

    def tear_down(self):
        """Release model/optimizer objects and clear GPU memory."""
        import gc
        if hasattr(self, 'tokenizer'):
            del self.tokenizer
        if hasattr(self, 'model'):
            del self.model
        if hasattr(self, 'ref_model'):
            del self.ref_model
        if hasattr(self, 'optimizer'):
            del self.optimizer
        if hasattr(self, 'scheduler'):
            del self.scheduler
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    def update_checkpoint_paths(self, model_path, optimizer_path, scheduler_path, load_checkpoint=False):
        """Update output paths (and optionally reload state immediately)."""
        self.model_path = model_path
        self.optimizer_path = optimizer_path
        self.scheduler_path = scheduler_path
        if load_checkpoint:
            self.load_checkpoint()

    def load_checkpoint(self):
        """Load policy model, optional reference model, and optimizer/scheduler."""
        self.tear_down()
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            # torch_dtype=torch.float32,
            torch_dtype=torch.bfloat16,
        ).to(device="cuda")
        self.model.gradient_checkpointing_enable()

        if self.kl_divergence_coefficient > 0:
            self.ref_model = AutoModelForCausalLM.from_pretrained(
                self.ref_model_path,
                torch_dtype=torch.bfloat16,
            ).to(device="cuda")
            self.ref_model.eval()
            for param in self.ref_model.parameters():
                param.requires_grad = False

        if self.optimizer_path and self.scheduler_path and os.path.exists(self.optimizer_path) and os.path.exists(self.scheduler_path):
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
            self.optimizer.load_state_dict(torch.load(self.optimizer_path))
            if self.lr_schedule == 'constant':
                self.scheduler = torch.optim.lr_scheduler.ConstantLR(self.optimizer, factor=1.0)
            else:
                raise ValueError(f"Invalid learning rate schedule: {self.lr_schedule}")
            
            self.scheduler.load_state_dict(torch.load(self.scheduler_path))
        else:
            self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
            
            if self.lr_schedule == 'constant':
                self.scheduler = torch.optim.lr_scheduler.ConstantLR(self.optimizer, factor=1.0)
            else:
                raise ValueError(f"Invalid learning rate schedule: {self.lr_schedule}")

        self.model.train()

    def save_checkpoint(self):
        """Persist optimizer/scheduler state plus model+tokenizer weights."""
        torch.save(self.optimizer.state_dict(), self.optimizer_path)
        torch.save(self.scheduler.state_dict(), self.scheduler_path)

        self.model.save_pretrained(self.model_path)
        self.tokenizer.save_pretrained(self.model_path)


    def update_gradient_accumulation(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        is_response_token: np.ndarray,
        rewards: np.ndarray,
        sample_log_probs: Optional[np.ndarray] = None,
        device='cuda',
    ):
        """Split incoming batch into microbatches and call `update(...)`."""
        update_metrics = None
        if self.gradient_accumulation_steps > 1:
            curr_batch_size = input_ids.shape[0]
            assert curr_batch_size % self.gradient_accumulation_steps == 0, (
                f"Flattened batch size {curr_batch_size} must be divisible by gradient_accumulation_steps "
                f"{self.gradient_accumulation_steps}."
            )
            group_per_gradient_accumulation_step = curr_batch_size // self.gradient_accumulation_steps
            # Ensure each microbatch still contains full RLOO groups so the baseline is meaningful
            assert group_per_gradient_accumulation_step % self.group_size == 0, (
                f"Microbatch size {group_per_gradient_accumulation_step} must be divisible by group_size {self.group_size} "
                f"when using gradient_accumulation_steps={self.gradient_accumulation_steps}."
            )
            all_metrics = []
            for i in range(self.gradient_accumulation_steps):
                curr_input_ids = input_ids[i * group_per_gradient_accumulation_step:(i + 1) * group_per_gradient_accumulation_step]
                curr_attention_mask = attention_mask[i * group_per_gradient_accumulation_step:(i + 1) * group_per_gradient_accumulation_step]
                curr_is_response_token = is_response_token[i * group_per_gradient_accumulation_step:(i + 1) * group_per_gradient_accumulation_step]
                curr_rewards = rewards[i * group_per_gradient_accumulation_step:(i + 1) * group_per_gradient_accumulation_step]
                curr_sample_log_probs = None
                if sample_log_probs is not None:
                    curr_sample_log_probs = sample_log_probs[i * group_per_gradient_accumulation_step:(i + 1) * group_per_gradient_accumulation_step]
                
                is_update_step = (i == self.gradient_accumulation_steps - 1)
                curr_update_metrics = self.update(
                    curr_input_ids,
                    curr_attention_mask,
                    curr_is_response_token,
                    curr_rewards,
                    curr_sample_log_probs,
                    is_update_step,
                    device,
                )
                all_metrics.append(curr_update_metrics)
            update_metrics = {}
            for metric_name in all_metrics[0].keys():
                if metric_name in {"weight_max_abs_delta", "weight_mse_delta", "grad_norm", "weight_norm"}:
                    update_metrics[metric_name] = all_metrics[-1][metric_name]
                else:
                    update_metrics[metric_name] = np.mean([metric[metric_name] for metric in all_metrics]).item()
        else:
            update_metrics = self.update(
                input_ids,
                attention_mask,
                is_response_token,
                rewards,
                sample_log_probs,
                True,
                device,
            )

        return update_metrics

    # `is_update_step` is False on intermediate microbatches so we can
    # accumulate gradients before stepping optimizer/scheduler.
    def update(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        is_response_token: np.ndarray,
        rewards: np.ndarray,
        sample_log_probs: Optional[np.ndarray] = None,
        is_update_step: bool = True,
        device='cuda',
    ):
        """
        Update the policy using RLOO.

        Args:
        - input_ids: [batch_size * group_size, seq_len] token IDs for all responses in the batch, flattened across RLOO groups.
        - attention_mask: [batch_size * group_size, seq_len] attention mask for all responses in the batch, flattened across RLOO groups.
        - is_response_token: [batch_size * group_size, seq_len] boolean mask indicating which tokens are part of the response.
        - rewards: [batch_size * group_size] reward values for each response in the batch.
        - sample_log_probs: [batch_size * group_size] log-probs of the sampled actions under the sampling policy.
        - is_update_step: boolean indicating whether to update the policy parameters.
        - device: device to run the computation on.
        """
        # DONE: (student): implement one RLOO policy update.
        # Inputs arrive flattened as [batch_size * group_size, seq_len].
        # Required pieces:
        # 1) Compute per-token log-probs on target tokens under current policy.
        # 2) Build leave-one-out baseline within each response group.
        # 3) Compute policy-gradient loss using advantages (and importance weights
        #    if sample_log_probs are provided).
        # 4) Add entropy regularization and optional KL penalty to ref model.
        # 5) Backward pass; if `is_update_step`, clip and step optimizer/scheduler.
        # 6) Return scalar metrics used by trainer logging.
        assert sample_log_probs is not None 
        input_ids = torch.as_tensor(input_ids, device=device, dtype=torch.long)
        attention_mask = torch.as_tensor(attention_mask, device=device, dtype=torch.long)
        is_response_token = torch.as_tensor(is_response_token, device=device, dtype=torch.bool)
        rewards = torch.as_tensor(rewards, device=device, dtype=torch.float32)

        # big_batch_size = batch_size * group_size, i.e. total number of responses in the batch (flattened across groups)
        big_batch_size = input_ids.shape[0]
        if sample_log_probs is not None:
            sample_log_probs = torch.as_tensor(sample_log_probs, device=device, dtype=torch.float32)

        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits[:, :-1, :]
        labels = input_ids[:, 1:]
        mask = (is_response_token[:, 1:] & attention_mask[:, 1:].bool())
        # We compute entropy regularization and KL penalty at token level: https://edstem.org/us/courses/97036/discussion/7926481.
        token_count = mask.sum().clamp_min(1)

        log_probs = F.log_softmax(logits, dim=-1)
        token_log_probs = log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
        response_log_probs = (token_log_probs * mask).sum(dim=1)

        grouped_rewards = rewards.view(-1, self.group_size)
        rollout_accuracy = grouped_rewards.eq(1.0).float().mean()
        loo_baseline = (grouped_rewards.sum(dim=1, keepdim=True) - grouped_rewards) / (self.group_size - 1)
        advantages = (grouped_rewards - loo_baseline).reshape(big_batch_size).detach()

        # Policy Loss:
        if sample_log_probs is not None:
            # If uses sampler.
            weights = torch.exp(response_log_probs - sample_log_probs)
            policy_loss = -(weights * advantages).mean()
            importance_weight_mean = weights.detach().mean()
        else:
            policy_loss = -(response_log_probs * advantages).mean()
            importance_weight_mean = torch.ones((), device=device)

        # Eentropy Loss:
        probs = log_probs.exp()
        entropy = (-(probs * log_probs).sum(dim=-1) * mask).sum() / token_count
        entropy_loss = -entropy

        # KL Loss:
        assert self.kl_divergence_coefficient > 0
        if self.kl_divergence_coefficient > 0:
            with torch.no_grad():
                ref_outputs = self.ref_model(input_ids=input_ids, attention_mask=attention_mask)
                ref_log_probs = F.log_softmax(ref_outputs.logits[:, :-1, :], dim=-1)
                ref_token_log_probs = ref_log_probs.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
            token_kl = token_log_probs - ref_token_log_probs
            kl_loss = (token_kl * mask).sum() / token_count
        else:
            kl_loss = torch.zeros((), device=device) 

        loss = policy_loss + self.entropy_coefficient * entropy_loss + self.kl_divergence_coefficient * kl_loss
        (loss / self.gradient_accumulation_steps).backward()

        grad_norm = torch.zeros((), device=device)
        weight_norm = torch.zeros((), device=device)
        weight_max_abs_delta = torch.zeros((), device=device)
        weight_mse_delta = torch.zeros((), device=device)
        if is_update_step:
            if self.gradient_clipping and self.gradient_clipping > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.gradient_clipping)
            else:
                grads = [p.grad.detach() for p in self.model.parameters() if p.grad is not None]
                grad_norm = torch.nn.utils.get_total_norm(grads)
            weight_norm = torch.nn.utils.get_total_norm(self.model.parameters())
            params_before_step = [p.detach().cpu().clone() for p in self.model.parameters()]
            self.optimizer.step()
            self.scheduler.step()
            max_abs_delta = torch.zeros((), device=device)
            squared_delta_sum = torch.zeros((), device=device)
            delta_count = 0
            with torch.no_grad():
                for param, param_before in zip(self.model.parameters(), params_before_step):
                    param_delta = param.detach() - param_before.to(device=param.device, dtype=param.dtype)
                    max_abs_delta = torch.maximum(max_abs_delta, param_delta.abs().max())
                    squared_delta_sum += param_delta.float().square().sum()
                    delta_count += param_delta.numel()
            weight_max_abs_delta = max_abs_delta
            weight_mse_delta = squared_delta_sum / max(delta_count, 1)
            self.optimizer.zero_grad(set_to_none=True)

        return {
            "loss": loss.detach().float().item(),
            "policy_loss": policy_loss.detach().float().item(),
            "entropy_loss": entropy_loss.detach().float().item(),
            "kl_loss": kl_loss.detach().float().item(),
            "rollout_accuracy": rollout_accuracy.detach().float().item(),
            "importance_weight_mean": importance_weight_mean.float().item(),
            "grad_norm": grad_norm.detach().float().item(),
            "weight_norm": weight_norm.detach().float().item(),
            "weight_max_abs_delta": weight_max_abs_delta.detach().float().item(),
            "weight_mse_delta": weight_mse_delta.detach().float().item(),
            "lr": self.scheduler.get_last_lr()[0],
        }
